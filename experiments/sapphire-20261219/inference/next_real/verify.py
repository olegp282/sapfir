"""Check parsed public prompts against the complete local graph, independently of build.py."""
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

base = Path(__file__).resolve().parent
graph = Path(sys.argv[1])
pilot = Path(sys.argv[2]) if len(sys.argv)>2 else base.parent/"real/icews.jsonl"
def read(p):
    return [json.loads(t) for t in p.read_text(encoding="utf-8-sig").splitlines()]

def span(t):
    a,b = t.split("..")
    return set(range(int(a[-2:]),int(b[-2:])+1))

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

manifest = json.loads((base/"manifest.json").read_bytes())
for path,col in ((graph,"graph"),(pilot,"pilot"),(base/"inputs.jsonl","inputs"),(base/"private_key.jsonl","private_key")):
    assert sha(path.read_bytes()) == manifest[col+"_sha256"]
forbidden = set()
for r in read(pilot):
    subj = int(r["source"].split("subject=")[1].split(" |")[0])
    for rel,obj in json.loads(r["source"].split("links=")[1].split(" |")[0]):
        forbidden.add((subj,rel,obj))
facts = defaultdict(dict)
for e in read(graph):
    k = e["subject_id"], e["relation_id"], e["object_id"]
    assert e["date"] not in facts[k]
    facts[k][e["date"]] = e["subject"],e["relation"],e["object"]

public=read(base/"inputs.jsonl")
private=read(base/"private_key.jsonl")
assert all(set(r)=={"request_id","prompt"} for r in public)
prompts={r["request_id"]:r["prompt"] for r in public}
assert len(prompts)==len(public)==len(private)==len({r["request_id"] for r in private})==72
pairs=defaultdict(lambda:defaultdict(dict))
recipients=set()
for key in private:
    rid=key["request_id"]
    content=prompts[rid]
    assert sha(content.encode())[:32]==rid
    header,text=content.split("\nid\tcontext\ttext\n")
    target=key["target"]
    assert "За период "+target+" включительно" in header
    edges=[tuple(e) for e in key["edges"]]
    assert len(set(e[2] for e in edges))==1 and len(set(e[0] for e in edges))>=2
    assert not set(edges)&forbidden
    recipients.add(edges[0][2])
    actual={}
    for code,edge in zip("ABC",edges,strict=True):
        for d,(s,r,o) in facts[edge].items():
            assert f"«{o}»" in header and f"{code} = {s} -> {r}" in header
            actual[d,code]=int(d[5:7]) in span(target)
    expected={k for k,v in actual.items() if v or key["mode"]!="projected"}
    parsed={}
    inside=defaultdict(dict)
    outside=defaultdict(set)
    for line in text.splitlines():
        i,c,value=line.split("\t")
        d,k=value.split(" | ")
        assert i not in parsed and re.fullmatch(r"E\d{4}",i) and int(d[5:7]) in span(c)
        assert (c==target)==actual[d,k]
        parsed[i]=(d,k)
        if c==target:
            inside[d][k]=i
        else:
            outside[d].add(k)
    assert set(parsed.values())==expected and len(parsed)==len(expected)
    assert all(sum(k in codes for codes in inside.values())>=2 for k in "ABC")
    assert all(any(set(pair)<=set(codes) for codes in inside.values()) for pair in ("AB","AC","BC"))
    common=[sorted(x.values()) for x in inside.values() if len(x)==3]
    assert common==([sorted(key["evidence_ids"])] if key["gold"]=="yes" else [])
    assert (not common)==(key["evidence_ids"]==[])
    if key["mode"]!="projected":
        assert any(len(x)==3 for x in outside.values())
    pairs[key["pair_id"]][key["gold"]][key["mode"]]=(header,target,text.splitlines(),len(content))

assert len(pairs)==len(recipients)==12
early=0
counts=defaultdict(list)
for groups in pairs.values():
    assert set(groups)=={"yes","no"}
    for g,views in groups.items():
        assert set(views)=={"full","grouped","projected"}
        assert len({v[0] for v in views.values()})==1
        f=views["full"][2]
        assert sorted(f,key=lambda x:x.split("\t")[1])==views["grouped"][2]!=f
        assert [x for x in f if x.split("\t")[1]==views["full"][1]]==views["projected"][2]
    for mode,yes in groups["yes"].items():
        no=groups["no"][mode]
        assert yes[3]==no[3] and len(yes[2])==len(no[2])
        assert yes[0].replace(yes[1],no[1])==no[0]
        assert len(span(yes[1]))==len(span(no[1])) and not span(yes[1])&span(no[1])
        if mode!="projected":
            assert yes[2]==no[2]
        counts[mode].append(len(yes[2]))
    early+=groups["yes"]["full"][1]<groups["no"]["full"][1]
assert early==6
summary={"verified_inputs":len(prompts),"pairs":len(pairs),"receivers":len(recipients),
         "earlier_yes":early,"equal_character_length_by_mode":True,"excluded_pilot_types":len(forbidden),
         "rows_by_mode_min_max_total_per_label":{k:[min(v),max(v),sum(v)] for k,v in counts.items()},
         "model_calls":0,"inputs_sha256":manifest["inputs_sha256"]}
(base/"checks.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
print(summary)

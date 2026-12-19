"""Frozen, offline joint/split pilot. Reads no model responses or credentials."""
import argparse
import collections
import hashlib
import itertools
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SEED = 20261219
MODES = ("full_0", "full_1", "group_1", "project", "project_neutral")
SOURCE = {"inputs.jsonl":"6ad44bcfd1d7cd003d3128ec202125bddab5d80a211eab276fdd632ced9c4e5b",
          "private_key.jsonl":"847f56878400a4f8c12162afc4679697020497486ae075b9a24dcacd4678254e"}
# Only coarse histograms overlapped the earlier hard80 pilot.
OVERLAP = set("V000 V015 V021 V029 V051 V053 V056 V086".split())


def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else x.encode()).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def select():
    universe = [f"V{i:03d}" for i in range(100)]
    holdout = set(sorted(universe, key=lambda f: sha("independent-holdout-2026|"+f))[::5])
    pool = sorted(set(universe)-holdout-OVERLAP, key=lambda f: sha(f"next-synthetic|{SEED}|{f}"))
    return pool[:4], sorted(holdout), len(pool)


def load(path):
    blob = path.read_bytes()
    check(sha(blob)==SOURCE[path.name], "Unexpected v4 release")
    return [json.loads(line) for line in blob.splitlines()]


def unpack(prompt):
    lines = prompt.splitlines()
    target = re.search(r"C\d\d",lines[1])[0]
    query = dict(re.findall("([A-E])=([LR])", lines[1]))
    check(len(query)==3,"query")
    objects, citations, ids = {}, {}, set()
    for line in lines[3:]:
        rid, doc, ctx, obj, *pairs = line.split()
        check(rid not in ids,"ID collision")
        ids.add(rid)
        key = (ctx,obj)
        item = objects.setdefault(key, {"doc":doc,"values":{},"first":rid})
        check(item["doc"]==doc, "document mismatch")
        for field in pairs:
            a, v = field.split("=")
            check(a not in item["values"] and v in ("L","R"), "bad fact")
            item["values"][a] = v
            citations[key,a] = rid
    check(all(len(row["values"])==5 for row in objects.values()), "incomplete object")
    hits = [key for key,row in objects.items() if query.items()<=row["values"].items()]
    inner = [key for key in hits if key[0]==target]
    check(len(inner)<=1, "ambiguous evidence")
    evidence = sorted({citations[key,a] for key in inner for a in query})
    return target, query, objects, evidence, len(hits)-len(inner)


def compact(prompt, objects):
    # First occurrence determines row order and a stable, opaque citation ID.
    # All attributes are emitted alphabetically, without access to the query.
    intro, question = prompt.splitlines()[:2]
    intro = intro.replace("и один признак", "и пять признаков").replace("ровно три ID, подтверждающие условия", "один ID записи, подтверждающей все условия")
    lines = [intro,question,"ID документ контекст объект признаки"]
    for (ctx,obj), row in objects.items():
        rid = "j"+row["first"][1:]
        terms = " ".join(f"{a}={v}" for a,v in sorted(row["values"].items()))
        lines.append(f"{rid} {row['doc']} {ctx} {obj} {terms}")
    return "\n".join(lines)


def margins(objs):
    return collections.Counter((ctx,item["doc"],s,tuple(item["values"][a] for a in s))
        for (ctx,_),item in objs.items() for n in (1,2)
        for s in itertools.combinations(sorted(item["values"]),n))


def verify(arms):
    for pair, by_arm in arms.items():
        check(len(by_arm)==20,"incomplete family")
        for rep in ("split","joint"):
            for mode in MODES:
                y,n = [by_arm[rep,mode,g] for g in ("yes","no")]
                check(y[:3]==n[:3] and len(y)==len(n),"different header or length")
                check([s.rsplit(" ",len(s.split())-4)[0] for s in y[3:]]==
                      [s.rsplit(" ",len(s.split())-4)[0] for s in n[3:]],"different slots")
                check(margins(unpack("\n".join(y))[2])==margins(unpack("\n".join(n))[2]),"paired counts")
            for gold in ("yes","no"):
                a,b,c,d,e = [by_arm[rep,m,gold][3:] for m in MODES]
                ref = by_arm[rep,"full_0",gold]
                ctx = re.search(r"C\d\d",ref[1])[0]
                check([x for x in a if x.split()[2]==ctx]==[x for x in b if x.split()[2]==ctx]==d,"target")
                check(sorted(b,key=lambda x:x.split()[2])==c,"grouping")
                check([x for x in e if x.split()[2]==ctx]==d,"neutral target")
                check(len(a)==len(b)==len(c)==len(e),"long arm size")
                check(sum(x!=y for x,y in zip(a,b))==4, "external replacement")
                check(margins(unpack("\n".join(ref))[2])==
                      margins(unpack("\n".join(by_arm[rep,"full_1",gold]))[2]),"external margins")


def prepare(src, out, tokenizer_path=None):
    # Freeze selection by ID alone, before opening either source file.
    chosen, holdout, pool = select()
    prompts = {r["request_id"]:r["prompt"] for r in load(src/"inputs.jsonl")}
    jobs, keys = [], []
    arms = collections.defaultdict(dict)
    for k in load(src/"private_key.jsonl"):
        family, mode = k["family_id"], k["mode"]
        if family not in chosen or mode not in MODES:
            continue
        raw = prompts[k["request_id"]]
        ctx, query, objs, evidence, ext = unpack(raw)
        check(evidence==sorted(k["evidence_ids"]) and bool(evidence)==(k["gold"]=="yes"),"v4 gold")
        check(ext==int(mode in ("full_1","group_1")),"external witness")
        for rep,p in [("split",raw),("joint",compact(raw,objs))]:
            t,q,rows,refs,outer = unpack(p)
            check(t==ctx and q==query and outer==ext and list(rows)==list(objs),"integrity")
            check(all((r["doc"],r["values"])==(objs[x]["doc"],objs[x]["values"]) for x,r in rows.items()),"facts")
            check(len(refs)==(3 if rep=="split" else 1)*int(bool(evidence)),"citations")
            rid = sha(p)
            jobs.append(dict(request_id=rid,prompt=p))
            keys.append(dict(request_id=rid,base=k["request_id"],dataset="hard_v4_pilot",
                pair_id=family,family_id=family,pair=family,item_id=k["item_id"],
                mode=mode,representation=rep,arm=f"{rep}_{mode}",kind="json",gold=k["gold"],
                evidence_ids=refs,expected_source=[ctx] if evidence else [],n_edges=len(p.splitlines())-3,
                external_count=ext,stage=1 if family in chosen[:2] else 2))
            arms[family][rep,mode,k["gold"]]=p.splitlines()
    check(len(jobs)==len({r["request_id"] for r in jobs})==80,"missing/duplicate input")
    verify(arms)
    keys.sort(key=lambda k:sha(f"key|{SEED}|{k['request_id']}"))
    index = {k["request_id"]:k for k in keys}
    jobs.sort(key=lambda j:(index[j["request_id"]]["stage"],sha(f"job|{SEED}|{j['request_id']}")))
    stats = {}
    if tokenizer_path:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        batches = tokenizer.encode_batch([r["prompt"] for r in jobs],add_special_tokens=False)
        for j,b in zip(jobs,batches):
            stats.setdefault(index[j["request_id"]]["arm"],set()).add(len(b.ids))
        check(all(len(v)==1 for v in stats.values()),"token differences within an arm")
        stats = {k:next(iter(v)) for k,v in sorted(stats.items())}
        for rep in ("split","joint"):
            check(len({stats[rep+"_"+m] for m in MODES if m!="project"})==1,"long arms differ")
    out.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for file,seq in (("inputs.jsonl",jobs),("private_key.jsonl",keys)):
        blob = "".join(json.dumps(item,ensure_ascii=False)+"\n" for item in seq).encode()
        artifacts[file] = sha(blob)
        (out/file).write_bytes(blob)
    plan = dict(seed=SEED, family_order=chosen,excluded_holdout=holdout,excluded_hist=sorted(OVERLAP),
                eligible=pool, modes=MODES, requests=len(jobs),stage1_requests=40,source=SOURCE,
                tokens_no_chat=stats, tokenizer_sha256=sha(tokenizer_path.read_bytes()) if tokenizer_path else None,
                sha256=artifacts,code_sha256=sha(Path(__file__).read_bytes()))
    (out/"plan.json").write_text(json.dumps(plan,indent=2),encoding="utf8")
    print(json.dumps(plan,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE.parent/"noise_v4"/"generated")
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.out, args.tokenizer)

"""Create new ICEWS14 receiver tasks from a local closed event log. No API."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = "linxy/ICEWS14@462141693b1c9c2ece49384fab41955eae89471a | Pt,Pe train+valid+test"
INSTRUCTION = ("Отвечай только по приведённым записям для указанного в вопросе контекста. "
               "Учитывай все условия вопроса. Верни только JSON с полями answer и evidence_ids. "
               "При yes перечисли ID всех необходимых подтверждающих записей, при no верни пустой список. "
               "Если ответ нельзя определить, верни insufficient и пустой список.")

def digest(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode()).hexdigest()

def rows(path):
    return [json.loads(s) for s in path.read_text("utf-8-sig").splitlines()]

def write(name, records):
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()
    (HERE/name).write_bytes(data)
    return digest(data)

def period(lo, hi):
    return f"2014-{lo:02d}..2014-{hi:02d}"

def select(graph, excluded):
    logs = defaultdict(lambda: defaultdict(set))
    names = {}
    for e in graph:
        s, r, o = e["subject_id"], e["relation_id"], e["object_id"]
        if (s,r,o) in excluded:
            continue
        logs[o][s,r].add(e["date"])
        names[o,s,r] = (e["subject"], e["relation"], e["object"])
    eligible = defaultdict(list)
    for o, links in logs.items():
        days = defaultdict(list)
        for k, dates in links.items():
            if len(dates) >= 4:
                for d in dates:
                    days[d].append(k)
        triples = Counter(t for keys in days.values() for t in combinations(sorted(keys),3))
        for keys,n in triples.items():
            if n < 2 or len({k[0] for k in keys}) < 2:
                continue
            for width in range(1,5):
                arms = [[],[]]
                for start in range(1,14-width):
                    finish = start + width - 1
                    dates = [{d for d in links[k] if start <= int(d[5:7]) <= finish} for k in keys]
                    if min(map(len,dates)) < 2:
                        continue
                    counts = tuple(map(len, dates)) + tuple(len(a&b) for a,b in combinations(dates,2))
                    common = len(set.intersection(*dates))
                    if common <= 1 and min(counts)>0:
                        arms[common].append(((start,finish), counts))
                for no,cn in arms[0]:
                    for yes,cy in arms[1]:
                        if abs(yes[0]-no[0])<width or sum(cn[:3])!=sum(cy[:3]):
                            continue
                        token = digest(str((o, keys, sorted([yes,no]))))
                        dist = sum(abs(a-b) for a,b in zip(cn,cy))
                        eligible[o].append((dist,token,keys,yes,no,cy,cn))
    return logs,names,eligible

def generate(logs,names,eligible):
    inputs, answers, report = [], [], []
    # Minimise the L1 distance of single/pair counts subject to an exact
    # balance of earlier/later positive windows. No model outputs are read.
    chosen = {o:min(v) for o,v in eligible.items()}
    earlier = lambda v: v[3] < v[4]
    delta = len(chosen)//2 - sum(map(earlier,chosen.values()))
    switches=[]
    for o,base in chosen.items():
        alt = [v for v in eligible[o] if earlier(v)==(delta>0)]
        if alt and earlier(base)!=(delta>0):
            v=min(alt)
            switches.append((v[0]-base[0],v[1],o,v))
    for _,_,o,v in sorted(switches)[:abs(delta)]:
        chosen[o]=v
    assert 2*sum(map(earlier,chosen.values())) == len(chosen)
    for o, candidates in sorted(eligible.items()):
        dist,token,keys,yes,no,cy,cn = chosen[o]
        pair = "receiver-"+token[:16]
        edges = [(s,r,o) for s,r in keys]
        labels = [names[o,s,r] for s,r in keys]
        assert len(set(labels)) == 3
        bounds = sorted({1,13,yes[0],yes[1]+1,no[0],no[1]+1})
        ctx = {m:period(a,b-1) for a,b in zip(bounds,bounds[1:]) for m in range(a,b)}
        records = [(d,letter) for letter,k in zip("ABC",keys) for d in logs[o][k]]
        records.sort(key=lambda x:digest(token+"order"+str(x)))
        codes = sorted(range(1,len(records)+1),key=lambda x:digest(token+"code"+str(x)))
        full = [(f"E{code:04d}",ctx[int(d[5:7])],d,k) for code,(d,k) in zip(codes,records)]
        grouped = sorted(full, key=lambda r:r[1])
        desc = " | ".join(f"{l} = {s} -> {r}" for l,(s,r,_) in zip("ABC",labels))
        for scope in [yes,no]:
            target = period(*scope)
            selected = [r for r in full if r[1] == target]
            dates = Counter(r[2] for r in selected)
            refs = sorted(r[0] for r in selected if dates[r[2]]==3)
            assert len(refs) == (3 if scope==yes else 0)
            prompt = (INSTRUCTION+"\n\n"+f"За период {target} включительно зарегистрированы ли в журнале "
                      f"все три связи A, B и C с получателем «{labels[0][2]}» в один и тот же календарный день? "
                      "Каждая запись — одна связь с датой. Для каждой связи указаны инициатор и действие. "
                      +desc+". При ответе yes укажи ID трёх записей за этот день.\n\nid\tcontext\ttext\n")
            for mode,visible in (("full",full),("grouped",grouped),("projected",selected)):
                content = prompt+"\n".join(f"{i}\t{c}\t{d} | {k}" for i,c,d,k in visible)
                rid = digest(content)[:32]
                inputs.append(dict(request_id=rid,prompt=content))
                answers.append(dict(request_id=rid,dataset="icews_receiver",pair_id=pair,
                                    case_id=pair+"-"+digest(target)[:8],mode=mode,representation="source",
                                    gold="yes" if refs else "no",evidence_ids=refs,target=target,
                                    edges=edges,source=SOURCE))
        report.append(dict(pair_id=pair,receiver=o,candidates=len(candidates),year_n=len(full),
                           project_n=sum(cy[:3]),yes_counts=cy,no_counts=cn,frequency_distance=dist,
                           yes_period=period(*yes),no_period=period(*no)))
    return sorted(inputs,key=lambda x:x["request_id"]),sorted(answers,key=lambda x:x["request_id"]),report

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("graph",type=Path)
    ap.add_argument("pilot",type=Path,nargs="?",default=HERE.parent/"real/icews.jsonl")
    args=ap.parse_args()
    excluded=set()
    for case in rows(args.pilot):
        m=re.search(r"subject=(\d+) \| links=(\[.*\])",case["source"])
        excluded.update((int(m[1]),r,o) for r,o in json.loads(m[2]))
    graph=rows(args.graph)
    assert len(graph)==90730 and len(excluded)==60
    data,keys,pairs=generate(*select(graph,excluded))
    assert len(pairs)==12 and len(data)==len(keys)==len({x["request_id"] for x in data})==72
    manifest=dict(graph_sha256=digest(args.graph.read_bytes()),pilot_sha256=digest(args.pilot.read_bytes()),
                  excluded_types=len(excluded),eligible=sum(x["candidates"] for x in pairs),
                  inputs_sha256=write("inputs.jsonl",data),private_key_sha256=write("private_key.jsonl",keys),
                  pairs=pairs)
    (HERE/"manifest.json").write_bytes((json.dumps(manifest,ensure_ascii=False,indent=2)+"\n").encode())
    print(len(data),len(pairs),manifest["eligible"],manifest["inputs_sha256"])

if __name__=="__main__":
    main()

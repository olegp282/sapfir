"""Recompute the public tables offline. Python 3.10+, standard library only."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
LEGACY = {"stand": "stand-0.5b/stand-0.5B.jsonl", "outside": "outside-1.5b/tiny-1.5B.jsonl"}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def rows(path):
    return [json.loads(line) for line in path.read_text("utf-8-sig").splitlines()]


def unique(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), "duplicate JSON field")
    return result


def parse(row):
    if row["finish"] != "stop":
        return None, None
    text = (row["content"] or "").strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.I | re.S)
    try:
        obj = json.loads(fence[1] if fence else text, object_pairs_hook=unique)
    except ValueError:
        return None, None
    if not isinstance(obj, dict) or obj.get("answer") not in ("yes", "no", "insufficient"):
        return None, None
    ids = obj.get("evidence_ids")
    valid = (set(obj) == {"answer", "evidence_ids"} and isinstance(ids, list)
             and all(isinstance(x, str) for x in ids) and len(set(ids)) == len(ids))
    return obj["answer"], sorted(ids) if valid else None


def metrics(group):
    counts, pairs = Counter(), defaultdict(dict)
    for row, target in group:
        gold, pair = target["gold"], target["pair_id"]
        check(gold in ("yes", "no") and gold not in pairs[pair], f"bad pair {pair}")
        label, ids = parse(row)
        raw = label == gold
        strict = raw and ids == sorted(target["evidence_ids"])
        pairs[pair][gold] = raw, strict
        counts[row["finish"]] += 1
        counts["label_correct"] += raw
        counts["verified"] += strict
        counts["verified_yes"] += strict and gold == "yes"
        if label is not None:
            counts["parsed_" + gold] += 1
            counts["tp" if gold == "yes" else "fp"] += label == "yes"
    check(all(len(p) == 2 for p in pairs.values()), "incomplete pair")
    result = {"n": len(group), **{k: counts[k] for k in (
        "stop", "length", "network", "label_correct", "verified", "verified_yes",
        "fp", "parsed_no", "tp", "parsed_yes")}}
    for name, num, den in (("fpr", "fp", "parsed_no"), ("tpr", "tp", "parsed_yes")):
        result[name] = round(counts[num]/counts[den], 6) if counts[den] else None
    result["pairs"] = len(pairs)
    for i, name in enumerate(("pair_label_correct", "pair_verified")):
        result[name] = sum(all(v[i] for v in p.values()) for p in pairs.values())
    known = [r for r, _ in group if None not in (r["prompt_tokens"], r["completion_tokens"])]
    result["token_records"] = len(known)
    for k in ("prompt_tokens", "completion_tokens"):
        result[k] = sum(r[k] for r in known)
    return result


def compute():
    answers = rows(ROOT/"responses.jsonl")
    targets = rows(ROOT/"targets.jsonl")
    key = {x["request_id"]: x for x in targets}
    check(len(targets) == len(key) == 320, "target count or duplicate")
    seen = {(x["series"], x["request_id"]) for x in answers}
    check(len(seen) == len(answers) == 424, "missing or repeated response")
    check(set(key) == {i for _, i in seen}, "targets and answers differ")
    for name in ("hard80", "next_synthetic"):
        base = ROOT/"inference"/name
        for file, digest in json.loads((base/"plan.json").read_bytes())["sha256"].items():
            check(hashlib.sha256((base/file).read_bytes()).hexdigest() == digest, file)
        for x in rows(base/"private_key.jsonl"):
            check(all(x[k] == v for k, v in key[x["request_id"]].items()), "synthetic target")
    groups, series, transfer = defaultdict(list), defaultdict(list), defaultdict(dict)
    for r in answers:
        t = key[r["request_id"]]
        groups[r["series"], t["dataset"], t["representation"], t["mode"]].append((r, t))
        series[r["series"]].append(r)
        if r["series"] in ("icews-qwen", "conditional-qwen"):
            transfer[t["dataset"], t["pair_id"], t["gold"]][t["mode"]] = (
                r["prompt_tokens"] + r["completion_tokens"])
    for name, path in LEGACY.items():
        data = rows(ROOT.parent/path)
        check(len(data) == len({x["request_id"] for x in data}), name)
        series[name] = [dict(finish=x["finish_reason"], content=x["content"]) for x in data]
    inventory = {}
    for name, data in sorted(series.items()):
        count = Counter(r["finish"] for r in data)
        inventory[name] = dict(n=len(data), stop=count["stop"], length=count["length"],
                               network=count["network"], text=sum(bool(r["content"]) for r in data))
    totals = {k: sum(v[k] for v in inventory.values()) for k in ("n", "stop", "length", "network", "text")}
    check(totals == dict(n=1296, stop=1229, length=66, network=1, text=1251), str(totals))
    cells = [dict(series=s, dataset=d, representation=f, mode=m, **metrics(group))
             for (s, d, f, m), group in sorted(groups.items())]
    tokens = {}
    for dataset in ("icews", "conditional", "both"):
        selected = [v for (d, _, _), v in transfer.items() if dataset in (d, "both")]
        full = sum(v["full"] for v in selected)
        project = sum(v["projected"] for v in selected)
        tokens[dataset] = dict(n=len(selected), full=full, project=project,
                               fewer=sum(v["projected"] < v["full"] for v in selected),
                               change_pct=round(100*(project/full-1), 2))
    return dict(totals=totals, inventory=inventory, transfer_total_tokens=tokens, cells=cells)


def verify_existing():
    import citation_check
    import stand_stats
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        stand = ROOT.parent/LEGACY["stand"]
        outside = ROOT.parent/LEGACY["outside"]
        stand_stats.run(ROOT.parents[1]/"stand"/"synthetic", stand, scratch/"stand")
        read_text = lambda p: p.read_text("utf-8-sig")
        check(read_text(scratch/"stand"/"results.md") == read_text(stand.parent/"results.md"),
              "stand report changed")
        citation_check.run(outside.parent, outside, scratch/"outside")
        def summary(folder):
            data = json.loads((folder/"citation_summary.json").read_bytes())
            # The repo may have converted CRLF to LF in the original input files.
            data.pop("sha256", None)
            return data
        check(summary(scratch/"outside") == summary(outside.parent), "outside report changed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="replace metrics.json after review")
    report = compute()
    verify_existing()
    path = ROOT/"metrics.json"
    if cli.parse_args().write:
        path.write_bytes((json.dumps(report, indent=2, ensure_ascii=False)+"\n").encode())
    else:
        check(report == json.loads(path.read_bytes()), "metrics.json differs")
    print("OK", report["totals"], len(report["cells"]), "cells")
    print(report["transfer_total_tokens"])

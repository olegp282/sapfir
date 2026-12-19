"""Offline converter for the local custom VersionQA-Legal literal probes."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = Path("versionqa_legal.jsonl")
FORMAT = ' Ответьте «да» или «нет» и укажите ID двух проверенных фрагментов.'
PROBE = re.compile(
    r"В редакции от (\d{4}-\d{2}-\d{2}) одновременно выполнены оба условия: "
    r"фрагмент (.+?) содержит точную строку «([^»]+)», а фрагмент (.+?) содержит «([^»]+)»\?"
)


def normalize(item):
    inp = item["input"]
    # Only the task-specific output instruction changes. The benchmark runner
    # asks for two citations on yes and none on no.
    question = inp["question"].removesuffix(FORMAT)
    match = PROBE.search(question)
    if not match or match.group(1) != inp["version"]:
        raise ValueError(f"Unexpected question or version in {item['id']}")
    date, s1, q1, s2, q2 = match.groups()
    edges = inp["hyperedges"]
    by_key = {(e["version"], e["section"]): e for e in edges}
    if len(by_key) != len(edges) or len({e["edge_id"] for e in edges}) != len(edges):
        raise ValueError("Duplicate rows or IDs")
    first, second = by_key[date, s1], by_key[date, s2]
    if s1 == s2 or any(not any(e["section"] == sec and phrase in e["text"] for e in edges)
                       for sec, phrase in ((s1, q1), (s2, q2))):
        raise ValueError("Missing phrase from all versions or repeated section")
    refs = sorted([first["edge_id"], second["edge_id"]])
    yes = q1 in first["text"] and q2 in second["text"]
    if (item["gold"]["answer"] != ("да" if yes else "нет")
            or sorted(item["gold"]["evidence"]) != refs):
        raise ValueError(f"Invalid gold or references in {item['id']}")
    rows = [{"id": e["edge_id"], "context": e["version"],
             "text": f"Фрагмент {e['section']}: {e['text']}"} for e in edges]
    return dict(pair_id=item["pair_id"], question=question, rows=rows, allowed=[date],
                gold="yes" if yes else "no", evidence_ids=refs if yes else [],
                source={"id": item["id"], **item["provenance"]})


def prepare(src, dst):
    if src.resolve() == dst.resolve():
        raise ValueError("Source and destination must differ")
    groups = defaultdict(list)
    with src.open(encoding="utf-8-sig") as fh:
        for line in fh:
            if line.strip():
                row = normalize(json.loads(line))
                groups[row["pair_id"]].append(row)
    output = []
    for pid, pair in groups.items():
        if len(pair) != 2 or {r["gold"] for r in pair} != {"yes", "no"}:
            raise ValueError(f"Invalid labels in pair {pid}")
        a, b = pair
        if (a["rows"] != b["rows"] or a["allowed"] == b["allowed"]
                or a["question"].replace(a["allowed"][0], b["allowed"][0]) != b["question"]):
            raise ValueError(f"Pair differs beyond the date in {pid}")
        output.extend(pair)
        if len(output) == 40:
            break
    if not output:
        raise ValueError("No validated probes")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="\n") as fh:
        for row in output:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(output)//2} verified pairs, {len(output)} probes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("src", nargs="?", type=Path, default=DEFAULT)
    cli.add_argument("dst", nargs="?", type=Path, default=HERE / "legal.jsonl")
    args = cli.parse_args()
    prepare(args.src, args.dst)

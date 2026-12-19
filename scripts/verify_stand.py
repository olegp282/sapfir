#!/usr/bin/env python3
"""Independent checks for the Day-2 stand."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path):
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    pairs = json.loads((ROOT / "source" / "synthetic" / "pairs.json").read_text())
    assert pairs["n_pairs"] == 100
    items = json.loads((ROOT / "stand" / "synthetic" / "items.json").read_text())
    tasks = load_jsonl(ROOT / "stand" / "synthetic" / "tasks.jsonl")
    leaks = json.loads((ROOT / "stand" / "synthetic" / "leakage.json").read_text())
    oracle = json.loads((ROOT / "stand" / "synthetic" / "set_oracle.json").read_text())
    assert len(items) == 200
    assert len(tasks) == 800
    assert len(leaks) == 200
    assert all(row["pred"] == row["gold"] for row in oracle)
    assert all(row["dropped_queried_facts"] == [] for row in leaks)
    assert all(row["project_equals_allowed"] for row in leaks)
    for task in tasks:
        assert task["item_id"] not in task["prompt"]
        assert task["pair_id"] not in task["prompt"]
        assert "-yes-" not in task["prompt"]
        assert "-no-" not in task["prompt"]
        if task["mode"] == "project":
            item = next(row for row in items if row["item_id"] == task["item_id"])
            extras = [
                rec["source"]
                for rec in item["records"]
                if rec.get("distractor")
            ]
            for name in extras:
                assert name not in task["prompt"]
    print("synthetic stand ok")

    v_pairs = json.loads((ROOT / "stand" / "versionqa" / "pairs.json").read_text())
    v_items = json.loads((ROOT / "stand" / "versionqa" / "items.json").read_text())
    v_tasks = load_jsonl(ROOT / "stand" / "versionqa" / "tasks.jsonl")
    v_leaks = json.loads((ROOT / "stand" / "versionqa" / "leakage.json").read_text())
    assert v_pairs["n_pairs"] == 20
    assert len(v_items) == 40
    assert len(v_tasks) == 160
    assert all(row["dropped_conditions_that_were_in_query_version"] == [] for row in v_leaks)
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "mine_versionqa", ROOT / "scripts" / "mine_versionqa.py"
    )
    mine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mine)
    for item in v_items:
        body = mine.searchable_text(
            (ROOT / item["evidence"]["version_files"][item["query"]["version"]]).read_text(
                encoding="utf-8"
            )
        )
        hits = [mine.present(cond, body) for cond in item["conditions"]]
        gold = "yes" if all(hits) else "no"
        assert gold == item["gold"], (item["item_id"], hits, item["gold"])
        if item["gold"] == "no":
            assert sum(hits) >= 2
    print("versionqa stand ok")


if __name__ == "__main__":
    main()

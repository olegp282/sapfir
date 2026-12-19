#!/usr/bin/env python3
"""Build the Day-2 stand: hyperedges, four show modes, leakage checks."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "source" / "synthetic" / "pairs.json"
OUT = ROOT / "stand"
SEED = 2209
FEATURES = ("свободен", "есть проектор", "есть видеосвязь")
MODES = ("full", "docfilter", "group", "project")


def digest(x) -> str:
    return hashlib.sha256(
        json.dumps(x, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def rng(key):
    return random.Random(int(digest([SEED, key])[:15], 16))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def room_stats(codes):
    rows = [[int(bit) for bit in code] for code in codes]
    freq = [sum(row[i] for row in rows) for i in range(3)]
    pairs = [
        sum(row[a] and row[b] for row in rows) for a, b in ((0, 1), (0, 2), (1, 2))
    ]
    triple = sum(all(row) for row in rows)
    return freq, pairs, triple


def exhaustive_gold(records, allowed) -> str:
    allowed = set(allowed)
    for rec in records:
        if rec["source"] in allowed and rec["code"] == "111":
            return "yes"
    return "no"


def feature_present(records, allowed, feature_idx: int) -> bool:
    allowed = set(allowed)
    for rec in records:
        if rec["source"] in allowed and rec["code"][feature_idx] == "1":
            return True
    return False


def hyperedge_from_record(rec: dict) -> dict:
    return {
        "edge_id": rec["record_id"],
        "description": rec["text"],
        "entities": [f"зал {rec['source']}"]
        + [
            f"{name}: {'да' if bit == '1' else 'нет'}"
            for name, bit in zip(FEATURES, rec["code"])
        ],
        "meta": {
            "source": rec["source"],
            "document": rec["source"],
            "object": rec["source"],
        },
        "code": rec["code"],
        "distractor": bool(rec.get("distractor")),
    }


def render_edge(edge: dict, public_id: str) -> str:
    meta = edge["meta"]
    keys = []
    for key in ("document", "version", "source", "object", "scenario"):
        if meta.get(key):
            keys.append(f"{key}={meta[key]}")
    return f"[{public_id}] " + "; ".join(keys) + " | " + edge["description"]


INSTRUCTION = (
    "Ты отвечаешь только по показанным записям. Нельзя додумывать отсутствующие сведения. "
    "Объединять сведения можно только внутри одного и того же источника. "
    "Если нужных сведений нет, ответь «недостаточно данных». "
    "Сначала напиши ровно одно слово: да, нет или недостаточно. "
    "Если ответ «да», назови источник и идентификаторы записей."
)


def public_ids(edges: list[dict]) -> dict[str, str]:
    return {edge["edge_id"]: f"e{i+1}" for i, edge in enumerate(edges)}


def render_prompt(question: str, edges: list[dict], grouped: bool) -> str:
    ids = public_ids(edges)
    lines = [INSTRUCTION, "", "Записи:"]
    if grouped:
        groups: dict[str, list[dict]] = {}
        for edge in edges:
            groups.setdefault(edge["meta"]["source"], []).append(edge)
        for source, items in groups.items():
            lines.append(f"Источник {source}:")
            for edge in items:
                lines.append("- " + render_edge(edge, ids[edge["edge_id"]]))
    else:
        for edge in edges:
            lines.append("- " + render_edge(edge, ids[edge["edge_id"]]))
    lines.extend(["", "Вопрос: " + question, "Ответ:"])
    return "\n".join(lines)


def apply_mode(edges: list[dict], allowed: list[str], mode: str) -> tuple[list[dict], bool]:
    allowed_set = set(allowed)
    if mode == "full":
        return list(edges), False
    if mode == "docfilter":
        docs = {
            edge["meta"]["document"]
            for edge in edges
            if edge["meta"]["source"] in allowed_set
        }
        return [edge for edge in edges if edge["meta"]["document"] in docs], False
    if mode == "group":
        return list(edges), True
    if mode == "project":
        return [edge for edge in edges if edge["meta"]["source"] in allowed_set], True
    raise ValueError(mode)


def verify_pair(pair: dict) -> None:
    allowed = pair["query"]["allowed_sources"]
    assert len(allowed) == 4 and len(set(allowed)) == 4
    for side_name, expect_triple in (("no", 0), ("yes", 1)):
        side = pair[side_name]
        records = side["records"]
        target = [rec for rec in records if not rec.get("distractor")]
        extra = [rec for rec in records if rec.get("distractor")]
        assert len(target) == 4 and len(extra) == 2
        assert {rec["source"] for rec in target} == set(allowed)
        assert all(rec["code"] != "111" for rec in extra)
        stats = room_stats([rec["code"] for rec in target])
        assert stats[0] == [2, 2, 2]
        assert stats[1] == [1, 1, 1]
        assert stats[2] == expect_triple
        gold = exhaustive_gold(records, allowed)
        assert gold == side["gold"]
        assert all(feature_present(records, allowed, i) for i in range(3))
        if gold == "yes":
            assert side["witness"]
            assert all(
                any(rec["source"] == name and rec["code"] == "111" for rec in records)
                for name in side["witness"]
            )
        else:
            assert side["witness"] == []


def leakage_report(item: dict, views: dict) -> dict:
    allowed = item["allowed_sources"]
    queried_in_allowed = {
        FEATURES[i]: feature_present(item["records"], allowed, i) for i in range(3)
    }
    project_edges = views["project"]["edges"]
    project_sources = {edge["meta"]["source"] for edge in project_edges}
    dropped_queried = []
    for i, name in enumerate(FEATURES):
        still = any(
            edge["meta"]["source"] in set(allowed) and edge["code"][i] == "1"
            for edge in project_edges
        )
        if queried_in_allowed[name] and not still:
            dropped_queried.append(name)
    return {
        "item_id": item["item_id"],
        "gold": item["gold"],
        "project_sources": sorted(project_sources),
        "project_equals_allowed": project_sources == set(allowed),
        "dropped_queried_facts": dropped_queried,
        "project_solves_by_intersection": False,
        "n_edges": {mode: len(views[mode]["edges"]) for mode in MODES},
    }


def build_synthetic_items(payload: dict) -> list[dict]:
    items = []
    for pair in payload["pairs"]:
        verify_pair(pair)
        for side_name in ("no", "yes"):
            side = pair[side_name]
            records = list(side["records"])
            rng(["order", side["item_id"]]).shuffle(records)
            items.append(
                {
                    "source": "synthetic",
                    "pair_id": pair["pair_id"],
                    "item_id": side["item_id"],
                    "gold": side["gold"],
                    "question": pair["question"],
                    "allowed_sources": pair["query"]["allowed_sources"],
                    "features": pair["features"],
                    "records": records,
                    "witness": side["witness"],
                }
            )
    return items


def main() -> None:
    payload = json.loads(PAIRS.read_text())
    assert payload["n_pairs"] == 100
    assert payload["seed"] == SEED
    assert len(payload["pairs"]) == 100
    items = build_synthetic_items(payload)
    assert len(items) == 200
    assert sum(item["gold"] == "yes" for item in items) == 100
    assert sum(item["gold"] == "no" for item in items) == 100

    hypergraph = []
    tasks = []
    leaks = []
    set_preds = []
    for item in items:
        edges = [hyperedge_from_record(rec) for rec in item["records"]]
        hypergraph.append(
            {
                "item_id": item["item_id"],
                "pair_id": item["pair_id"],
                "edges": edges,
            }
        )
        views = {}
        for mode in MODES:
            shown, grouped = apply_mode(edges, item["allowed_sources"], mode)
            prompt = render_prompt(item["question"], shown, grouped)
            for banned in (item["item_id"], item["pair_id"], "witness", "-yes-", "-no-"):
                assert banned not in prompt, banned
            views[mode] = {
                "edges": shown,
                "grouped": grouped,
                "prompt": prompt,
                "n_chars": len(prompt),
            }
            tasks.append(
                {
                    "source": "synthetic",
                    "pair_id": item["pair_id"],
                    "item_id": item["item_id"],
                    "gold": item["gold"],
                    "mode": mode,
                    "prompt": prompt,
                    "prompt_hash": digest(prompt),
                    "n_edges": len(shown),
                    "n_chars": len(prompt),
                    "edge_ids": [edge["edge_id"] for edge in shown],
                    "sources": [edge["meta"]["source"] for edge in shown],
                }
            )
        leak = leakage_report(item, views)
        assert leak["project_equals_allowed"], leak
        assert leak["dropped_queried_facts"] == [], leak
        if item["gold"] == "no":
            assert all(
                feature_present(
                    [
                        {
                            "source": edge["meta"]["source"],
                            "code": edge["code"],
                        }
                        for edge in views["project"]["edges"]
                    ],
                    item["allowed_sources"],
                    i,
                )
                for i in range(3)
            )
        leaks.append(leak)
        set_pred = exhaustive_gold(item["records"], item["allowed_sources"])
        assert set_pred == item["gold"]
        set_preds.append(
            {
                "item_id": item["item_id"],
                "pair_id": item["pair_id"],
                "gold": item["gold"],
                "pred": set_pred,
                "mode": "SET",
            }
        )

    hashes = {}
    for task in tasks:
        hashes.setdefault(task["mode"], []).append(task["prompt_hash"])
    identity = {}
    by_item = {}
    for task in tasks:
        by_item.setdefault(task["item_id"], {})[task["mode"]] = task["prompt_hash"]
    for a, b in (("full", "docfilter"), ("full", "group"), ("group", "project"), ("docfilter", "project")):
        same = sum(row[a] == row[b] for row in by_item.values())
        identity[f"{a}=={b}"] = f"{same}/{len(by_item)}"

    cap_ids = []
    yes_items = [item for item in items if item["gold"] == "yes"][:2]
    no_items = [item for item in items if item["gold"] == "no"][:2]
    for item in yes_items + no_items:
        cap_ids.append(item["item_id"])

    out = OUT / "synthetic"
    write_json(out / "items.json", items)
    write_json(out / "hypergraph.json", hypergraph)
    write_jsonl(out / "tasks.jsonl", tasks)
    write_json(out / "leakage.json", leaks)
    write_json(out / "set_oracle.json", set_preds)
    write_json(
        out / "manifest.json",
        {
            "source": "synthetic",
            "seed": SEED,
            "n_pairs": 100,
            "n_questions": 200,
            "modes": list(MODES),
            "mode_names": {
                "full": "исходный показ полного гиперграфа",
                "docfilter": "фильтр документов",
                "group": "группировка по метаданным без отбора",
                "project": "проекция допустимых гиперрёбер с группировкой",
            },
            "n_tasks": len(tasks),
            "unique_prompts": len({task["prompt_hash"] for task in tasks}),
            "mode_identity": identity,
            "capability_item_ids": cap_ids,
            "capability_mode": "group",
            "note": (
                "Стенд показывает заранее собранные гиперрёбра. "
                "Полный конвейер HyperGraphRAG здесь не запускается. "
                "Проекция фильтрует только допустимые залы из вопроса и не пересекает признаки."
            ),
        },
    )
    print(f"synthetic items={len(items)} tasks={len(tasks)}")
    print("mode identity", identity)
    print("wrote", out)


if __name__ == "__main__":
    main()

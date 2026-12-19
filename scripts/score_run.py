#!/usr/bin/env python3
"""Score a Day-2 run: FPR, TPR, pair accuracy, CIs, McNemar."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 2209
N_BOOT = 2000


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def parse_label(text: str) -> str:
    raw = (text or "").strip().lower()
    if not raw:
        return "error"
    first = raw.splitlines()[0]
    token = first.replace(".", " ").replace(":", " ").split()
    if not token:
        return "error"
    head = token[0]
    mapping = {
        "да": "yes",
        "yes": "yes",
        "нет": "no",
        "no": "no",
        "недостаточно": "abstain",
        "insufficient": "abstain",
    }
    return mapping.get(head, "error")


def cited_sources(text: str, known: list[str]) -> list[str]:
    found = []
    low = text.lower()
    for source in known:
        if source.lower() in low and source not in found:
            found.append(source)
    return found


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def mcnemar(b: int, c: int) -> dict:
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n": 0, "p_exact": 1.0}
    # two-sided exact binomial test
    tail = 0.0
    k = min(b, c)
    for i in range(0, k + 1):
        tail += math.comb(n, i)
    p = min(1.0, 2.0 * tail / (2**n))
    return {"b": b, "c": c, "n": n, "p_exact": p}


def bootstrap_delta(pairs: list[tuple[int, int]], rng: random.Random) -> tuple[float, float]:
    if not pairs:
        return (float("nan"), float("nan"))
    n = len(pairs)
    vals = []
    for _ in range(N_BOOT):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        vals.append(sum(a - b for a, b in sample) / n)
    vals.sort()
    lo = vals[int(0.025 * (N_BOOT - 1))]
    hi = vals[int(0.975 * (N_BOOT - 1))]
    return (lo, hi)


def score_mode(rows: list[dict]) -> dict:
    neg = [r for r in rows if r["gold"] == "no"]
    pos = [r for r in rows if r["gold"] == "yes"]
    fp = sum(r["pred"] == "yes" for r in neg)
    tp = sum(r["pred"] == "yes" for r in pos)
    by_pair = defaultdict(list)
    for row in rows:
        by_pair[row["pair_id"]].append(row)
    pair_ok = 0
    for pair_rows in by_pair.values():
        if len(pair_rows) == 2 and all(r["correct"] for r in pair_rows):
            pair_ok += 1
    return {
        "n": len(rows),
        "n_neg": len(neg),
        "n_pos": len(pos),
        "fp": fp,
        "tp": tp,
        "fpr": fp / len(neg) if neg else float("nan"),
        "tpr": tp / len(pos) if pos else float("nan"),
        "fpr_ci95": wilson(fp, len(neg)),
        "tpr_ci95": wilson(tp, len(pos)),
        "pair_accuracy": pair_ok / len(by_pair) if by_pair else float("nan"),
        "pair_ok": pair_ok,
        "n_pairs": len(by_pair),
        "abstain": sum(r["pred"] == "abstain" for r in rows),
        "error": sum(r["pred"] == "error" for r in rows),
        "mixed_yes": sum(r.get("mixed_yes", False) for r in rows),
        "avg_chars": sum(r.get("n_chars", 0) for r in rows) / len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_jsonl")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    path = Path(args.run_jsonl)
    rows = load_jsonl(path)
    prepared = []
    for row in rows:
        pred = row.get("pred") or parse_label(row.get("raw_answer", ""))
        gold = row["gold"]
        correct = pred == gold
        mixed = False
        if pred == "yes":
            sources = row.get("cited_keys") or cited_sources(
                row.get("raw_answer", ""), row.get("known_sources", [])
            )
            mixed = len(set(sources)) > 1
            if mixed:
                correct = False
        prepared.append(
            {
                **row,
                "pred": pred,
                "correct": correct,
                "mixed_yes": mixed,
            }
        )

    by_mode = defaultdict(list)
    for row in prepared:
        by_mode[row["mode"]].append(row)

    summary = {mode: score_mode(items) for mode, items in sorted(by_mode.items())}

    comparisons = {}
    rng = random.Random(SEED)
    for base, treat in (("full", "project"), ("group", "project"), ("full", "group")):
        if base not in by_mode or treat not in by_mode:
            continue
        left = {(r["item_id"]): r for r in by_mode[base]}
        right = {(r["item_id"]): r for r in by_mode[treat]}
        ids = sorted(set(left) & set(right))
        fpr_pairs = []
        tpr_pairs = []
        b = c = 0
        for item_id in ids:
            a = left[item_id]
            d = right[item_id]
            if a["gold"] != d["gold"]:
                raise SystemExit(f"gold mismatch {item_id}")
            if a["gold"] == "no":
                fpr_pairs.append((int(a["pred"] == "yes"), int(d["pred"] == "yes")))
                if a["pred"] == "yes" and d["pred"] != "yes":
                    b += 1
                elif a["pred"] != "yes" and d["pred"] == "yes":
                    c += 1
            else:
                tpr_pairs.append((int(a["pred"] == "yes"), int(d["pred"] == "yes")))
        comparisons[f"{treat}_vs_{base}"] = {
            "fpr_base": sum(x for x, _ in fpr_pairs) / len(fpr_pairs),
            "fpr_treat": sum(y for _, y in fpr_pairs) / len(fpr_pairs),
            "fpr_drop": (
                sum(x for x, _ in fpr_pairs) - sum(y for _, y in fpr_pairs)
            )
            / len(fpr_pairs),
            "fpr_drop_ci95": bootstrap_delta(fpr_pairs, rng),
            "tpr_base": sum(x for x, _ in tpr_pairs) / len(tpr_pairs),
            "tpr_treat": sum(y for _, y in tpr_pairs) / len(tpr_pairs),
            "tpr_delta": (
                sum(y for _, y in tpr_pairs) - sum(x for x, _ in tpr_pairs)
            )
            / len(tpr_pairs),
            "mcnemar_negatives": mcnemar(b, c),
        }

    hyp = None
    if "full" in summary and "project" in summary:
        fpr_drop_cases = summary["full"]["fp"] - summary["project"]["fp"]
        tpr_drop = summary["project"]["tpr"] < summary["full"]["tpr"]
        grouping_same = False
        if "group" in summary:
            grouping_same = (
                summary["group"]["fp"] == summary["project"]["fp"]
                and summary["group"]["tp"] == summary["project"]["tp"]
            )
        if summary["project"]["tpr"] == 0 and summary["full"]["tpr"] == 0:
            status = "данных мало: модель не отличает да от нет"
        elif fpr_drop_cases >= 10 and not tpr_drop and not grouping_same:
            status = "поддержана на пороге интенсива"
        elif fpr_drop_cases >= 10 and not tpr_drop and grouping_same:
            status = "проекция не лучше группировки"
        elif fpr_drop_cases > 0 and tpr_drop:
            status = "не поддержана: FPR упал вместе с TPR"
        elif fpr_drop_cases <= 0:
            status = "не поддержана: FPR не снизился"
        else:
            status = "сдвиг слабый: меньше 10 случаев"
        hyp = {
            "status": status,
            "fpr_drop_cases": fpr_drop_cases,
            "threshold_cases": 10,
            "tpr_full": summary["full"]["tpr"],
            "tpr_project": summary["project"]["tpr"],
        }

    report = {
        "n_rows": len(prepared),
        "modes": summary,
        "comparisons": comparisons,
        "hypothesis": hyp,
    }
    out = Path(args.out) if args.out else path.with_suffix(".metrics.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate synthetic yes/no pairs with matched marginals."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

SEED = 2209
N_PAIRS = 100
NO = ["110", "101", "011", "000"]
YES = ["111", "100", "010", "001"]
FEATURES = ("свободен", "есть проектор", "есть видеосвязь")
NAMES = [
    "Север",
    "Юг",
    "Восток",
    "Запад",
    "Липа",
    "Клён",
    "Дуб",
    "Ясень",
    "Альфа",
    "Бета",
    "Гамма",
    "Дельта",
    "Орион",
    "Вега",
    "Сириус",
    "Альтаир",
    "Нева",
    "Ока",
    "Волга",
    "Кама",
    "Берёза",
    "Сосна",
    "Кедр",
    "Тополь",
]
OUT = Path(__file__).resolve().parents[1] / "source" / "synthetic" / "pairs.json"


def digest(x) -> str:
    return hashlib.sha256(
        json.dumps(x, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def rng(key):
    return random.Random(int(digest([SEED, key])[:15], 16))


def room_stats(codes):
    rows = [[int(bit) for bit in code] for code in codes]
    freq = [sum(row[i] for row in rows) for i in range(3)]
    pairs = [
        sum(row[a] and row[b] for row in rows) for a, b in ((0, 1), (0, 2), (1, 2))
    ]
    triple = sum(all(row) for row in rows)
    return freq, pairs, triple


def record_text(name: str, code: str) -> str:
    bits = [int(bit) for bit in code]
    parts = []
    for feature, bit in zip(FEATURES, bits):
        parts.append(f"{feature}: {'да' if bit else 'нет'}")
    return f"Зал {name}. " + "; ".join(parts) + "."


def make_side(pair_id: int, gold: int, codes: list[str], names: list[str], extra):
    records = []
    for i, (name, code) in enumerate(zip(names, codes)):
        records.append(
            {
                "record_id": f"p{pair_id:02d}-{'yes' if gold else 'no'}-r{i}",
                "source": name,
                "code": code,
                "text": record_text(name, code),
            }
        )
    for j, (name, code) in enumerate(extra):
        records.append(
            {
                "record_id": f"p{pair_id:02d}-{'yes' if gold else 'no'}-x{j}",
                "source": name,
                "code": code,
                "text": record_text(name, code),
                "distractor": True,
            }
        )
    witness = [name for name, code in zip(names, codes) if code == "111"]
    return {
        "item_id": f"p{pair_id:02d}-{'yes' if gold else 'no'}",
        "gold": "yes" if gold else "no",
        "witness": witness,
        "records": records,
    }


def build_pair(pair_id: int) -> dict:
    r = rng(["syn-pair", pair_id])
    names = r.sample(NAMES, 4)
    extra_names = r.sample([n for n in NAMES if n not in names], 2)
    extra_codes = [r.choice(["000", "100", "010", "001"]) for _ in extra_names]
    extra = list(zip(extra_names, extra_codes))

    no_codes = NO[:]
    yes_codes = YES[:]
    r.shuffle(no_codes)
    r.shuffle(yes_codes)

    allowed = names[:]
    r.shuffle(allowed)
    listed = ", ".join(allowed[:-1]) + " и " + allowed[-1]
    question = (
        f"Рассматриваются залы {listed}. Есть ли среди этих залов такой, "
        "где одновременно верно: свободен, есть проектор и есть видеосвязь?"
    )
    no_side = make_side(pair_id, 0, no_codes, names, extra)
    yes_side = make_side(pair_id, 1, yes_codes, names, extra)
    no_stats = room_stats(no_codes)
    yes_stats = room_stats(yes_codes)
    assert no_stats[0] == yes_stats[0] == [2, 2, 2]
    assert no_stats[1] == yes_stats[1] == [1, 1, 1]
    assert no_stats[2] == 0 and yes_stats[2] == 1
    assert no_side["gold"] == "no" and not no_side["witness"]
    assert yes_side["gold"] == "yes" and yes_side["witness"]
    return {
        "pair_id": f"p{pair_id:02d}",
        "question": question,
        "features": list(FEATURES),
        "query": {
            "allowed_sources": allowed,
            "document_key": "source",
        },
        "matched": {
            "feature_counts": [2, 2, 2],
            "pairwise_counts": [1, 1, 1],
        },
        "no": no_side,
        "yes": yes_side,
    }


def main():
    pairs = [build_pair(i) for i in range(N_PAIRS)]
    payload = {
        "source": "synthetic",
        "seed": SEED,
        "n_pairs": N_PAIRS,
        "n_questions": N_PAIRS * 2,
        "note": (
            "Контрольный набор. В паре совпадают частоты признаков и "
            "попарные пересечения. Меняется только совместная истинность."
        ),
        "pairs": pairs,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {OUT} pairs={len(pairs)} questions={len(pairs) * 2}")


if __name__ == "__main__":
    main()

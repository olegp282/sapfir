#!/usr/bin/env python3
"""Independent checks for the day-1 room codes and the notebook mode P."""

from __future__ import annotations

import hashlib
import json
import random

SEED = 2209
NO = ["110", "101", "011", "000"]
YES = ["111", "100", "010", "001"]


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


def notebook_pair(i):
    r = rng(["syn", i])
    slots = list(range(6))
    r.shuffle(slots)
    out = []
    for last in [(0, 2), (1, 3)]:
        supports_idx = [(0, 1), (1, 2), last]
        supports = [{slots[x] for x in (*s, 4, 5)} for s in supports_idx]
        allowed = slots[:4]
        witness = [v for v in allowed if all(v in s for s in supports)]
        out.append(
            {
                "gold": int(bool(witness)),
                "allowed": allowed,
                "supports": supports,
            }
        )
    return out


def projection_p(case):
    allowed = set(case["allowed"])
    edges = [
        (j, i)
        for i in range(6)
        for j, support in enumerate(case["supports"])
        if i in support
    ]
    admissible = [e for e in edges if e[1] in allowed]
    valid = set(allowed)
    prefix = []
    for j in range(3):
        matching = [e for e in admissible if e[0] == j and e[1] in valid]
        valid = {e[1] for e in matching}
        prefix.extend(matching)
    facts = {e[0] for e in prefix}
    grouped = {}
    for fact, ctx in prefix:
        grouped.setdefault(ctx, set()).add(fact)
    complete = any(fs == {0, 1, 2} for fs in grouped.values())
    return facts, complete


def main():
    no_stats = room_stats(NO)
    yes_stats = room_stats(YES)
    print("NO ", no_stats)
    print("YES", yes_stats)
    assert no_stats[0] == yes_stats[0] == [2, 2, 2]
    assert no_stats[1] == yes_stats[1] == [1, 1, 1]
    assert no_stats[2] == 0 and yes_stats[2] == 1

    missing = complete_pos = n_neg = n_pos = 0
    for i in range(20):
        for case in notebook_pair(i):
            facts, complete = projection_p(case)
            if case["gold"] == 0:
                n_neg += 1
                missing += int(facts != {0, 1, 2})
            else:
                n_pos += 1
                complete_pos += int(complete)
    print(f"P negatives missing a queried fact: {missing}/{n_neg}")
    print(f"P positives with a complete grouped witness: {complete_pos}/{n_pos}")
    assert missing == n_neg == 20
    assert complete_pos == n_pos == 20
    print("ok")


if __name__ == "__main__":
    main()

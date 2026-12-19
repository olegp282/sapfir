"""Offline hard-v4. Self-contained paired experiment derived from harder_v3.py."""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 20261219
ATTRS = "ABCDE"
SHIFT = str.maketrans(ATTRS, "FGHIJ")
ALL = list(product((0, 1), repeat=3))
MISS = ALL[:-1]
DOSES = (0, 1, 3)
MODES = [f"{prefix}_{n}" for prefix in ("full", "group") for n in DOSES] + ["project", "project_neutral"]
INTRO = (
    "Все сведения полны. Каждая строка содержит ID факта, документ, контекст, "
    "объект и один признак. L и R — разные значения. Номер объекта локален для "
    "контекста. Совмещай только факты одного объекта в указанном контексте. "
    "Проверяй только запрошенные признаки. Верни только JSON с полями answer "
    "(yes, no или insufficient) и evidence_ids (список ID). Для yes укажи "
    "ровно три ID, подтверждающие условия. Для no и insufficient верни пустой список. "
    "Если совпадений нет, ответь no. Используй insufficient только при неполных данных."
)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def stream(seed, purpose):
    return random.Random(f"v4/{seed}/{purpose}")


def codes(r, prefix, count):
    return [prefix + str(i) for i in r.sample(range(10, 100), count)]


def block(r):
    """Couple two parity cosets by flipping one attribute in four rows.

    The 2 unused attributes depend only on the two unchanged columns. Each
    has balanced counts at each value of the column we will flip.
    """
    unchanged = r.sample(range(3), 2)
    change = 3 - sum(unchanged)
    inversions = [r.randrange(2), r.randrange(2)]
    base = [x for x in ALL if sum(x) % 2 == 0]
    r.shuffle(base)
    pairs = []
    for mask in base:
        extra = tuple(mask[i] ^ t for i, t in zip(unchanged, inversions))
        swapped = list(mask)
        swapped[change] ^= 1
        pairs.append((mask + extra, tuple(swapped) + extra))
    return pairs


def padding(r, target, cell):
    """Unchanged rows. Cover all seven nonmatches, including literal extremes."""
    masks = MISS[:]
    if cell is None:
        masks.append(r.choice(MISS))
    else:
        n0, n1 = cell
        masks.extend([(0, 0, 0)] * n0)
        for k, n in ((1, n1), (2, 37 - n0 - n1)):
            masks.extend(r.choices([x for x in MISS if sum(x) == k], k=n))
    decoys = list(product((0, 1), repeat=2)) * (len(masks) // 4)
    fixed = {}
    for bit in (0, 1):
        fixed[masks.index(tuple(int(t == bit) for t in target))] = (bit, bit)
        decoys.remove((bit, bit))
    r.shuffle(decoys)
    rows = [m + (fixed[i] if i in fixed else decoys.pop()) for i, m in enumerate(masks)]
    r.shuffle(rows)
    return [(row, row) for row in rows]


def plan(seed, cell):
    """Return one family, sharing positions and seeds across every condition."""
    r = stream(seed, "world")
    target = r.choice(ALL[1:-1])
    fields = r.sample(list(ATTRS), 5)
    required = {a: "LR"[v] for a, v in zip(fields, target)}
    contexts = codes(r, "C", 2)
    docs = codes(r, "D", 3)
    objects = codes(r, "O", 48)
    slots = []
    for scope, (n, switches) in enumerate(((48, 1), (20, 3))):
        positions = r.sample(objects, n)
        # Randomize document membership at block granularity. The main
        # treatment never moves objects between documents or contexts.
        blocks = [block(r) for _ in range(switches)]
        extra = padding(r, target, cell if scope == 0 else None)
        blocks.extend(extra[j:j+4] for j in range(0, len(extra), 4))
        doc_schedule = [docs[0]] * (8 if scope == 0 else 3)
        doc_schedule += [docs[scope + 1]] * (len(blocks) - len(doc_schedule))
        r.shuffle(doc_schedule)
        for bi, pack in enumerate(blocks):
            for j, options in enumerate(pack):
                vectors = []
                for x in options:
                    bits = tuple(t if bit else 1-t for bit, t in zip(x, target)) + x[3:]
                    vectors.append(dict(zip(fields, ("LR"[b] for b in bits))))
                slots.append((scope, contexts[scope], positions[4*bi+j], doc_schedule[bi], bi, vectors))
    ids = stream(seed, "ids").sample(range(100, 1000), 340)
    order = [(i, a, f"e{ids[5*i+j]}") for i in range(68) for j, a in enumerate(ATTRS)]
    stream(seed, "shuffle").shuffle(order)
    return contexts[0], required, slots, order


def materialize(design, positive, dose):
    target, required, slots, order = design
    facts, counts, found = [], Counter(), [[], []]
    for scope, ctx, obj, doc, bi, options in slots:
        values = options[int(bi < (dose if scope else positive))]
        facts.append((ctx, obj, doc, values))
        if all(values[k] == val for k, val in required.items()):
            found[scope].append(obj)
        for n in (1, 2):
            for keys in combinations(ATTRS, n):
                counts[ctx, doc, keys, tuple(values[a] for a in keys)] += 1
    check([len(a) for a in found] == [positive, dose], "witness count")
    for subset in (facts[:48], facts[48:]):
        vectors = {tuple(int(vals[a] == v) for a, v in required.items()) for *_, vals in subset}
        check(set(MISS) <= vectors, "missing profile")
        check({tuple(a*5) for a in "LR"} <= {tuple(vals.values()) for *_, vals in subset}, "endpoints")
    lines, evidence = [], []
    for i, a, rid in order:
        ctx, obj, doc, values = facts[i]
        lines.append((rid, doc, ctx, obj, a, values[a]))
        if ctx == target and obj in found[0] and a in required:
            evidence.append(rid)
    check(len(evidence) == 3*positive, "citation count")
    return lines, counts, sorted(evidence)


def formatted(design, lines, mode):
    target, required, _, _ = design
    if mode == "project":
        lines = [x for x in lines if x[2] == target]
    elif not mode.startswith("full"):
        lines = sorted(lines, key=lambda x: x[2])
    question = (f"Есть ли в контексте {target} один объект, у которого одновременно "
                + ", ".join(f"{k}={v}" for k, v in required.items()) + "?")
    out = [INTRO, question, "ID документ контекст объект признак"]
    for rid, doc, ctx, obj, a, val in lines:
        if mode == "project_neutral" and ctx != target:
            a = a.translate(SHIFT)
        out.append(f"{rid} {doc} {ctx} {obj} {a}={val}")
    return "\n".join(out), [x[0] for x in lines]


def families(seed):
    # Preserve v3's breadth of internal distractor counts. The randomized
    # strata are blocking variables, not additional replicates.
    def strata(n):
        r = stream(seed, f"cell/{n}")
        values = list(range(n)) * (100 // n) + r.sample(range(n), 100 % n)
        r.shuffle(values)
        return values
    for i, cell in enumerate(zip(strata(9), strata(30))):
        yield f"V{i:03d}", stream(seed, f"family/{i}").getrandbits(63), cell


def jobs(seed):
    for family, s, cell in families(seed):
        design = plan(s, cell)
        baseline = None
        flip = stream(s, "sides").randrange(2)
        for side in (0, 1):
            item = family + "-" + str(side)
            positive = side ^ flip
            target_lines = None
            for dose in DOSES:
                lines, counts, evidence = materialize(design, positive, dose)
                if baseline is None:
                    baseline = counts
                check(counts == baseline, "changed one- or two-way margins")
                inside = [row for row in lines if row[2] == design[0]]
                if dose == 0:
                    target_lines = inside
                check(inside == target_lines, "changed target slots")
                arms = [f"full_{dose}", f"group_{dose}"]
                if dose == 0:
                    # The same projected controls are reused for every dose.
                    arms.extend(["project", "project_neutral"])
                for mode in arms:
                    prompt, edge_ids = formatted(design, lines, mode)
                    request_id = digest(prompt.encode("utf-8"))
                    external = None if mode.startswith("project") else dose
                    private = dict(
                        request_id=request_id, source="hard-v4", family_id=family,
                        pair_id=family, item_id=item, mode=mode, seed=s, noise_cell=cell,
                        external_count=external,
                        external_witness=None if external is None else bool(external),
                        gold="yes" if positive else "no", evidence_ids=evidence,
                        n_edges=len(edge_ids), edge_ids=edge_ids,
                        expected_source=[design[0]] if positive else [],
                        arm=mode, pair=family, kind="json",
                    )
                    yield {"request_id":request_id, "prompt":prompt}, private


def export(directory, seed=SEED):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    unique, keys, lengths = {}, [], defaultdict(set)
    for public, key in jobs(seed):
        rid = public["request_id"]
        check(unique.setdefault(rid, public) == public, "digest collision")
        keys.append(key)
        lengths[key["mode"]].add((len(public["prompt"]), len(public["prompt"].encode())))
    check(len(keys) == 1600 and len({k["seed"] for k in keys}) == 100, "schedule")
    check(all(len(v) == 1 for v in lengths.values()), "unequal lengths")
    check(len({next(iter(v)) for m,v in lengths.items() if m != "project"}) == 1, "long arms")
    rows = list(unique.values())
    stream(seed, "public-order").shuffle(rows)
    stream(seed, "private-order").shuffle(keys)
    files = {"harder_v4.py": digest(Path(__file__).read_bytes())}
    for name, items in (("inputs.jsonl", rows), ("private_key.jsonl", keys)):
        path = out/name
        with path.open("w", encoding="utf8", newline="\n") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        files[name] = digest(path.read_bytes())
    report = dict(version="hard-v4", seed=seed, python=sys.version.split()[0],
                  families=100, pairs_per_arm=100, modes=MODES, logical_rows=len(keys),
                  unique_prompts=len(rows), objects_per_context=[48,20], queried=3, decoys=2,
                  chars_bytes={k:next(iter(v)) for k,v in lengths.items()}, sha256=files)
    (out/"manifest.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=ROOT/"generated")
    args = parser.parse_args()
    print(json.dumps(export(args.out, args.seed), indent=2))

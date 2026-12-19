"""Hard-v3. Standalone offline generator, Python 3.9+.
Run: python harder_v3.py --seed 20261219 --out generated_v3
The generator, renderer and verifier are included in this source file.
"""
from __future__ import annotations


# ----------------------------------------------------------------
# generator.py
"""Paired synthetic worlds. Pure Python, no model access."""

from copy import deepcopy
from itertools import product
from random import Random

# Each feature has exactly two explicit, mutually exclusive values.
SCHEMAS = {
    "rooms": ("зал", "расписание", {
        "проектор": ("есть", "нет"), "микрофон": ("есть", "нет"),
        "доска": ("есть", "нет"), "окна": ("есть", "нет"),
        "планировка": ("ряды", "круг"), "этаж": ("первый", "второй"),
        "экран": ("есть", "нет"), "перегородка": ("есть", "нет"),
    }),
    "rules": ("пункт регламента", "редакция", {
        "доступ": ("общий", "служебный"), "смена": ("дневная", "ночная"),
        "тип заявки": ("плановая", "срочная"), "зона": ("крытая", "открытая"),
        "согласование": ("устное", "письменное"), "носитель": ("бумага", "файл"),
        "тип объекта": ("склад", "цех"), "исполнитель": ("мастер", "оператор"),
    }),
    "events": ("событие", "сводка", {
        "место": ("терминал", "депо"), "время": ("утро", "вечер"),
        "канал": ("радио", "телефон"), "источник": ("пост", "патруль"),
        "статус": ("открыто", "закрыто"), "участок": ("запад", "восток"),
        "масштаб": ("локальный", "общий"), "связь": ("прямая", "резервная"),
    }),
}
DOMAINS = tuple(SCHEMAS)


def _rng(seed, name):
    # Separate streams prevent an edit to a distractor from changing the query.
    return Random(f"sapphire-v1/{seed}/{name}")


def _masks(k, flip, rng):
    """Matched pairs. Bit 1 means match to the requested categorical value."""
    bits = list(product((0, 1), repeat=k-1))
    rng.shuffle(bits)
    for part in bits:
        # All ones have parity k % 2. The other world reverses exactly one bit.
        missing = (k - sum(part)) % 2
        pos = part[:flip] + (missing,) + part[flip:]
        neg = part[:flip] + (1 - missing,) + part[flip:]
        yield pos, neg


def _noise(rng, k, policy, index):
    # Uniformly choose a subset of matching attributes; disallow a full match.
    if policy == "near":
        matches = k - 1
    elif policy == "far":
        matches = rng.randint(0, k - 2)
    elif policy == "mixed":
        matches = rng.randrange(k)
    else:  # Padded background includes explicit all-miss rows in BOTH worlds.
        matches = 0 if index == 0 else rng.randrange(k)
    chosen = set(rng.sample(range(k), matches))
    return tuple(int(i in chosen) for i in range(k))


def make_pair(seed: int, arity: int = 3, domain: str = "rooms",
              num_contexts: int = 2, external_noise: int = 0, internal_noise: int = 0,
              external_witness: bool = True, internal_policy: str = "mixed",
              padding: int = 0) -> tuple[dict, dict]:
    """Return two unlabeled cases, in seeded random order.

    Counts of extra objects are totals, not counts per outside context. Padding
    is additional shared background in the target context, separate from noise.
    The outside witness flag chooses between two parity blocks of equal size.
    """
    for key, val, lo, hi in (("seed", seed, 0, 2**64-1), ("arity", arity, 3, 6),
                             ("num_contexts", num_contexts, 1, 64),
                             ("internal_noise", internal_noise, 0, 5000),
                             ("external_noise", external_noise, 0, 5000),
                             ("padding", padding, 0, 5000)):
        if type(val) is not int or not lo <= val <= hi:
            raise ValueError(f"{key} must be an integer in [{lo}, {hi}]")
    if domain not in DOMAINS or internal_policy not in ("near", "far", "mixed"):
        raise ValueError("Unknown domain or internal_policy")
    if type(external_witness) is not bool:
        raise ValueError("external_witness must be bool")
    if num_contexts == 1 and (external_witness or external_noise):
        raise ValueError("Outside facts require at least two contexts")

    noun, context_name, schema = SCHEMAS[domain]
    attrs = _rng(seed, "attributes").sample(list(schema), arity)
    value_rng = _rng(seed, "required")
    required = {attr: value_rng.choice(schema[attr]) for attr in attrs}
    other = {a: next(v for v in schema[a] if v != required[a]) for a in attrs}
    contexts = [f"{context_name} {n}" for n in
                _rng(seed, "contexts").sample(range(1000, 10000), num_contexts)]
    target = contexts[0]
    query = {"context": target, "required": required}
    question = (f"Есть ли в контексте «{target}» хотя бы один объект типа «{noun}», "
                "у которого одновременно выполняются все условия? "
                + ", ".join(f"{k} = {v}" for k, v in required.items()) + ".")
    docs = [f"D{n}" for n in _rng(seed, "docs").sample(range(1000, 10000), num_contexts+1)]
    ids_rng = _rng(seed, "objects")
    used_ids = set()
    # An object's local number may recur in a different context. Its full key
    # always includes context. Neither the number nor the document encodes gold.
    pool = []
    worlds = ([], [])
    block = 2 ** (arity - 1)

    def allocate(i):
        while len(pool) <= i:
            n = ids_rng.randrange(10000, 100000)
            if n not in used_ids:
                used_ids.add(n)
                pool.append(f"O{n}")
        return pool[i]

    def append(ctx, index, pos, neg):
        obj = allocate(index)
        # One mixed source, one target-only source, remaining sources external.
        doc = docs[0] if index % 2 == 0 else docs[ctx+1]
        for rows, bits in zip(worlds, (pos, neg)):
            values = {a: (required[a] if bit else other[a]) for a, bit in zip(attrs, bits)}
            rows.append(dict(context=contexts[ctx], object_id=obj, document_id=doc, values=values))

    flip = _rng(seed, "flip").randrange(arity)
    for i, (yes, no) in enumerate(_masks(arity, flip, _rng(seed, "core"))):
        append(0, i, yes, no)
    for ctx in range(1, num_contexts):
        for i, (yes, no) in enumerate(_masks(arity, flip, _rng(seed, f"outside-{ctx}"))):
            mask = yes if ctx == 1 and external_witness else no
            append(ctx, i, mask, mask)

    for offset, count, policy, purpose in ((block, padding, "pad", "padding"),
                                            (block + padding, internal_noise, internal_policy, "inner")):
        r = _rng(seed, purpose)
        for i in range(count):
            mask = _noise(r, arity, policy, i)
            append(0, i + offset, mask, mask)
    r = _rng(seed, "outer")
    for i in range(external_noise):
        ctx = 1 + i % (num_contexts - 1)
        mask = _noise(r, arity, "mixed", i)
        append(ctx, block + i // (num_contexts - 1), mask, mask)

    order_seed = _rng(seed, "order").getrandbits(63)
    cases = []
    for rows in worlds:
        _rng(seed, "rows").shuffle(rows)
        cases.append(dict(rows=rows, query=deepcopy(query), question=question,
                          domain=domain, order_seed=order_seed))
    if _rng(seed, "sides").getrandbits(1):
        cases.reverse()
    return cases[0], cases[1]


# ----------------------------------------------------------------
# views.py
"""Deterministic, label-blind views of one synthetic world."""


import csv
from functools import lru_cache
from hashlib import blake2s
import io
import json

REPRESENTATIONS = ("split", "joint")
VIEW_MODES = ("full", "document", "grouped", "projected")
FORMATS = ("json", "table", "text")

_TASK = (
    "Используй только приведённые записи. Список исчерпывающий, все значения "
    "указаны явно. Все условия должны выполняться одновременно у одного объекта "
    "в запрошенном контексте. Объект определяется сочетанием context и object_id. "
    "Поле document_id обозначает источник.\n"
    "Верни только JSON с полями answer и evidence_ids. Если подходящий объект "
    "есть, укажи answer=\"yes\" и верни в evidence_ids список уникальных ID записей. "
    "Включи только записи, необходимые для подтверждения всех условий у одного "
    "подходящего объекта. Если подходящего "
    "объекта нет, укажи answer=\"no\". Только если данные противоречивы или неполны "
    "и ответ определить невозможно, укажи answer=\"insufficient\". В последних двух "
    "случаях укажи evidence_ids=[]."
)


@lru_cache(maxsize=8192)
def _identity(
    seed: int, representation: str, context: str, object_id: str, attribute: str | None
) -> tuple[str, bytes]:
    """Return opaque ID and independent shuffle key for a stable evidence slot."""
    key = json.dumps(
        [seed, representation, context, object_id, attribute],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")
    digest = blake2s(key, digest_size=16).digest()
    return "E" + digest[:8].hex(), digest[8:]


def _records(case: dict, representation: str) -> list[dict]:
    """Changing values or appending noise preserves existing IDs and relative order."""
    records = []
    ranks = {}
    for row in case["rows"]:
        context, obj = row["context"], row["object_id"]
        values = row["values"]
        attributes = values.keys() if representation == "split" else (None,)
        for attr in attributes:
            rid, rank = _identity(case["order_seed"], representation, context, obj, attr)
            if rid in ranks:
                raise ValueError(f"Duplicate fact slot or evidence ID collision: {rid}")
            ranks[rid] = rank
            # Only public fields enter the model prompt.
            records.append({
                "id": rid,
                "context": context,
                "object_id": obj,
                "document_id": row["document_id"],
                "values": {attr: values[attr]} if attr is not None else dict(sorted(values.items())),
            })
    records.sort(key=lambda r: (ranks[r["id"]], r["id"]))
    return records


def _select(records: list[dict], mode: str, target: str) -> list[dict]:
    if mode == "document":
        keep = {r["document_id"] for r in records if r["context"] == target}
        return [r for r in records if r["document_id"] in keep]
    if mode == "grouped":
        # Stable sort retains the full-view order within each context.
        return sorted(records, key=lambda r: r["context"])
    if mode == "projected":
        # One target context, already in the same order as in grouped.
        return [r for r in records if r["context"] == target]
    return records


def _format(records: list[dict], fmt: str) -> str:
    if fmt == "json":
        return json.dumps(records, ensure_ascii=False, separators=(",", ":"))
    if fmt == "table":
        out = io.StringIO()
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "context", "object_id", "document_id", "values"])
        for r in records:
            values = ", ".join(f"{k}={v}" for k, v in r["values"].items())
            writer.writerow([r["id"], r["context"], r["object_id"], r["document_id"], values])
        return out.getvalue().rstrip("\n")

    lines = []
    for r in records:
        facts = ", ".join(f"{k} — {v}" for k, v in r["values"].items())
        lines.append(
            f"Запись {r['id']} из документа {r['document_id']} относится "
            f"к объекту {r['object_id']} в контексте «{r['context']}». {facts}."
        )
    return "\n".join(lines)


def render(
    case: dict, representation: str = "split", mode: str = "full", fmt: str = "json"
) -> dict:
    """Return the question, visible evidence and a stand-alone model prompt."""
    if representation not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation: {representation!r}")
    if mode not in VIEW_MODES:
        raise ValueError(f"Unknown mode: {mode!r}")
    if fmt not in FORMATS:
        raise ValueError(f"Unknown format: {fmt!r}")

    records = _select(_records(case, representation), mode, case["query"]["context"])
    question = case["question"]
    prompt = f"{_TASK}\n\nВопрос\n{question}\n\nЗаписи\n{_format(records, fmt)}"
    return {"question": question, "records": records, "prompt": prompt}


# ----------------------------------------------------------------
# verify.py
"""Independent oracle, structural checks and citation-aware answer scoring.

Only the public case and view dictionaries are used. No generator, random seed
or parity convention is needed to compute the gold label.
"""


from collections import Counter
from itertools import combinations
from typing import Iterable


def witnesses(rows: Iterable[dict], query: dict) -> list[str]:
    """Exhaustively find complete matches in the requested context, on whole rows."""
    required = query["required"]
    return sorted(
        row["object_id"]
        for row in rows
        if row["context"] == query["context"]
        and all(row["values"].get(key) == value for key, value in required.items())
    )


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _attributes(values: object) -> bool:
    return isinstance(values, dict) and bool(values) and all(
        _text(k) and _text(v) for k, v in values.items()
    )


def _index(case: dict) -> dict[tuple[str, str], dict]:
    """Validate a source case and index its rows by the composite identity."""
    _check(isinstance(case, dict) and _text(case.get("question")), "Missing question")
    query = case.get("query")
    _check(isinstance(query, dict) and _text(query.get("context")), "Missing query context")
    _check(_attributes(query.get("required")), "Invalid query attributes")
    rows = case.get("rows")
    _check(isinstance(rows, list) and bool(rows), "No source rows")
    result = {}
    for row in rows:
        _check(isinstance(row, dict) and all(
            _text(row.get(field)) for field in ("context", "object_id", "document_id")
        ), "Invalid row identity")
        key = row["context"], row["object_id"]
        _check(key not in result, f"Duplicate object within context: {key}")
        _check(_attributes(row.get("values")) and row["values"].keys() == query["required"].keys(),
               f"Incomplete or unexpected attributes: {key}")
        result[key] = row
    _check(any(k[0] == query["context"] for k in result), "Target context is missing")
    return result


def validate_pair(a: dict, b: dict) -> None:
    """Reject mismatched worlds, shortcuts in low-order counts and invalid gold pairs.

    Matching counts for all (k-1)-attribute projections imply matching counts
    for every smaller subset by marginalization. Check full value tuples,
    including non-requested values, within the target context.
    """
    left, right = _index(a), _index(b)
    for field in ("question", "query", "domain", "order_seed"):
        _check(a.get(field) == b.get(field), f"Pair mismatch: {field}")
    _check(left.keys() == right.keys(), "Different object or context IDs")
    query = a["query"]
    context, required = query["context"], query["required"]
    _check(len(required) >= 2, "Pair requires at least two attributes")
    for key, row in left.items():
        other = right[key]
        _check(row["document_id"] == other["document_id"], f"Changed document: {key}")
        if key[0] != context:
            _check(row == other, f"Changed external row: {key}")

    targets = [[row["values"] for key, row in index.items() if key[0] == context]
               for index in (left, right)]
    for values in targets:
        for name, value in required.items():
            _check(any(v[name] == value for v in values), f"Missing target fact: {name}")
    for subset in combinations(required, len(required) - 1):
        counts = [Counter(tuple(v[k] for k in subset) for v in values) for values in targets]
        _check(counts[0] == counts[1], f"Unequal marginal counts: {subset}")
    totals = sorted(len(witnesses(index.values(), query)) for index in (left, right))
    _check(totals == [0, 1], f"Expected zero and one witnesses, got {totals}")


def validate_view(case: dict, view: dict, representation: str, mode: str) -> None:
    """Recover the expected facts independently for each selection rule.

    The check is on structured records. Rendering fidelity of free-form prompt
    text is a separate concern. The question and prompt must both be present.
    """
    source = _index(case)
    _check(representation in ("split", "joint"), "Unknown representation")
    _check(mode in ("full", "document", "grouped", "projected"), "Unknown mode")
    _check(isinstance(view, dict) and view.get("question") == case["question"],
           "Question changed")
    _check(_text(view.get("prompt")), "Empty prompt")
    _check(isinstance(view.get("records"), list), "Missing records")
    query = case["query"]
    scope = query["context"]
    target_docs = {row["document_id"] for key, row in source.items() if key[0] == scope}
    if mode == "document":
        expected = {k: v for k, v in source.items() if v["document_id"] in target_docs}
    elif mode == "projected":
        expected = {k: v for k, v in source.items() if k[0] == scope}
    else:
        expected = source

    fields = {"id", "context", "object_id", "document_id", "values"}
    width = 1 if representation == "split" else len(query["required"])
    rebuilt = {}
    ids = set()
    contexts = set()
    previous = None
    for rec in view["records"]:
        _check(isinstance(rec, dict) and rec.keys() == fields, "Unexpected record fields")
        rid = rec["id"]
        _check(_text(rid) and rid not in ids, "Missing or duplicate evidence ID")
        ids.add(rid)
        ctx, obj = rec["context"], rec["object_id"]
        _check(_text(ctx) and _text(obj), f"Invalid identity: {rid}")
        key = ctx, obj
        _check(key in expected, f"Unexpected object in {mode}: {key}")
        _check(expected[key]["document_id"] == rec["document_id"], f"Wrong document: {rid}")
        if mode == "grouped" and ctx != previous:
            _check(ctx not in contexts, f"Non-contiguous context: {ctx}")
            contexts.add(ctx)
            previous = ctx
        values = rec["values"]
        _check(isinstance(values, dict) and len(values) == width, f"Wrong record width: {rid}")
        if key not in rebuilt:
            rebuilt[key] = {"context": ctx, "object_id": obj, "values": {}}
        attrs = rebuilt[key]["values"]
        _check(attrs.keys().isdisjoint(values), f"Repeated attribute: {rid}")
        attrs.update(values)
    _check(rebuilt.keys() == expected.keys(), "Missing objects in view")
    for key, row in rebuilt.items():
        _check(row["values"] == expected[key]["values"], f"Changed or missing facts: {key}")
    _check(witnesses(rebuilt.values(), query) == witnesses(source.values(), query),
           "Changed gold witnesses")


def score_answer(case: dict, view: dict, answer: object) -> dict:
    """Score a decoded response against a validated view.

    gold and prediction are label strings (prediction=None if unrecognized).
    format_valid checks the response contract. label_correct ignores citations.
    false_positive counts an explicit yes on a negative question even if its
    evidence is invalid. evidence_valid is None for non-yes answers.
    mixed_context and mixed_object report multiple contexts or distinct object
    names among known citations. correct requires valid format, the right label
    and, for yes, one complete, compatible witness. reason identifies the error.
    An abstention is incorrect but is never itself a false positive.
    """
    query = case["query"]
    gold = "yes" if witnesses(case["rows"], query) else "no"
    payload = answer if isinstance(answer, dict) else {}
    prediction = payload.get("answer")
    if prediction not in ("yes", "no", "insufficient"):
        prediction = None
    ids = payload.get("evidence_ids")
    ids_ok = isinstance(ids, list) and all(_text(i) for i in ids)
    valid = (payload.keys() == {"answer", "evidence_ids"} and prediction is not None
             and ids_ok and (prediction == "yes" or not ids))
    result = {
        "gold": gold, "prediction": prediction, "format_valid": valid,
        "label_correct": prediction == gold, "evidence_valid": False if prediction == "yes" else None,
        "correct": False, "false_positive": prediction == "yes" and gold == "no",
        "mixed_context": False, "mixed_object": False, "reason": "invalid_format",
    }
    if not valid:
        return result
    if prediction == "insufficient":
        result["reason"] = "abstention"
    elif prediction == "no":
        result["correct"] = gold == "no"
        result["reason"] = "ok" if result["correct"] else "false_negative"
    else:
        by_id = {r["id"]: r for r in view["records"]}
        refs = [by_id[i] for i in ids if i in by_id]
        contexts = {r["context"] for r in refs}
        objects = {r["object_id"] for r in refs}
        result["mixed_context"] = len(contexts) > 1
        result["mixed_object"] = len(objects) > 1
        if not ids:
            result["reason"] = "missing_evidence"
        elif len(set(ids)) != len(ids):
            result["reason"] = "duplicate_evidence"
        elif len(refs) != len(ids):
            result["reason"] = "unknown_evidence"
        elif result["mixed_context"]:
            result["reason"] = "mixed_context"
        elif contexts != {query["context"]}:
            result["reason"] = "wrong_context"
        elif result["mixed_object"]:
            result["reason"] = "mixed_object"
        elif {k: v for r in refs for k, v in r["values"].items()} != query["required"]:
            result["reason"] = "incomplete_or_wrong_values"
        else:
            result["evidence_valid"] = True
            result["correct"] = gold == "yes"
            result["reason"] = "ok" if result["correct"] else "false_positive"
    return result


# ----------------------------------------------------------------
# harder_v3.py
"""Offline paired stress test. Original experiment code with dependencies inlined above."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent

MODES = {"full": "full", "docfilter": "document", "group": "grouped", "project": "projected"}
SIZES = {"full": 320, "docfilter": 280, "group": 320, "project": 240}
ATTRS = "ABCDE"
ALL = tuple(product((0, 1), repeat=3))
MISS = ALL[:-1]
SEED = 20261219


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def build(seed, lure, cell):
    """Use make_pair's parity block, recode values, add background and decoys."""
    r = random.Random(f"noise-v3/{seed}")
    pair = make_pair(seed, arity=3, num_contexts=2, external_witness=lure)
    old = pair[0]["query"]
    # Never make a constant code vector the target. Both literal endpoints
    # LLLLL and RRRRR are explicitly present in both worlds.
    target = r.choice(ALL[1:-1])
    fields = r.sample(list(ATTRS), 5)
    required = {a: "LR"[v] for a, v in zip(fields, target)}
    contexts = [f"C{i}" for i in r.sample(range(10, 100), 2)]
    docs = [f"D{i}" for i in r.sample(range(10, 100), 3)]
    objects = [f"O{i}" for i in r.sample(range(10, 100), 48)]
    query = {"context": contexts[0], "required": required}
    question = (f"Есть ли в контексте {contexts[0]} один объект, у которого одновременно "
                + ", ".join(f"{a}={v}" for a, v in required.items()) + "?")
    worlds = [dict(question=question, query=query, domain="codes",
                   order_seed=c["order_seed"], rows=[]) for c in pair]

    def core(c, inside):
        return [tuple(int(rec["values"][a] == value) for a, value in old["required"].items())
                for rec in c["rows"] if (rec["context"] == old["context"]) == inside]

    inside_masks = [core(c, True) for c in pair]
    flip, = [j for j in range(3) if inside_masks[0][0][j] != inside_masks[1][0][j]]
    keep = [j for j in range(3) if j != flip]
    for scope in range(2):
        # Each nonmatching triple occurs at least once. Extra near-misses and
        # the varying number of all-misses are identical on the two sides.
        if scope == 0:
            # Independently stratified frequencies of all misses and one-match
            # distractors. The one-match count covers every residue modulo 3.
            n0, n1 = cell
            n2 = 37 - n0 - n1
            background = list(MISS) + [(0,0,0)]*n0
            for matches,n in ((1,n1),(2,n2)):
                background += r.choices([p for p in MISS if sum(p)==matches], k=n)
        else:
            background = list(MISS) + r.choices(MISS, k=5)
        # Keep literal endpoint objects and balance the two decoy attributes.
        extras = list(product((0, 1), repeat=2)) * (len(background)//4)
        annotations = {}
        for bit in (0, 1):
            mask = tuple(int(t == bit) for t in target)
            annotations[background.index(mask)] = (bit, bit)
            extras.remove((bit, bit))
        r.shuffle(extras)
        padded = [(m, annotations[i] if i in annotations else extras.pop())
                  for i, m in enumerate(background)]
        r.shuffle(padded)
        positions = r.sample(objects, len(objects))
        # All four parity rows remain in the mixed document. Thus the
        # document filter keeps the external trap and half the external scope.
        core_masks = [core(c, scope == 0) for c in pair]
        invert = [r.randrange(2), r.randrange(2)]
        for side, world in enumerate(worlds):
            # These two distractors are constant between worlds and balanced
            # within each value of the changed attribute in the parity block.
            block = [(m, tuple(m[j] ^ bit for j, bit in zip(keep, invert)))
                     for m in core_masks[side]]
            for i, (mask, noise) in enumerate(block + padded):
                codes = tuple(t if m else 1-t for m, t in zip(mask, target)) + noise
                values = {a: "LR"[v] for a, v in zip(fields, codes)}
                world["rows"].append(dict(context=contexts[scope], object_id=positions[i],
                                          document_id=docs[0 if i < (32 if scope==0 else 8) else scope+1], values=values))
    return worlds


def validate(worlds, lure):
    a, b = worlds
    q = a["query"]
    check(q == b["query"] and a["question"] == b["question"], "different queries")
    check(len(q["required"]) == 3, "invalid query")
    check(a["rows"][48:] == b["rows"][48:], "different external facts")
    check(sorted(len(witnesses(w["rows"], q)) for w in worlds) == [0, 1], "wrong labels")
    for w in worlds:
        rows = w["rows"]
        check(len(rows) == len({(x["context"], x["object_id"]) for x in rows}) == 64, "keys")
        for inside in (True, False):
            subset = [x for x in rows if (x["context"] == q["context"]) == inside]
            check(len(subset) == (48 if inside else 16), "scope size")
            codes = {"".join(x["values"][k] for k in ATTRS) for x in subset}
            check({"LLLLL", "RRRRR"} <= codes, "missing common endpoints")
            masks = Counter(tuple(int(x["values"][k] == v) for k,v in q["required"].items())
                            for x in subset)
            check(set(MISS) <= masks.keys(), "missing nonmatch")
            if not inside:
                check(masks[(1, 1, 1)] == int(lure), "external match count")
    check(margins(a) == margins(b), "one- or two-way frequencies changed")


def margins(world):
    return Counter((x["context"], x["document_id"], keys, tuple(x["values"][a] for a in keys))
                   for x in world["rows"] for size in (1, 2) for keys in combinations(ATTRS, size))


def view(w, mode, mapping):
    records = render(w, "split", MODES[mode])["records"]
    check(len(records) == SIZES[mode], "record count")
    lines, cites, edge_ids, rebuilt = [], [], [], {}
    q = w["query"]
    matched = witnesses(w["rows"], q)
    for rec in records:
        rid = mapping[rec["id"]]
        edge_ids.append(rid)
        (key, value), = rec["values"].items()
        ctx, obj = rec["context"], rec["object_id"]
        lines.append(f"{rid} {rec['document_id']} {ctx} {obj} {key}={value}")
        values = rebuilt.setdefault((ctx, obj), {})
        check(key not in values, "duplicate attribute")
        values[key] = value
        if ctx == q["context"] and obj in matched and key in q["required"]:
            cites.append(rid)
    check(len(set(edge_ids)) == len(records), "ID collision")
    check(len(cites) == 3 * len(matched), "incomplete evidence")
    check(all(set(v) == set(ATTRS) for v in rebuilt.values()), "missing attribute")
    original = {(r["context"],r["object_id"]): r["values"] for r in w["rows"]}
    check(all(original[k] == v for k,v in rebuilt.items()), "changed values")
    check(all(k in rebuilt for k in original if k[0] == q["context"]), "target dropped")
    prompt = (
        "Все сведения полны. Каждая строка содержит ID факта, документ, контекст, "
        "объект и один признак. L и R — разные значения. Номер объекта локален для "
        "контекста. Совмещай только факты одного объекта в указанном контексте. "
        "Проверяй только запрошенные признаки. Верни только JSON с полями answer "
        "(yes, no или insufficient) и evidence_ids (список ID). Для yes укажи "
        "ровно три ID, подтверждающие условия. Для no и insufficient верни пустой список. "
        "Если совпадений нет, ответь no. Используй insufficient только при неполных данных.\n"
        + w["question"] + "\nID документ контекст объект признак\n" + "\n".join(lines)
    )
    return prompt, cites, edge_ids


def export(out, seed=SEED):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"schedule/{seed}")
    flags = [True, False] * 50
    rng.shuffle(flags)
    def stratify(width):
        rr = random.Random(f"hard-v3/{seed}/strata/{width}")
        values=list(range(width))*(100//width)+rr.sample(range(width),100%width)
        rr.shuffle(values)
        return values
    cells = list(zip(stratify(9),stratify(30)))
    items, lengths, condition_counts = [], {}, Counter()
    for i, lure in enumerate(flags):
        pair_seed = rng.getrandbits(63)
        worlds = build(pair_seed, lure, cells[i])
        validate(worlds, lure)
        other = build(pair_seed, not lure, cells[i])
        validate(other, not lure)
        for u, v in zip(worlds, other):
            check(u["rows"][:48] == v["rows"][:48], "trap altered target")
            check(margins(u) == margins(v), "trap altered pairwise counts")
        ids = sorted(r["id"] for r in render(worlds[0])["records"])
        mapping = dict(zip(ids, (f"e{n}" for n in rng.sample(range(100, 1000), len(ids)))))
        pid = f"H{i:03d}"
        for mode in MODES:
            last = None
            for side, w in enumerate(worlds):
                prompt, cites, edges = view(w, mode, mapping)
                signature = (len(prompt), len(prompt.encode()), edges)
                check(last is None or last == signature, "pair length or order changed")
                last = signature
                lengths[mode] = len(prompt)
                gold = "yes" if cites else "no"
                condition_counts[(mode, lure, gold)] += 1
                rid = hashlib.sha256(f"hard-v3/{seed}/{pid}/{side}/{mode}".encode()).hexdigest()
                public = dict(request_id=rid, mode=mode, prompt=prompt)
                private = dict(request_id=rid, source="hard", pair_id=pid, item_id=f"{pid}-{side}",
                               mode=mode, seed=pair_seed, noise_cell=cells[i], external_witness=lure, gold=gold,
                               evidence_ids=cites, edge_ids=edges, n_edges=len(edges),
                               expected_source=[w["query"]["context"]] if cites else [])
                items.append((public, private))
    check(len(condition_counts) == 16 and set(condition_counts.values()) == {50}, "imbalance")
    check(len({p["request_id"] for p,_ in items}) == 800, "request IDs")
    rng.shuffle(items)
    for col, filename in enumerate(("inputs.jsonl","private_key.jsonl")):
        with (out / filename).open("w", encoding="utf-8", newline="\n") as f:
            for item in items:
                f.write(json.dumps(item[col], ensure_ascii=False) + "\n")
    files = [Path(__file__), out/"inputs.jsonl", out/"private_key.jsonl"]
    manifest = dict(version="hard-v3", seed=seed, pairs=100, requests=len(items),
                    python=sys.version.split()[0], external_match_pairs=50,
                    records_per_mode=SIZES, prompt_chars=lengths,
                    objects_per_context=[48,16], requested=3, decoys=2,
                    sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE/"generated_v3")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    print(json.dumps(export(args.out, args.seed), indent=2))

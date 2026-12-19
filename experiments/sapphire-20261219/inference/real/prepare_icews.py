"""Offline ICEWS14 pilot. Usage: python prepare_icews.py PATH_TO_ICEWS."""
import argparse
import json
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
from zipfile import ZipFile

REV = "462141693b1c9c2ece49384fab41955eae89471a"
SHA = {
    "meta.json": "886604155bc8f6973e0ba5c18f5b01ec001b191ded306ba6b26d350eb873f49b",
    "Pt.zip": "1f42b5df43ac5f8e47f4654b18a1b31351407821e393bb2fa887c1718aedeef0",
    "Pe.zip": "f950fb37d4742d60e15d602609284bf85a51953e040752cc7273552eb42cebb7",
}


def check(value, label):
    if not value:
        raise ValueError(label)


def events(root, mode, part):
    result = set()
    with ZipFile(root / (mode + ".zip")) as archive, archive.open(part + ".jsonl") as f:
        for line in f:
            data = json.loads(line)
            check(data["query_name"] == mode, "Unexpected query type")
            s, r, fixed = data["query"]
            for free in data["answer"]:
                o, t = (fixed, free) if mode == "Pt" else (free, fixed)
                result.add((s, r, o, t))
    return result


def load(root):
    for name, digest in SHA.items():
        check(sha256((root / name).read_bytes()).hexdigest() == digest, name)
    meta = json.loads((root / "meta.json").read_text(encoding="utf8"))
    entities, rels, dates = [
        {q["id"]: q["name"] for q in meta[key + "2idx"]}
        for key in ("entity", "relation", "timestamp")
    ]
    corpus = set()
    for split in ("train", "valid", "test"):
        points = events(root, "Pt", split)
        check(points == events(root, "Pe", split), "Projections disagree")
        check(len(points) == meta[split + "_triples_count"], "Split size")
        check(not corpus.intersection(points), "Non-disjoint splits")
        corpus.update(points)
    check(len(corpus) == 90730, "Snapshot size")
    days = defaultdict(set)
    for s, r, o, t in corpus:
        d = dates[t]
        days[s, r, o, d[:7]].add(d)
    return entities, rels, days


def make(root):
    entities, rels, days = load(root)
    pairs = defaultdict(list)
    for line in (root / "generated" / "gold.jsonl").read_text(encoding="utf8").splitlines():
        item = json.loads(line)
        pairs[item["pair"]].append(item)
    check(len(pairs) == 325, "Unexpected candidate set")
    candidates = defaultdict(list)
    for key, questions in sorted(pairs.items()):
        check(sorted(q["answer"] for q in questions) == ["No", "Yes"], "Pair labels")
        first, second = questions
        s = first["subject_id"]
        triple = first["relation_object_ids"]
        check(len(set(map(tuple, triple))) == 3, "Three distinct links required")
        check(s == second["subject_id"] and triple == second["relation_object_ids"]
              and first["month"] != second["month"], "Unmatched questions")
        frequencies = []
        for q in questions:
            sets = [days[s, r, o, q["month"]] for r, o in triple]
            intersections = [sorted(x & y) for x, y in combinations(sets, 2)]
            hits = sorted(set.intersection(*sets))
            check(min(map(len, sets)) >= 2 and all(intersections), "Missing pairwise support")
            check(intersections == q["dates_ab_ac_bc"] and hits == q["witness_dates"]
                  and bool(hits) == (q["answer"] == "Yes"), "Raw fact mismatch")
            frequencies.append(list(map(len, sets + intersections)))
        if sum(len(q["witness_dates"]) for q in questions) != 1:
            continue
        distance = sum(abs(a-b) for a, b in zip(*frequencies))
        candidates[s].append((distance, key))

    # One subject per pair. Pick the closest frequency match within subject.
    subjects = sorted(candidates)
    Random(91217).shuffle(subjects)
    check(len(subjects) >= 20, "Insufficient subjects")
    sample = []
    for s in subjects[:20]:
        _, key = min(candidates[s])
        questions = pairs[key]
        triple = questions[0]["relation_object_ids"]
        codes = dict(zip("ABC", triple))
        mapping = " | ".join(f"{c} = {rels[r]} -> {entities[o]}" for c, (r, o) in codes.items())
        facts = [(dt, code) for month in sorted(q["month"] for q in questions)
                 for code, (r, o) in codes.items() for dt in sorted(days[s, r, o, month])]
        rng = Random("ice-pilot/" + key)
        rng.shuffle(facts)
        ids = rng.sample(range(1000, 10000), len(facts))
        rows = [dict(id=f"E{i}", context=d[:7], text=f"{d} | {code}")
                for i, (d, code) in zip(ids, facts)]
        by_day = defaultdict(dict)
        for row in rows:
            d, code = row["text"].split(" | ")
            by_day[d][code] = row["id"]
        for q in sorted(questions, key=lambda x: x["id"]):
            month = q["month"]
            hits = [d for d, links in by_day.items() if d[:7] == month and len(links) == 3]
            check(hits == q["witness_dates"], "Rendered evidence mismatch")
            proof = [by_day[hits[0]][c] for c in codes] if hits else []
            question = (
                f"В месяце {month} зарегистрированы ли в журнале все три связи A, B и C "
                f"для субъекта «{entities[s]}» в один и тот же календарный день? "
                f"Каждая запись — одна связь с датой. {mapping}. "
                "При ответе yes укажи ID трёх записей за этот день."
            )
            source = f"linxy/ICEWS14@{REV} | Pt,Pe train+valid+test | subject={s} | links={triple} | qid={q['id']}"
            sample.append(dict(pair_id="ice-" + key, question=question, rows=rows,
                               allowed=[month], gold="yes" if hits else "no",
                               evidence_ids=proof, source=source))
    return sample


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("icews_cases.jsonl"))
    args = parser.parse_args()
    result = make(args.root)
    with args.output.open("w", encoding="utf8", newline="\n") as out:
        for example in result:
            out.write(json.dumps(example, ensure_ascii=False) + "\n")
    sizes = [len(q["rows"]) for q in result]
    print(len(result), "questions,", sum(q["gold"] == "yes" for q in result), "yes,",
          min(sizes), "-", max(sizes), "records per input, average", sum(sizes)/len(sizes))

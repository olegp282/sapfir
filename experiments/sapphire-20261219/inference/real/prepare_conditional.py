"""Build a 10-pair conditional lookup diagnostic from local ConditionalQA dev.

These are new paired questions about the supplied evidence, not the official
dev task or present-day legal guidance. The conditions and answer-bearing
spans below were reviewed against the source. No web access is used.
"""

import argparse
import hashlib
import json
import random
import re
from html import unescape
from pathlib import Path

SOURCE_SHA256 = "a06cfe3e8b3ffe04f2652a2dbd912b647eb4448b724585c891539344b02fb7c7"

# Each entry records a question and two distinct scopes in source order.
# Evidence positions are zero-based in the exact source snapshot checked below.
PAIRS = [
    (12, 'Is the weekly foster care tax relief per child listed as £250?', ('Child under 11', (4, 5)), ('Child aged 11 or over', (4, 6)), '£250'),
    (21, 'Is the stated Housing Benefit reduction 14% of the eligible rent?', ('1 spare bedroom', (2, 3)), ('2 or more spare bedrooms', (2, 4)), '14%'),
    (65, 'After CBT, is the stated minimum age for this vehicle 17?', ('Moped', (2, 3)), ('Motorcycle up to 125cc and up to 11kW', (2, 4)), '17 or over'),
    (67, 'Is the listed maximum postgraduate loan £11,222?', ('Course started between 1 August 2020 and 31 July 2021', (0, 2)), ('Course started between 1 August 2019 and 31 July 2020', (0, 3)), '£11,222'),
    (97, 'Is the listed redundancy pay for this full year of employment half a week’s pay?', ('Full year of employment from age 25 to 26', (0, 2)), ('Full year of employment from age 20 to 21', (0, 3)), 'half a week’s pay'),
    (131, 'Is the stated capital allowance rate 18%?', ('Main pool', (0, 1)), ('Integral features of a building', (2, 3)), '18%'),
    (133, 'In the worked example, does this tax return cover the period ending 31 May 2014?', ('First tax return', (0, 7)), ('Second tax return', (0, 8)), '31 May 2014'),
    (142, 'Is the listed monthly Bereavement Support Payment £350?', ('Higher rate', (1, 2)), ('Lower rate', (1, 3)), '£350'),
    (186, 'Is the local council the usual authority named for a road compensation claim?', ('Local road', (1, 2)), ('Major road other than the M25', (1, 3)), 'your local council'),
    (207, 'Is the time limit for backdating a pre-registration VAT claim 6 months?', ('Goods the business still has', (1, 2)), ('Services', (1, 3)), '6 months'),
]


def clean(raw):
    return " ".join(unescape(re.sub(r"<[^>]+>", "", raw)).split())


def prepare(src):
    raw = src.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unreviewed source snapshot. Verify the evidence before reuse.")
    data = {entry["id"]: entry for entry in json.loads(raw)}
    rng = random.Random(73029)
    result = []
    for index, question, left, right, target in PAIRS:
        item = data[f"dev-{index}"]
        if item["not_answerable"]:
            raise ValueError(item["id"])
        rows, sources, matches = [], [], []
        for scope, positions in (left, right):
            spans = [clean(item["evidences"][pos]) for pos in positions]
            rid = f"E{rng.randrange(100000, 1000000)}"
            rows.append({"id": rid, "context": scope, "text": " ".join(spans)})
            sources.append(f"{rid}=evidences[{','.join(map(str, positions))}]")
            matches.append(any(target in span for span in spans))
        if sum(matches) != 1 or rows[0]["id"] == rows[1]["id"]:
            raise ValueError(f"Invalid pair at {item['id']}")
        scenarios = list(zip(rows, matches))
        rng.shuffle(rows)
        rng.shuffle(scenarios)
        for chosen, yes in scenarios:
            result.append({
                "pair_id": f"conditional-{item['id']}",
                "question": f"According to the supplied extract, consider this case: {chosen['context']}. {question}",
                "rows": rows,
                "allowed": [chosen["context"]],
                "gold": "yes" if yes else "no",
                "evidence_ids": [chosen["id"]] if yes else [],
                "source": f"ConditionalQA {item['id']} | {item['url']} | " + " | ".join(sources),
            })
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("conditionaldev.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("conditional.jsonl"))
    args = parser.parse_args()
    records = prepare(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    print(f"{len(records) // 2} reviewed pairs from {args.input.name}")

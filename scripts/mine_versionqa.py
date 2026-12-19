#!/usr/bin/env python3
"""Mine VersionQA-Legal pairs: three provisions, queried version, mixed versions."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "source" / "VersionQA-Legal" / "corpus"
OUT = ROOT / "stand" / "versionqa"
SEED = 2209
N_PAIRS = 20
MODES = ("full", "docfilter", "group", "project")

ACT_TITLES = {
    "data_protection_act_2018": "Data Protection Act 2018",
    "equality_act_2010": "Equality Act 2010",
    "finance_act_2003": "Finance Act 2003",
    "income_tax_earnings_pensions_act_2003": "Income Tax (Earnings and Pensions) Act 2003",
    "localism_act_2011": "Localism Act 2011",
}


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


def clean_markdown(text: str) -> str:
    text = re.sub(r"\[\[F\d+\]\([^)]+\)", "", text)
    text = re.sub(r"\[F\d+\]", "", text)
    text = re.sub(r"\[S\.[^\]]+\]\([^)]+\)", "", text)
    text = re.sub(r"\(#(?:commentary|reference)[^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"Textual Amendments.*?(?=\n\n|\Z)", " ", text, flags=re.S)
    text = text.replace("\u00a0", " ")
    text = text.replace("**", "")
    return text


def junk_text(text: str) -> bool:
    low = text.lower()
    if any(
        token in low
        for token in (
            "commentary",
            "textual amendments",
            "view the commentary",
            "go to ",
            "valid from",
            "commencement information",
            "modifications etc",
        )
    ):
        return True
    if ". . ." in text:
        return True
    if "..." in text or "…" in text:
        return True
    if text.startswith("Finance Act") or text.startswith("Income Tax") or text.startswith("Equality Act") or text.startswith("Data Protection") or text.startswith("Localism Act"):
        return True
    if "U.K." in text or "E+W" in text:
        return True
    words = re.findall(r"[A-Za-z]{3,}", text)
    return len(words) < 8


def normalize(text: str) -> str:
    text = clean_markdown(text)
    text = text.replace("]", "")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+(U\.K\.|E\+W\+S\.?|E\+W\.?|S\.?)$", "", text).strip()
    return text


def version_of(path: Path) -> str:
    return path.stem.split("_")[-1]


def part_files(part_dir: Path) -> list[Path]:
    return sorted(part_dir.glob("*.md"), key=version_of)


def searchable_text(text: str) -> str:
    text = clean_markdown(text)
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line == "---":
            continue
        if line.startswith("Source:") or line.startswith("Version:"):
            continue
        if line in {"Commencement Information", "Extent Information", "Textual Amendments"}:
            continue
        if line.startswith("Valid from"):
            continue
        if line.startswith("#"):
            line = re.sub(r"^#+\s*", "", line)
        if line.startswith("#"):
            line = re.sub(r"^#+\s*", "", line)
        line = line.replace("**", "")
        lines.append(line)
    return normalize(" ".join(lines))


HEADING = re.compile(
    r"^(?:#{1,6}\s*)?(?:\d+[A-Z]{0,2}|[A-Z]?\d+[A-Z]?)\s*[A-Z].{0,80}$"
)
PROVISION = re.compile(r"^(\(\d+[A-Z]?\)|\([a-z]\)|\d+[A-Z]?\(|\d+[A-Z]?\s|[A-Z]?\d+[A-Z]?\(|-\s)")


def split_blocks(text: str) -> list[str]:
    text = clean_markdown(text)
    lines = []
    skip_notes = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line == "---":
            continue
        if line.startswith("Source:") or line.startswith("Version:"):
            continue
        if line in {"Commencement Information", "Extent Information", "Textual Amendments"}:
            skip_notes = True
            continue
        if skip_notes:
            if line.startswith("#") or PROVISION.match(line) or HEADING.match(line.lstrip("#").strip()):
                skip_notes = False
            else:
                continue
        if line.startswith("Valid from"):
            continue
        if line.startswith("#"):
            line = re.sub(r"^#+\s*", "", line)
        line = line.replace("**", "").strip()
        if line:
            lines.append(line)
    blocks = []
    buf = []

    def flush():
        if buf:
            blocks.append(normalize(" ".join(buf)))

    for line in lines:
        starts = bool(PROVISION.match(line) or HEADING.match(line) or line.startswith("- "))
        if starts and buf:
            flush()
            buf = [line]
        else:
            buf.append(line)
    flush()
    out = []
    for block in blocks:
        if 80 <= len(block) <= 280 and not junk_text(block):
            if re.search(r"(?:^|\.\s)\d+[A-Z]{0,2}[A-Z][A-Za-z].*U\.K\.", block):
                continue
            if "Words in " in block or " inserted (" in block or " substituted (" in block:
                continue
            if re.search(r"[A-Za-z]U\.K\.", block):
                continue
            out.append(block)
    return out


def present(snippet: str, body: str) -> bool:
    return normalize(snippet) in body


INSTRUCTION = (
    "Answer only from the records shown. Do not use outside knowledge of the statute. "
    "Combine records only within the same document and version. "
    "If the shown records are not enough, answer insufficient. "
    "Write exactly one first word: yes, no, or insufficient. "
    "If the answer is yes, name the document, version, and record ids."
)


def render_edge(edge: dict, public_id: str) -> str:
    meta = edge["meta"]
    return (
        f"[{public_id}] document={meta['document']}; version={meta['version']} | "
        + edge["description"]
    )


def render_prompt(question: str, edges: list[dict], grouped: bool) -> str:
    ids = {edge["edge_id"]: f"e{i+1}" for i, edge in enumerate(edges)}
    lines = [INSTRUCTION, "", "Records:"]
    if grouped:
        groups: dict[tuple[str, str], list[dict]] = {}
        for edge in edges:
            key = (edge["meta"]["document"], edge["meta"]["version"])
            groups.setdefault(key, []).append(edge)
        for (document, version), items in groups.items():
            lines.append(f"Document {document}, version {version}:")
            for edge in items:
                lines.append("- " + render_edge(edge, ids[edge["edge_id"]]))
    else:
        for edge in edges:
            lines.append("- " + render_edge(edge, ids[edge["edge_id"]]))
    lines.extend(["", "Question: " + question, "Answer:"])
    return "\n".join(lines)


def apply_mode(edges, query, mode):
    document = query["document"]
    version = query["version"]
    if mode == "full":
        return list(edges), False
    if mode == "docfilter":
        docs = {
            edge["meta"]["document"]
            for edge in edges
            if edge["meta"]["document"] == document and edge["meta"]["version"] == version
        }
        return [edge for edge in edges if edge["meta"]["document"] in docs], False
    if mode == "group":
        return list(edges), True
    if mode == "project":
        return [
            edge
            for edge in edges
            if edge["meta"]["document"] == document and edge["meta"]["version"] == version
        ], True
    raise ValueError(mode)


def load_corpus():
    parts = []
    for act_dir in sorted(CORPUS.iterdir()):
        if not act_dir.is_dir():
            continue
        for part_dir in sorted(act_dir.iterdir()):
            if not part_dir.is_dir():
                continue
            files = part_files(part_dir)
            if len(files) < 3:
                continue
            versions = {}
            for path in files:
                raw = path.read_text(encoding="utf-8")
                versions[version_of(path)] = {
                    "path": str(path.relative_to(ROOT)),
                    "raw": raw,
                    "clean": searchable_text(raw),
                    "blocks": split_blocks(raw),
                }
            parts.append(
                {
                    "act": act_dir.name,
                    "part": part_dir.name,
                    "document": f"{act_dir.name}/{part_dir.name}",
                    "versions": versions,
                }
            )
    return parts


def candidate_snippets(part: dict) -> list[dict]:
    inv = defaultdict(set)
    texts = {}
    for version, payload in part["versions"].items():
        for block in payload["blocks"]:
            inv[block].add(version)
            texts[block] = block
    n_ver = len(part["versions"])
    out = []
    for snippet, vers in inv.items():
        if 0 < len(vers) < n_ver:
            out.append({"text": snippet, "versions": sorted(vers)})
    out.sort(key=lambda row: (-len(row["versions"]), -len(row["text"])))
    return out


def pick_triple(cands, yes_version, no_version, mixed_versions, r):
    yes_ok = [c for c in cands if yes_version in c["versions"]]
    no_missing = [c for c in cands if no_version not in c["versions"]]
    if len(yes_ok) < 3 or not no_missing:
        return None
    missing = r.choice(no_missing)
    others = [c for c in yes_ok if c["text"] != missing["text"] and no_version in c["versions"]]
    if len(others) < 2:
        others = [c for c in yes_ok if c["text"] != missing["text"]]
    if len(others) < 2:
        return None
    a, b = r.sample(others, 2)
    triple = [a, b, missing]
    r.shuffle(triple)
    mixed = set(mixed_versions)
    for cond in triple:
        if not (set(cond["versions"]) & mixed):
            return None
    return triple


def neighbor_part(parts, current, r):
    same = [p for p in parts if p["act"] == current["act"] and p["document"] != current["document"]]
    pool = same or [p for p in parts if p["document"] != current["document"]]
    return r.choice(pool)


def build_item(pair_id, side, part, query_version, triple, mixed_versions, distractor, bodies):
    document = part["document"]
    question = (
        f"In the {query_version} version of {ACT_TITLES[part['act']]}, {part['part'].replace('_', ' ')}, "
        "are all three of the following provisions in force?\n"
        + "\n".join(f"{i+1}. {cond['text']}" for i, cond in enumerate(triple))
    )
    edges = []
    n = 0
    for version in mixed_versions:
        body = bodies[part["document"]][version]
        shown = []
        for cond in triple:
            if present(cond["text"], body):
                shown.append(cond["text"])
        extras = [
            block
            for block in part["versions"][version]["blocks"]
            if block not in shown and not junk_text(block)
        ]
        extras = extras[:6]
        for text in shown + extras:
            n += 1
            edges.append(
                {
                    "edge_id": f"{pair_id}-{side}-e{n}",
                    "description": text,
                    "entities": [document, version],
                    "meta": {
                        "document": document,
                        "version": version,
                        "source": f"{document}@{version}",
                    },
                }
            )
    dist_ver = next(iter(distractor["versions"]))
    dist_blocks = [
        block for block in distractor["versions"][dist_ver]["blocks"] if not junk_text(block)
    ]
    for text in dist_blocks[:4]:
        n += 1
        edges.append(
            {
                "edge_id": f"{pair_id}-{side}-d{n}",
                "description": text,
                "entities": [distractor["document"], dist_ver],
                "meta": {
                    "document": distractor["document"],
                    "version": dist_ver,
                    "source": f"{distractor['document']}@{dist_ver}",
                },
            }
        )
    gold_yes = all(present(cond["text"], bodies[document][query_version]) for cond in triple)
    gold = "yes" if gold_yes else "no"
    if side == "yes":
        assert gold == "yes"
    else:
        assert gold == "no"
    return {
        "source": "versionqa",
        "pair_id": pair_id,
        "item_id": f"{pair_id}-{side}",
        "gold": gold,
        "question": question,
        "query": {"document": document, "version": query_version},
        "conditions": [cond["text"] for cond in triple],
        "mixed_versions": mixed_versions,
        "edges": edges,
        "evidence": {
            "version_files": {
                version: part["versions"][version]["path"] for version in mixed_versions
            },
            "condition_versions": {
                cond["text"]: cond["versions"] for cond in triple
            },
        },
    }


def verify_item(item, bodies) -> None:
    query = item["query"]
    body = bodies[query["document"]][query["version"]]
    holds = [present(cond, body) for cond in item["conditions"]]
    gold = "yes" if all(holds) else "no"
    assert gold == item["gold"], (item["item_id"], holds, item["gold"])
    mixed_text = " ".join(
        bodies[edge["meta"]["document"]][edge["meta"]["version"]] for edge in item["edges"]
    )
    for cond in item["conditions"]:
        assert present(cond, mixed_text), (item["item_id"], cond[:80])
    if item["gold"] == "no":
        # At least one condition is absent from the queried version, but present elsewhere.
        assert not all(holds)
        missing = [cond for cond, ok in zip(item["conditions"], holds) if not ok]
        for cond in missing:
            assert any(
                present(cond, bodies[edge["meta"]["document"]][edge["meta"]["version"]])
                for edge in item["edges"]
                if not (
                    edge["meta"]["document"] == query["document"]
                    and edge["meta"]["version"] == query["version"]
                )
            )


def leakage(item, views) -> dict:
    query = item["query"]
    project = views["project"]["edges"]
    missing_on_project = [
        cond
        for cond in item["conditions"]
        if not any(present(cond, edge["description"]) for edge in project)
    ]
    present_in_query = [
        cond
        for cond in item["conditions"]
        if any(
            edge["meta"]["document"] == query["document"]
            and edge["meta"]["version"] == query["version"]
            and present(cond, edge["description"])
            for edge in item["edges"]
        )
    ]
    dropped_present = [cond for cond in present_in_query if cond in missing_on_project]
    return {
        "item_id": item["item_id"],
        "gold": item["gold"],
        "project_keeps_query_version_only": all(
            edge["meta"]["document"] == query["document"]
            and edge["meta"]["version"] == query["version"]
            for edge in project
        ),
        "dropped_conditions_that_were_in_query_version": dropped_present,
        "conditions_absent_from_project": missing_on_project,
    }


def main() -> None:
    parts = load_corpus()
    bodies = {
        part["document"]: {ver: payload["clean"] for ver, payload in part["versions"].items()}
        for part in parts
    }
    r = rng("versionqa-mine")
    order = parts[:]
    r.shuffle(order)
    pairs = []
    used_docs = set()
    for part in order:
        if len(pairs) >= N_PAIRS:
            break
        cands = candidate_snippets(part)
        if len(cands) < 6:
            continue
        versions = sorted(part["versions"])
        built = None
        for _ in range(40):
            yes_v, no_v = r.sample(versions, 2)
            mixed = sorted(set(r.sample(versions, min(3, len(versions)))) | {yes_v, no_v})
            triple = pick_triple(cands, yes_v, no_v, mixed, r)
            if not triple:
                continue
            if not all(present(cond["text"], part["versions"][yes_v]["clean"]) for cond in triple):
                continue
            no_hits = [
                present(cond["text"], part["versions"][no_v]["clean"]) for cond in triple
            ]
            if all(no_hits) or sum(no_hits) < 2:
                continue
            built = (yes_v, no_v, mixed, triple)
            break
        if not built:
            continue
        yes_v, no_v, mixed, triple = built
        distractor = neighbor_part(parts, part, r)
        pair_id = f"v{len(pairs):02d}"
        yes_item = build_item(pair_id, "yes", part, yes_v, triple, mixed, distractor, bodies)
        no_item = build_item(pair_id, "no", part, no_v, triple, mixed, distractor, bodies)
        verify_item(yes_item, bodies)
        verify_item(no_item, bodies)
        pairs.append(
            {
                "pair_id": pair_id,
                "document": part["document"],
                "act": part["act"],
                "part": part["part"],
                "conditions": [cond["text"] for cond in triple],
                "yes": yes_item,
                "no": no_item,
            }
        )
        used_docs.add(part["document"])

    if len(pairs) < 8:
        raise SystemExit(f"too few VersionQA pairs: {len(pairs)}")

    items = []
    tasks = []
    leaks = []
    review = ["# VersionQA-Legal: пары для ручной сверки", ""]
    for pair in pairs:
        review.append(f"## {pair['pair_id']} · {pair['document']}")
        review.append("")
        for side in ("no", "yes"):
            item = pair[side]
            items.append(item)
            views = {}
            for mode in MODES:
                shown, grouped = apply_mode(item["edges"], item["query"], mode)
                prompt = render_prompt(item["question"], shown, grouped)
                views[mode] = {"edges": shown, "prompt": prompt}
                tasks.append(
                    {
                        "source": "versionqa",
                        "pair_id": item["pair_id"],
                        "item_id": item["item_id"],
                        "gold": item["gold"],
                        "mode": mode,
                        "prompt": prompt,
                        "prompt_hash": digest(prompt),
                        "n_edges": len(shown),
                        "n_chars": len(prompt),
                        "edge_ids": [edge["edge_id"] for edge in shown],
                    }
                )
            leak = leakage(item, views)
            assert leak["project_keeps_query_version_only"]
            assert leak["dropped_conditions_that_were_in_query_version"] == []
            leaks.append(leak)
            review.append(f"### {item['item_id']} · gold={item['gold']} · version={item['query']['version']}")
            review.append("")
            review.append(item["question"])
            review.append("")
            review.append("Файлы версий:")
            for ver, path in item["evidence"]["version_files"].items():
                review.append(f"- {ver}: `{path}`")
            review.append("")
        review.append("")

    write_json(OUT / "pairs.json", {"n_pairs": len(pairs), "seed": SEED, "pairs": pairs})
    write_json(OUT / "items.json", items)
    write_jsonl(OUT / "tasks.jsonl", tasks)
    write_json(OUT / "leakage.json", leaks)
    (OUT / "review.md").write_text("\n".join(review) + "\n", encoding="utf-8")
    write_json(
        OUT / "manifest.json",
        {
            "source": "VersionQA-Legal",
            "n_pairs": len(pairs),
            "n_questions": len(items),
            "n_tasks": len(tasks),
            "documents": sorted(used_docs),
            "modes": list(MODES),
            "note": (
                "Это свои пары по текстам закона, не исходные 547 вопросов. "
                "Эталон: все три положения есть в тексте запрошенной версии. "
                "На отрицательном примере отсутствующее в запрошенной версии положение "
                "может пропасть после проекции: это фильтр версии, не утечка совместного пересечения. "
                "Утечкой считается только пропажа положения, которое было в запрошенной версии."
            ),
        },
    )
    print(f"versionqa pairs={len(pairs)} questions={len(items)} tasks={len(tasks)}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

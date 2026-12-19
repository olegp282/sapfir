#!/usr/bin/env python3
"""Download VersionQA-Legal and ConditionalQA into source/."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source"
HF_DATASET = "VersionRAG/VersionQA-Legal"
HF_REVISION = "6490cd770a69ddb451fed57a7cddf8ada9824f16"
CQA_REPO = "https://github.com/haitian-sun/ConditionalQA.git"


def download(url: str, dest: Path, expected: int | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected is not None and dest.stat().st_size == expected:
        return
    last = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Astar-training-dataset-fetch"}
            )
            with urllib.request.urlopen(req, timeout=60) as response:
                data = response.read()
            if expected is not None and len(data) != expected:
                raise RuntimeError(f"{url}: size {len(data)} != {expected}")
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"failed to download {url}: {last}")


def fetch_versionqa() -> None:
    dest = SOURCE / "VersionQA-Legal"
    dest.mkdir(parents=True, exist_ok=True)
    tree_url = (
        f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/"
        f"{HF_REVISION}?recursive=true"
    )
    req = urllib.request.Request(
        tree_url, headers={"User-Agent": "Astar-training-dataset-fetch"}
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        tree = json.loads(response.read().decode())
    files = [item for item in tree if item.get("type") == "file"]
    base = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/{HF_REVISION}/"

    def one(item):
        rel = item["path"]
        download(base + rel, dest / rel, item.get("size"))
        return rel

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(one, item) for item in files]
        for fut in as_completed(futures):
            fut.result()
    missing = [item["path"] for item in files if not (dest / item["path"]).exists()]
    if missing:
        raise RuntimeError(f"VersionQA-Legal incomplete: {missing[:5]}")
    (dest / "SNAPSHOT.txt").write_text(
        f"dataset: {HF_DATASET}\nrevision: {HF_REVISION}\nfiles: {len(files)}\n"
    )
    print(f"VersionQA-Legal files: {len(files)}")


def fetch_conditionalqa() -> None:
    dest = SOURCE / "ConditionalQA"
    with tempfile.TemporaryDirectory() as tmp:
        clone = Path(tmp) / "ConditionalQA"
        subprocess.run(
            ["git", "clone", "--depth", "1", CQA_REPO, str(clone)],
            check=True,
        )
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(
            clone,
            dest,
            ignore=shutil.ignore_patterns(".git", ".DS_Store"),
        )
    needed = [
        dest / "README.md",
        dest / "v1_0" / "documents.json",
        dest / "v1_0" / "train.json",
        dest / "v1_0" / "dev.json",
        dest / "v1_0" / "test_no_answer.json",
    ]
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        raise RuntimeError(f"ConditionalQA incomplete: {missing}")
    print("ConditionalQA copied")


def main() -> None:
    SOURCE.mkdir(parents=True, exist_ok=True)
    fetch_versionqa()
    fetch_conditionalqa()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the Day-2 stand on a local instruct model, or dry-run prompts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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


def capability_ok(rows: list[dict]) -> tuple[bool, str]:
    if len(rows) < 4:
        return False, "capability set is smaller than 4"
    yes = [r for r in rows if r["gold"] == "yes"]
    no = [r for r in rows if r["gold"] == "no"]
    tpr = sum(r["pred"] == "yes" for r in yes) / len(yes)
    tnr = sum(r["pred"] == "no" for r in no) / len(no)
    if tpr == 0 or tnr == 0:
        return False, f"model collapsed: TPR={tpr:.2f} TNR={tnr:.2f}"
    return True, f"capability ok: TPR={tpr:.2f} TNR={tnr:.2f}"


def generate_hf(model_id: str, prompts: list[str], max_new: int) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()
    answers = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        rendered = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tok(rendered, return_tensors="pt").to(device)
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
        text = tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        answers.append(text.strip())
    return answers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default=str(ROOT / "stand" / "synthetic" / "tasks.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "stand" / "runs" / "synthetic.jsonl"))
    parser.add_argument("--model", default="")
    parser.add_argument("--modes", default="full,project")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--capability", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-new", type=int, default=64)
    args = parser.parse_args()

    tasks = load_jsonl(Path(args.tasks))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    tasks = [t for t in tasks if t["mode"] in modes]
    if args.capability:
        man_path = Path(args.tasks).parent / "manifest.json"
        man = json.loads(man_path.read_text())
        ids = set(man["capability_item_ids"])
        mode = man.get("capability_mode", "group")
        tasks = [t for t in load_jsonl(Path(args.tasks)) if t["item_id"] in ids and t["mode"] == mode]
    if args.limit:
        tasks = tasks[: args.limit]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.dry_run or not args.model:
        with out.open("w", encoding="utf-8") as fh:
            for task in tasks:
                fh.write(
                    json.dumps(
                        {
                            **{k: task[k] for k in ("source", "pair_id", "item_id", "gold", "mode", "n_chars")},
                            "raw_answer": "",
                            "pred": "error",
                            "dry_run": True,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(f"dry-run wrote {len(tasks)} rows to {out}")
        return

    t0 = time.time()
    answers = generate_hf(args.model, [t["prompt"] for t in tasks], args.max_new)
    elapsed = time.time() - t0
    rows = []
    with out.open("w", encoding="utf-8") as fh:
        for task, answer in zip(tasks, answers):
            pred = parse_label(answer)
            row = {
                "source": task["source"],
                "pair_id": task["pair_id"],
                "item_id": task["item_id"],
                "gold": task["gold"],
                "mode": task["mode"],
                "n_chars": task["n_chars"],
                "raw_answer": answer,
                "pred": pred,
                "model": args.model,
            }
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} answers in {elapsed:.1f}s, {elapsed / max(len(rows),1):.2f}s/item")
    if args.capability:
        ok, msg = capability_ok(rows)
        print(msg)
        if not ok:
            raise SystemExit(2)


if __name__ == "__main__":
    main()

"""Reconstruct the historical batches, optionally run on a local CUDA device."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return [json.loads(line) for line in path.read_text("utf-8-sig").splitlines()]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("series", choices=["v4-4B", "icews-4B"])
    cli.add_argument("engine", choices=["generate", "chunk512"])
    cli.add_argument("--inputs", type=Path)
    cli.add_argument("--execute-gpu", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    src = "next_synthetic" if args.series == "v4-4B" else "next_real"
    jobs = read(args.inputs or HERE.parent/src/"inputs.jsonl")
    plan = [r for r in read(HERE.parents[1]/"responses.jsonl") if r["series"] == args.series]
    if [x["request_id"] for x in jobs] != [r["request_id"] for r in plan]:
        raise ValueError("Request IDs or order differ from recorded inputs")
    if any(set(x) != {"request_id", "prompt"} or
           hashlib.sha256(x["prompt"].encode()).hexdigest()[:len(x["request_id"])] != x["request_id"]
           for x in jobs):
        raise ValueError("Prompt integrity check failed")
    jobs = [j for j, r in zip(jobs, plan) if r["engine"] == args.engine]
    env = json.loads((HERE/"environment.json").read_bytes())
    cfg = dict(name=args.series, model=env["model"], revision=env["revision"], seed=29122026,
               limit=192, batch=2 if args.engine == "generate" else 1, do_sample=False, n=len(jobs))
    if args.engine == "chunk512":
        cfg["prefill_chunk_size"] = 512
    print(cfg)
    if not args.execute_gpu:
        return
    if not args.out:
        cli.error("--execute-gpu requires a fresh --out directory")
    if args.engine == "chunk512":
        from chunk512 import prepare_gpu
    else:
        from generate import prepare_gpu
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"config.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    infer = prepare_gpu(cfg, args.out)
    with (args.out/"raw.jsonl").open("x", encoding="utf8") as stream:
        for start in range(0, len(jobs), cfg["batch"]):
            batch = jobs[start:start+cfg["batch"]]
            records = infer(batch)
            if [r["request_id"] for r in records] != [j["request_id"] for j in batch]:
                raise ValueError("Batch output mismatch")
            for r in records:
                print(json.dumps(r, ensure_ascii=False), file=stream, flush=True)


if __name__ == "__main__":
    main()

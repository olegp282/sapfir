"""Greedy, label-blind Kaggle GPU inference for the original SAPFIR prompts."""

import gc
import json
import os
import time
from pathlib import Path


def run_stand(jobs, out_dir):
    """Run jobs in the supplied order and return the raw response JSONL path."""
    if not jobs or any(set(j) != {"request_id", "prompt"} for j in jobs):
        raise ValueError("Supply only request_id and prompt for every job.")
    if len({j["request_id"] for j in jobs}) != len(jobs):
        raise ValueError("Duplicate request_id")
    if not all(isinstance(j["prompt"], str) and j["prompt"].strip() for j in jobs):
        raise ValueError("Each prompt must be nonempty.")

    # Use plain Hub HTTPS from the outset, including in an existing notebook kernel.
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import huggingface_hub
    from huggingface_hub import constants as hub_constants
    hub_constants.HF_HUB_DISABLE_XET = True
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU accelerator before running.")
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    batch_size, limit = 16, 96
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    output = root / "stand-0.5B.jsonl"
    start = time.perf_counter()

    def write(f, row):
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (root / "stand-order.jsonl").open("w", encoding="utf-8") as f:
        for i, j in enumerate(jobs):
            write(f, {"index": i, **j})

    with (root / "stand-log.jsonl").open("w", encoding="utf-8") as log:
        def event(name, **fields):
            row = dict(event=name, elapsed_s=round(time.perf_counter() - start, 3), **fields)
            write(log, row)
            log.flush()
            print(json.dumps(row, ensure_ascii=False), flush=True)

        event("start", model_id=model_id, jobs=len(jobs), batch_size=batch_size,
              max_new_tokens=limit, do_sample=False, num_beams=1, dtype="float16",
              padding_side="left", torch=torch.__version__, transformers=transformers.__version__,
              huggingface_hub=huggingface_hub.__version__, gpu=torch.cuda.get_device_name(0))

        def load_checkpoint(src):
            tokenizer = AutoTokenizer.from_pretrained(src, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(
                src, torch_dtype=torch.float16, trust_remote_code=False, use_safetensors=True
            )
            return tokenizer, model

        try:
            tokenizer, model = load_checkpoint(model_id)
        except (OSError, ConnectionError, TimeoutError) as exc:
            event("download_retry", error_type=type(exc).__name__)
            local = huggingface_hub.snapshot_download(
                repo_id=model_id, max_workers=1,
                allow_patterns=["*.json", "*.txt", "*.safetensors", "*.jinja"],
            )
            tokenizer, model = load_checkpoint(local)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = model.to("cuda").eval()
        eos = model.generation_config.eos_token_id
        if eos is None:
            eos = tokenizer.eos_token_id
        stops = set(eos if isinstance(eos, (tuple, list)) else [eos])
        event("loaded", revision=getattr(model.config, "_commit_hash", None),
              eos_token_id=eos, pad_token_id=tokenizer.pad_token_id)

        def infer(batch):
            messages = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": job["prompt"]}],
                    tokenize=False, add_generation_prompt=True,
                ) for job in batch
            ]
            inputs = tokenizer(
                messages, return_tensors="pt", padding=True, truncation=False,
                add_special_tokens=False, return_attention_mask=True,
            )
            lengths = inputs["attention_mask"].sum(dim=1).tolist()
            width = inputs["input_ids"].shape[1]
            inputs = inputs.to("cuda")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            result = model.generate(
                **inputs, do_sample=False, num_beams=1, max_new_tokens=limit,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=eos,
                use_cache=True, return_dict_in_generate=False,
            )
            torch.cuda.synchronize()
            seconds = time.perf_counter() - t0
            # Every output starts at the padded width, not its own prompt length.
            generated = result[:, width:].tolist()
            if len(generated) != len(batch):
                raise RuntimeError("Unexpected number of model outputs")
            return lengths, generated, seconds

        cursor = batch_index = 0
        try:
            with output.open("w", encoding="utf-8") as stream, torch.inference_mode():
                while cursor < len(jobs):
                    batch = jobs[cursor:cursor + batch_size]
                    retry = False
                    try:
                        lengths, generated, duration = infer(batch)
                    except RuntimeError as exc:
                        is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
                        if not is_oom or len(batch) == 1:
                            raise
                        retry = True
                    if retry:
                        # The exception and its traceback must be gone before GC.
                        batch_size = max(1, len(batch) // 2)
                        gc.collect()
                        torch.cuda.empty_cache()
                        event("oom_retry", index=cursor, new_batch_size=batch_size)
                        continue
                    for k, (job, n_prompt, ids) in enumerate(zip(batch, lengths, generated)):
                        end = next((p for p, token in enumerate(ids) if token in stops), None)
                        if end is not None:
                            ids = ids[:end + 1]
                        raw = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                        write(stream, dict(
                            index=cursor + k, batch_index=batch_index, batch_size=len(batch),
                            request_id=job["request_id"], model_id=model_id,
                            content=raw, response=raw, prompt_tokens=n_prompt, completion_tokens=len(ids),
                            finish_reason="length" if end is None and len(ids) >= limit else "stop",
                            seconds=round(duration / len(batch), 6), batch_seconds=round(duration, 6),
                        ))
                    stream.flush()
                    cursor += len(batch)
                    event("batch", batch_index=batch_index, completed=cursor, total=len(jobs),
                          size=len(batch), seconds=round(duration, 3))
                    batch_index += 1
        except Exception as exc:
            event("failure", first_unfinished_batch=cursor, error_type=type(exc).__name__)
            raise
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
        event("complete", records=cursor, batches=batch_index)
    return output

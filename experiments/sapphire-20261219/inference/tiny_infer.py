"""Small Qwen2.5 Instruct baselines. No labels or experiment metadata required."""

import json
import re
import time
from pathlib import Path


_SIZES = {
    "Qwen/Qwen2.5-0.5B-Instruct": "0.5B",
    "Qwen/Qwen2.5-1.5B-Instruct": "1.5B",
}


def _parse_content(content):
    """Accept a single bare or fenced JSON object, without repairing the output."""
    text = content.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.I | re.S)
    if fence:
        text = fence.group(1)
    try:
        result = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return result if isinstance(result, dict) else None


def run_model(model_id, jobs, out_dir):
    """Run one greedy CUDA generation per job. Return the path of the JSONL file."""
    if model_id not in _SIZES:
        raise ValueError(f"Unsupported model: {model_id}")
    if len({j["request_id"] for j in jobs}) != len(jobs):
        raise ValueError("Duplicate request_id in jobs")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Enable GPU acceleration in the Kaggle notebook settings.")
    output = Path(out_dir) / f"tiny-{_SIZES[model_id]}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, trust_remote_code=False
    ).to("cuda").eval()
    limit = 192
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    try:
        with output.open("w", encoding="utf-8") as stream, torch.inference_mode():
            for job in jobs:
                # Both checkpoints are standard non-thinking Instruct models.
                text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": job["prompt"]}],
                    tokenize=False, add_generation_prompt=True,
                )
                tokens = tokenizer(
                    text, add_special_tokens=False, truncation=False, return_tensors="pt"
                ).to("cuda")
                n_prompt = tokens["input_ids"].shape[-1]
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = model.generate(
                    **tokens, do_sample=False, num_beams=1, max_new_tokens=limit,
                    pad_token_id=pad, return_dict_in_generate=False,
                )
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                generated = result[0, n_prompt:].tolist()
                content = tokenizer.decode(generated, skip_special_tokens=True)
                stopped = bool(generated and generated[-1] in stop_ids)
                row = {
                    "request_id": job["request_id"],
                    "model_id": model_id,
                    "response": _parse_content(content),
                    "content": content,
                    "seconds": round(seconds, 6),
                    "prompt_tokens": n_prompt,
                    "completion_tokens": len(generated),
                    "finish_reason": "length" if len(generated) >= limit and not stopped else "stop",
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                del result, tokens
    finally:
        del model
        torch.cuda.empty_cache()
    return output

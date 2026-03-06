#!/usr/bin/env python3
"""Generate raw, uncompressed KV cache chunks in KV_2LTD format.

This script:
- Reads jsonl (id, text)
- Runs Qwen3-8B (or specified model) with use_cache=True
- Saves KV cache per 256-token chunk in KV_2LTD layout: [2, L, T, H*D]

Example:
  python generate_raw_kvcache.py \
    --input-jsonl data/wikitext_train.jsonl \
    --out-dir raw_kvcache/wikitext \
    --model Qwen/Qwen3-8B \
    --chunk-size 256 \
    --max-samples 10 \
    --max-tokens 4096
"""

import argparse
import json
import math
import os
import statistics
from typing import Dict, List, Tuple

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
    "fp8_e4m3fn": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
}


def _get_model_dtype(target_dtype: torch.dtype, model_dtype: str) -> torch.dtype:
    """Get the dtype to load the model with.

    By default we keep bf16 for performance, but you can request true fp16.
    """
    if model_dtype == "fp16":
        return torch.float16
    if model_dtype == "bf16":
        return torch.bfloat16
    if model_dtype == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported model dtype: {model_dtype}")


_TOKENIZER = None
_MAX_TOKENS = 0


def _record_to_text(record: Dict[str, str]) -> str:
    if not record:
        return ""
    text = record.get("text")
    if text:
        return text
    input_text = record.get("input") or record.get("question") or record.get("prompt")
    context_text = record.get("context") or record.get("passage") or record.get("document")
    if input_text and context_text:
        return f"{input_text}\n\n{context_text}"
    if input_text:
        return input_text
    if context_text:
        return context_text
    return ""


def _init_worker(model_name: str, max_tokens: int) -> None:
    global _TOKENIZER, _MAX_TOKENS
    _TOKENIZER = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    _MAX_TOKENS = max_tokens


def _token_length(record: Dict[str, str]) -> int:
    text = _record_to_text(record)
    if not text:
        return 0
    if _MAX_TOKENS and _MAX_TOKENS > 0:
        inputs = _TOKENIZER(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=_MAX_TOKENS,
        )
    else:
        inputs = _TOKENIZER(text, return_tensors="pt")
    return int(inputs["input_ids"].shape[1])


def _load_jsonl(path: str) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _kv_chunk_to_2ltd(
    past_key_values: Tuple[Tuple[torch.Tensor, torch.Tensor], ...],
    token_start: int,
    token_end: int,
) -> torch.Tensor:
    layer_chunks: List[torch.Tensor] = []
    
    # Process layer by layer and move to CPU to save GPU memory
    for layer in past_key_values:
        key = layer[0].squeeze(0)  # [H, T, D]
        value = layer[1].squeeze(0) # [H, T, D]

        # Extract chunk
        # Assuming shape [Heads, Tokens, HeadDim] which is typical for Llama/Qwen output
        # We need [Tokens, Heads, HeadDim] -> [Tokens, Heads*HeadDim]
        
        # Check if shape is [B, H, T, D] or [H, T, D]. We squeezed B=0.
        # If Key is [Heads, T, D], split is on dim 1.
        
        key_chunk = key[:, token_start:token_end, :].permute(1, 0, 2) # [T_chunk, H, D]
        value_chunk = value[:, token_start:token_end, :].permute(1, 0, 2) # [T_chunk, H, D]

        # Flatten Heads*HeadDim
        key_chunk = key_chunk.contiguous().view(key_chunk.shape[0], -1)
        value_chunk = value_chunk.contiguous().view(value_chunk.shape[0], -1)

        # Stack K, V -> [2, T_chunk, Hidden]
        # Move to CPU immediately to avoid OOM
        layer_kv = torch.stack([key_chunk, value_chunk], dim=0).cpu()
        layer_chunks.append(layer_kv)

    # Stack layers on CPU -> [L, 2, T, Hidden]
    # Permute to [2, L, T, Hidden] (KV_2LTD)
    kv = torch.stack(layer_chunks, dim=0).permute(1, 0, 2, 3).contiguous()
    return kv


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate raw KV cache chunks")
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--dtype", choices=DTYPE_MAP.keys(), default="bf16")
    parser.add_argument(
        "--model-dtype",
        choices=["bf16", "fp16", "fp32"],
        default="bf16",
        help="Model compute dtype. Use fp16 for true fp16 KV caches.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=0, help="Max number of chunks to generate")
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help=(
            "Workers for stats-only tokenization (max-new-tokens=0 only). "
            "0 means auto (use CPU count)."
        ),
    )
    parser.add_argument(
        "--drop-last-chunk",
        action="store_true",
        help="Drop the last partial chunk if it is smaller than chunk_size",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Only compute length stats; do not save KV cache",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=0,
        help="If >0, generate output tokens and include them in length stats",
    )
    parser.add_argument(
        "--stats-out",
        default=None,
        help="Optional path to write length stats JSON",
    )
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    records = _load_jsonl(args.input_jsonl)
    if not records:
        raise SystemExit("No records found in input jsonl")

    target_dtype = DTYPE_MAP[args.dtype]
    model_dtype = _get_model_dtype(target_dtype, args.model_dtype)
    model = None
    tokenizer = None
    need_model = not args.stats_only or (args.max_new_tokens and args.max_new_tokens > 0)
    if need_model:
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=model_dtype,
            device_map=args.device_map,
            trust_remote_code=True,
        )
        if args.device_map is None:
            if args.device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = args.device
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA requested but not available. "
                    "Check CUDA driver or run with --device cpu."
                )
            model = model.to(device)
        model.eval()

    if not args.stats_only:
        os.makedirs(args.out_dir, exist_ok=True)
        meta = {
            "model": args.model,
            "dtype": args.dtype,
            "chunk_size": args.chunk_size,
            "format": "KV_2LTD",
        }
        with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    length_stats: List[int] = []
    empty_text_count = 0
    empty_kv_count = 0
    saved_samples = 0
    generated_count = 0
    total_chunks = 0
    total_saved_bytes = 0

    workers = args.num_workers if args.num_workers and args.num_workers > 0 else os.cpu_count() or 1

    if args.stats_only and args.max_new_tokens == 0 and workers > 1:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(args.model, args.max_tokens),
        ) as pool:
            for length in tqdm(
                pool.imap(_token_length, records, chunksize=16),
                total=len(records),
                desc="samples",
            ):
                if length == 0:
                    empty_text_count += 1
                    continue
                length_stats.append(length)
                total_chunks += length // args.chunk_size
        if args.stats_only:
            records = []

    kept_samples = 0

    for record in tqdm(records, desc="samples"):
        sample_id = str(
            record.get("id")
            or record.get("_id")
            or record.get("qid")
            or "unknown"
        )
        text = _record_to_text(record)
        if not text:
            empty_text_count += 1
            continue

        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

        if (not args.stats_only) or (args.max_new_tokens and args.max_new_tokens > 0):
            if model is None:
                model = AutoModelForCausalLM.from_pretrained(
                    args.model,
                    torch_dtype=model_dtype,
                    device_map=args.device_map,
                    trust_remote_code=True,
                )
                if args.device_map is None:
                    if args.device == "auto":
                        device = "cuda" if torch.cuda.is_available() else "cpu"
                    else:
                        device = args.device
                    if device == "cuda" and not torch.cuda.is_available():
                        raise RuntimeError(
                            "CUDA requested but not available. "
                            "Check CUDA driver or run with --device cpu."
                        )
                    model = model.to(device)
                model.eval()

        if args.max_tokens and args.max_tokens > 0:
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_tokens,
            )
        else:
            inputs = tokenizer(text, return_tensors="pt")
        input_ids = inputs["input_ids"]
        if model is not None:
            input_ids = input_ids.to(model.device)

        if args.max_new_tokens and args.max_new_tokens > 0:
            with torch.no_grad():
                generated = model.generate(
                    input_ids=input_ids,
                    max_new_tokens=args.max_new_tokens,
                )
            total_len = int(generated.shape[1])
            generated_count += 1
        else:
            total_len = int(input_ids.shape[1])

        chunk_count = total_len // args.chunk_size
        if chunk_count == 0:
            empty_kv_count += 1
            continue

        length_stats.append(total_len)
        if args.stats_only:
            total_chunks += chunk_count
        kept_samples += 1

        if args.stats_only:
            if args.max_samples > 0 and total_chunks >= args.max_samples:
                break
            continue

        try:
            with torch.no_grad():
                outputs = model(input_ids=input_ids, use_cache=True)
        except torch.cuda.OutOfMemoryError:
            print(f"Skipping sample {sample_id} due to OOM")
            torch.cuda.empty_cache()
            continue

        past_key_values = outputs.past_key_values
        if past_key_values is None:
            raise RuntimeError("Model did not return past_key_values; enable use_cache")

        seq_len = input_ids.shape[1]
        sample_dir = os.path.join(args.out_dir, sample_id)
        wrote_any = False

        for start in range(0, seq_len, args.chunk_size):
            if args.max_samples > 0 and total_chunks >= args.max_samples:
                break
            end = min(start + args.chunk_size, seq_len)
            if (end - start) < args.chunk_size:
                break
            if not wrote_any:
                os.makedirs(sample_dir, exist_ok=True)
                wrote_any = True
            kv_chunk = _kv_chunk_to_2ltd(past_key_values, start, end)
            # Convert to target dtype if needed (e.g., fp8)
            if kv_chunk.dtype != target_dtype:
                kv_chunk = kv_chunk.to(target_dtype)
            chunk_path = os.path.join(sample_dir, f"chunk_{start:06d}_{end:06d}.pt")
            torch.save(
                {
                    "kv_2ltd": kv_chunk.cpu(),
                    "token_start": start,
                    "token_end": end,
                },
                chunk_path,
            )
            total_chunks += 1
            total_saved_bytes += kv_chunk.numel() * kv_chunk.element_size()
        if wrote_any:
            saved_samples += 1
        else:
            empty_kv_count += 1
            if os.path.isdir(sample_dir) and not os.listdir(sample_dir):
                os.rmdir(sample_dir)

        del past_key_values, outputs
        torch.cuda.empty_cache()

        if args.max_samples > 0 and total_chunks >= args.max_samples:
            break

    if not args.stats_only:
        print(f"Saved KV cache chunks to {args.out_dir}")
        print(
            "KV size: total_chunks={} total_bytes={} ({:.2f} GB)".format(
                total_chunks,
                total_saved_bytes,
                total_saved_bytes / 1024 ** 3,
            )
        )
    total_records = len(records)
    mean_chunks = (
        total_chunks / max(len(length_stats), 1) if length_stats else 0.0
    )
    print(
        "Stats: total_records={} saved_samples={} empty_text={} empty_kv={} total_chunks={} mean_chunks={:.2f}".format(
            total_records,
            saved_samples,
            empty_text_count,
            empty_kv_count,
            total_chunks,
            mean_chunks,
        )
    )
    if args.max_new_tokens and args.max_new_tokens > 0:
        print(f"Stats: generated_samples={generated_count}")
    if length_stats:
        length_stats_sorted = sorted(length_stats)
        mean_len = statistics.fmean(length_stats_sorted)
        min_len = length_stats_sorted[0]
        max_len = length_stats_sorted[-1]
        p50 = length_stats_sorted[int(0.50 * (len(length_stats_sorted) - 1))]
        p90 = length_stats_sorted[int(0.90 * (len(length_stats_sorted) - 1))]
        p99 = length_stats_sorted[int(0.99 * (len(length_stats_sorted) - 1))]
        print(
            "Token length: mean {:.2f} min {} p50 {} p90 {} p99 {} max {}".format(
                mean_len, min_len, p50, p90, p99, max_len
            )
        )
        if args.stats_out:
            stats_payload = {
                "total_records": total_records,
                "saved_samples": saved_samples,
                "empty_text": empty_text_count,
                "empty_kv": empty_kv_count,
                "total_chunks": total_chunks,
                "mean_chunks": mean_chunks,
                "length": {
                    "count": len(length_stats_sorted),
                    "mean": mean_len,
                    "min": min_len,
                    "p50": p50,
                    "p90": p90,
                    "p99": p99,
                    "max": max_len,
                },
            }
            os.makedirs(os.path.dirname(os.path.abspath(args.stats_out)), exist_ok=True)
            with open(args.stats_out, "w", encoding="utf-8") as stats_f:
                json.dump(stats_payload, stats_f, indent=2)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Prepare datasets (local or HuggingFace) and generate KV cache chunks.

Examples:
  # Local jsonl (already has text field)
  python SimBench/generate_kvcache_datasets.py \
    --local SimBench/data/narrativeqa_all.jsonl \
    --out-dir SimBench/raw_kvcache/narrativeqa \
    --model Qwen/Qwen3-8B \
    --dtype bf16

  # Local ShareGPT json
  python SimBench/generate_kvcache_datasets.py \
    --local SimBench/data/ShareGPT_V3_unfiltered_cleaned_split.json \
    --out-dir SimBench/raw_kvcache/sharegpt \
    --model Qwen/Qwen3-8B \
    --dtype bf16

  # HuggingFace dataset
  python SimBench/generate_kvcache_datasets.py \
    --hf-dataset hotpotqa/hotpot_qa \
    --hf-split train \
    --out-dir SimBench/raw_kvcache/hotpotqa \
    --model Qwen/Qwen3-8B \
    --dtype bf16
"""

import argparse
import json
import os
import re
import subprocess
import sys
from typing import Any, Dict, Iterable, List, Optional

from datasets import load_dataset
from tqdm import tqdm


HF_PRESETS = {
    "hotpotqa/hotpot_qa": {"default_split": "train", "default_config": "distractor"},
    "ccdv/arxiv-summarization": {"default_split": "train"},
    "mandarjoshi/trivia_qa": {"default_split": "train", "default_config": "rc"},
}


def _safe_text(text: Any) -> str:
    if text is None:
        return ""
    if isinstance(text, str):
        return text
    return str(text)


def _join_parts(parts: List[str]) -> str:
    parts = [p.strip() for p in parts if p and p.strip()]
    return "\n\n".join(parts)


def _extract_conversation(record: Dict[str, Any]) -> str:
    convs = record.get("conversations") or record.get("messages") or record.get("dialog")
    if not isinstance(convs, list):
        return ""
    lines: List[str] = []
    for item in convs:
        if not isinstance(item, dict):
            continue
        role = item.get("from") or item.get("role") or "speaker"
        content = item.get("value") or item.get("content") or ""
        content = _safe_text(content)
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _record_to_text_generic(record: Dict[str, Any]) -> str:
    if not record:
        return ""
    if "text" in record:
        return _safe_text(record.get("text"))

    conv = _extract_conversation(record)
    if conv:
        return conv

    instruction = record.get("instruction") or record.get("prompt")
    input_text = record.get("input") or record.get("context")
    output_text = record.get("output") or record.get("response") or record.get("answer")
    if instruction or input_text or output_text:
        return _join_parts([
            f"Instruction: {_safe_text(instruction)}" if instruction else "",
            f"Input: {_safe_text(input_text)}" if input_text else "",
            f"Output: {_safe_text(output_text)}" if output_text else "",
        ])

    question = record.get("question")
    passage = record.get("passage") or record.get("document")
    answer = record.get("answer")
    if question or passage or answer:
        return _join_parts([
            f"Question: {_safe_text(question)}" if question else "",
            _safe_text(passage),
            f"Answer: {_safe_text(answer)}" if answer else "",
        ])

    return ""


def _extract_trivia_context(row: Dict[str, Any], max_items: int, max_chars: int) -> str:
    contexts: List[str] = []
    search_results = row.get("search_results")
    if isinstance(search_results, dict):
        search_results = search_results.get("results") or search_results.get("search_results")
    if isinstance(search_results, list):
        for item in search_results:
            if not isinstance(item, dict):
                continue
            snippet = item.get("search_context") or item.get("snippet") or item.get("wiki_context")
            if snippet:
                contexts.append(_safe_text(snippet))
                if 0 < max_items <= len(contexts):
                    break
    entity_pages = row.get("entity_pages")
    if isinstance(entity_pages, dict):
        pages = entity_pages.get("wiki_context") or entity_pages.get("wiki_contexts")
        if isinstance(pages, list):
            for page in pages:
                if not page:
                    continue
                contexts.append(_safe_text(page))
                if 0 < max_items <= len(contexts):
                    break
    if max_chars > 0:
        truncated: List[str] = []
        total = 0
        for text in contexts:
            remain = max_chars - total
            if remain <= 0:
                break
            truncated.append(text[:remain])
            total += len(truncated[-1])
        contexts = truncated
    return "\n\n".join(contexts)


def _format_hotpot(row: Dict[str, Any], max_chars: int) -> str:
    question = _safe_text(row.get("question"))
    answer = _safe_text(row.get("answer"))
    context = row.get("context") or []
    context_parts: List[str] = []
    if isinstance(context, list):
        for item in context:
            if not isinstance(item, (list, tuple)) and isinstance(item, dict):
                title = _safe_text(item.get("title"))
                sentences = item.get("sentences") or []
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                title = _safe_text(item[0])
                sentences = item[1]
            else:
                continue
            sent_text = " ".join(_safe_text(s) for s in sentences if s)
            if title or sent_text:
                context_parts.append(_join_parts([f"{title}", sent_text]))
    context_text = "\n\n".join(context_parts)
    if max_chars > 0:
        context_text = context_text[:max_chars]
    return _join_parts([
        f"Question: {question}" if question else "",
        context_text,
        f"Answer: {answer}" if answer else "",
    ])


def _format_arxiv(row: Dict[str, Any], max_chars: int) -> str:
    article = _safe_text(row.get("article"))
    abstract = _safe_text(row.get("abstract"))
    text = _join_parts([article, f"Abstract: {abstract}" if abstract else ""])
    if max_chars > 0:
        text = text[:max_chars]
    return text


def _format_trivia(row: Dict[str, Any], max_chars: int, context_items: int, context_chars: int) -> str:
    question = _safe_text(row.get("question"))
    answer = row.get("answer")
    if isinstance(answer, dict):
        answer = answer.get("value") or answer.get("normalized_value")
    answer_text = _safe_text(answer)
    context_text = _extract_trivia_context(row, context_items, context_chars)
    text = _join_parts([
        f"Question: {question}" if question else "",
        context_text,
        f"Answer: {answer_text}" if answer_text else "",
    ])
    if max_chars > 0:
        text = text[:max_chars]
    return text


def _load_local_records(path: str, streaming: bool) -> Iterable[Dict[str, Any]]:
    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)
        return

    if path.endswith(".parquet"):
        ds = load_dataset(
            "parquet",
            data_files=path,
            split="train",
            streaming=streaming,
        )
        for row in ds:
            if isinstance(row, dict):
                yield row
        return

    if not path.endswith(".json"):
        raise ValueError(f"Unsupported local file type: {path}")

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                yield item
        return

    if isinstance(payload, dict):
        for key in ["data", "train", "records", "samples", "items"]:
            value = payload.get(key)
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        yield item
                return

    raise ValueError("Unsupported JSON structure for local dataset")


def _normalize_text(text: str, max_chars: int) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    if max_chars > 0:
        return text[:max_chars]
    return text


def _write_jsonl(
    records: Iterable[Dict[str, Any]],
    out_path: str,
    text_fn,
    max_records: int,
    max_text_chars: int,
    keep_empty: bool,
) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    count = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for idx, record in enumerate(records):
            text = text_fn(record)
            text = _normalize_text(text, max_text_chars) if text else ""
            if not text and not keep_empty:
                continue
            payload = {"id": idx, "text": text}
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            count += 1
            if max_records > 0 and count >= max_records:
                break
    return count


def _prepare_local_jsonl(args: argparse.Namespace) -> str:
    out_jsonl = args.out_jsonl or _default_jsonl_path(args.local)
    records = _load_local_records(args.local, args.streaming or args.max_records > 0)

    def text_fn(row: Dict[str, Any]) -> str:
        if args.text_field and args.text_field in row:
            return _safe_text(row.get(args.text_field))
        return _record_to_text_generic(row)

    total = _write_jsonl(
        records,
        out_jsonl,
        text_fn,
        args.max_records,
        args.max_text_chars,
        args.keep_empty,
    )
    print(f"Prepared {total} records at {out_jsonl}")
    return out_jsonl


def _prepare_hf_jsonl(args: argparse.Namespace) -> str:
    dataset_id = args.hf_dataset
    preset = HF_PRESETS.get(dataset_id, {})
    split = args.hf_split or preset.get("default_split") or "train"
    config = args.hf_config or preset.get("default_config")

    use_streaming = args.streaming or args.max_records > 0
    try:
        ds = load_dataset(
            dataset_id,
            config,
            split=split,
            trust_remote_code=args.trust_remote_code,
            streaming=use_streaming,
        )
    except TypeError:
        ds = load_dataset(
            dataset_id,
            config,
            split=split,
            trust_remote_code=args.trust_remote_code,
        )
    out_jsonl = args.out_jsonl or _default_jsonl_path(dataset_id, split)

    def text_fn(row: Dict[str, Any]) -> str:
        if args.text_field and args.text_field in row:
            return _safe_text(row.get(args.text_field))
        if dataset_id == "hotpotqa/hotpot_qa":
            return _format_hotpot(row, args.max_text_chars)
        if dataset_id == "ccdv/arxiv-summarization":
            return _format_arxiv(row, args.max_text_chars)
        if dataset_id == "mandarjoshi/trivia_qa":
            return _format_trivia(row, args.max_text_chars, args.trivia_context_items, args.trivia_context_chars)
        return _record_to_text_generic(row)

    total = _write_jsonl(
        ds,
        out_jsonl,
        text_fn,
        args.max_records,
        args.max_text_chars,
        args.keep_empty,
    )
    print(f"Prepared {total} records at {out_jsonl}")
    return out_jsonl


def _default_jsonl_path(name_or_path: str, split: Optional[str] = None) -> str:
    base = os.path.basename(name_or_path).replace(".jsonl", "").replace(".json", "")
    if "/" in name_or_path:
        base = name_or_path.replace("/", "_")
    if split:
        base = f"{base}_{split}"
    return os.path.join("data", f"{base}.jsonl")


def _default_out_dir(jsonl_path: str) -> str:
    base = os.path.basename(jsonl_path).replace(".jsonl", "")
    return os.path.join("raw_kvcache", base)


def _run_generate_raw_kvcache(args: argparse.Namespace, input_jsonl: str) -> None:
    out_dir = args.out_dir or _default_out_dir(input_jsonl)
    script_path = os.path.join(os.path.dirname(__file__), "generate_raw_kvcache.py")
    cmd = [
        sys.executable,
        script_path,
        "--input-jsonl",
        input_jsonl,
        "--out-dir",
        out_dir,
        "--model",
        args.model,
        "--dtype",
        args.dtype,
        "--model-dtype",
        args.model_dtype,
        "--chunk-size",
        str(args.chunk_size),
        "--max-samples",
        str(args.max_samples),
        "--max-tokens",
        str(args.max_tokens),
        "--max-new-tokens",
        str(args.max_new_tokens),
    ]
    if args.drop_last_chunk:
        cmd.append("--drop-last-chunk")
    if args.stats_only:
        cmd.append("--stats-only")
    if args.device:
        cmd.extend(["--device", args.device])
    if args.device_map is not None:
        cmd.extend(["--device-map", args.device_map])
    if args.num_workers:
        cmd.extend(["--num-workers", str(args.num_workers)])
    if args.seed is not None:
        cmd.extend(["--seed", str(args.seed)])

    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare datasets and generate KV cache")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--local", help="Local dataset path (.jsonl or .json)")
    source.add_argument("--hf-dataset", help="HuggingFace dataset id")

    parser.add_argument("--hf-config", default=None, help="HuggingFace dataset config name")
    parser.add_argument("--hf-split", default=None, help="HuggingFace split name")
    parser.add_argument("--trust-remote-code", action="store_true")

    parser.add_argument("--out-jsonl", default=None, help="Output jsonl path for prepared dataset")
    parser.add_argument("--out-dir", default=None, help="Output KV cache directory")
    parser.add_argument("--text-field", default=None, help="Override text field name")
    parser.add_argument("--max-records", type=int, default=128)
    parser.add_argument("--max-text-chars", type=int, default=0)
    parser.add_argument("--keep-empty", action="store_true")
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Use streaming mode for HF/parquet datasets to avoid full download",
    )

    parser.add_argument("--trivia-context-items", type=int, default=2)
    parser.add_argument("--trivia-context-chars", type=int, default=2000)

    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32", "fp8_e4m3fn", "fp8_e5m2"])
    parser.add_argument("--model-dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=0)
    parser.add_argument("--drop-last-chunk", action="store_true")
    parser.add_argument("--stats-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)

    args = parser.parse_args()

    if args.local:
        jsonl_path = _prepare_local_jsonl(args)
    else:
        jsonl_path = _prepare_hf_jsonl(args)

    if not args.prepare_only:
        _run_generate_raw_kvcache(args, jsonl_path)


if __name__ == "__main__":
    main()

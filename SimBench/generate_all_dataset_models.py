#!/usr/bin/env python3
"""Simple batch runner: multiple datasets x multiple models.

This script wraps generate_kvcache_datasets.py and only exposes a few knobs.

Examples:
  python SimBench/generate_all_dataset_models.py \
    --samples 128 \
    --dtype bf16
"""

import argparse
import os
import subprocess
import sys
from typing import Dict, List


MODELS: Dict[str, str] = {
    "qwen3": "Qwen/Qwen3-8B",
    "qwen2": "Qwen/Qwen2.5-7B-Instruct",
    "llama3": "/home/jzcai/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B",
    "llama2": "meta-llama/Llama-2-7b-hf",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
    "phi4": "microsoft/Phi-4-mini-instruct",
    "deepseek-r1": "deepseek-ai/deepseek-moe-16b-base",
}

DATASETS: List[Dict[str, str]] = [
    # {"name": "narrativeqa", "type": "local", "path": "data/narrativeqa_all.jsonl"},
    # {"name": "sharegpt", "type": "local", "path": "data/ShareGPT_V3_unfiltered_cleaned_split.json"},
    # {"name": "hotpotqa", "type": "hf", "path": "hotpotqa/hotpot_qa", "split": "train", "config": "distractor"},
    # {"name": "arxiv", "type": "hf", "path": "ccdv/arxiv-summarization", "split": "train"},
    # {"name": "trivia_qa", "type": "hf", "path": "mandarjoshi/trivia_qa", "split": "train", "config": "rc"},
    {"name": "wiki", "type": "local", "path": "data/wikitext_all.jsonl"},
]


def _run(cmd: List[str]) -> None:
    print("Running:", " ".join(cmd),flush=True)
    subprocess.check_call(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate KV cache for multiple datasets and models")
    parser.add_argument("--samples", type=int, default=256, help="Max chunks to generate per dataset")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32", "fp8_e4m3fn", "fp8_e5m2"])
    parser.add_argument("--model-dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--out-root", default="raw_kvcache")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--streaming", action="store_true")
    args = parser.parse_args()

    script_path = os.path.join(os.path.dirname(__file__), "generate_kvcache_datasets.py")

    for ds in DATASETS:
        if ds["type"] == "local" and not os.path.exists(ds["path"]):
            print(f"Skipping {ds['name']}: missing {ds['path']}")
            continue

        for model_key, model_name in MODELS.items():
            out_dir = os.path.join(args.out_root, f"{model_key}_{ds['name']}_{args.dtype}")
            if args.skip_existing and os.path.isdir(out_dir) and os.listdir(out_dir):
                print(f"Skipping existing {out_dir}")
                continue

            cmd = [
                sys.executable,
                script_path,
                "--out-dir",
                out_dir,
                "--model",
                model_name,
                "--dtype",
                args.dtype,
                "--model-dtype",
                args.model_dtype,
                "--chunk-size",
                str(args.chunk_size),
                "--max-samples",
                str(args.samples),
                "--drop-last-chunk",
            ]
            if args.streaming:
                cmd.append("--streaming")
             # Debug print to verify command before execution
            
            if ds["type"] == "local":
                cmd.extend(["--local", ds["path"]])
            else:
                cmd.extend(["--hf-dataset", ds["path"]])
                split = ds.get("split")
                if split:
                    cmd.extend(["--hf-split", split])
                config = ds.get("config")
                if config:
                    cmd.extend(["--hf-config", config])
    
            try:
                _run(cmd)
            except subprocess.CalledProcessError as exc:
                print(f"Failed {ds['name']} with {model_key}: {exc}")
                continue


if __name__ == "__main__":
    main()

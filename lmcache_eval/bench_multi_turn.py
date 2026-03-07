"""
Benchmark LMCache TTFT on multi-turn dialogues (Samsum subset).
- Requires vLLM server running with LMCache V1 connector at http://localhost:8000/v1
- Dataset: longbench_data/data/samsum.jsonl (or samsum_e.jsonl fallback)
"""
import json
import time
from pathlib import Path
from typing import List, Dict, Any

from openai import OpenAI
from transformers import AutoTokenizer

BASE_URL = "http://localhost:8000/v1"
MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"
DATA_CANDIDATES = [
    Path(__file__).resolve().parents[2] / "longbench_data" / "data" / "samsum.jsonl",
    Path(__file__).resolve().parents[2] / "longbench_data" / "data" / "samsum_e.jsonl",
]
OUTPUT_PATH = Path(__file__).resolve().parent / "benchmark_results_multi_turn.json"
NUM_SAMPLES = 5
TRUNCATE_CHARS = 12000  # keep prompts within model len budget


def load_dataset() -> List[Dict[str, Any]]:
    for path in DATA_CANDIDATES:
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                return [json.loads(line) for line in f if line.strip()]
    raise FileNotFoundError("No samsum.jsonl or samsum_e.jsonl found in longbench_data/data/")


def to_prompt(sample: Dict[str, Any]) -> str:
    raw = sample.get("input") or sample.get("context") or ""
    text = raw.replace("\r\n", "\n")
    if TRUNCATE_CHARS:
        text = text[:TRUNCATE_CHARS]
    return f"{text}\n\nSummarize the dialogue in 2 sentences."


def measure_ttft(client: OpenAI, messages: List[Dict[str, str]]) -> float:
    start = time.perf_counter()
    ttft = None
    stream = client.chat.completions.create(
        model=client.models.list().data[0].id,
        messages=messages,
        temperature=0.7,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            if ttft is None:
                ttft = time.perf_counter() - start
    if ttft is None:
        raise RuntimeError("No tokens streamed; check server logs.")
    return ttft


def main() -> None:
    data = load_dataset()[:NUM_SAMPLES]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    client = OpenAI(api_key="dummy-key", base_url=BASE_URL)

    results = []
    for idx, sample in enumerate(data, 1):
        prompt = to_prompt(sample)
        token_count = len(tokenizer.encode(prompt))
        messages = [{"role": "user", "content": prompt}]

        print(f"\nSample {idx}/{len(data)} | tokens={token_count}")
        print("Cold query (populate LMCache)...")
        cold_ttft = measure_ttft(client, messages)
        print(f"  Cold TTFT: {cold_ttft:.3f}s")

        print("Warm query (reuse LMCache)...")
        warm_ttft = measure_ttft(client, messages)
        print(f"  Warm TTFT: {warm_ttft:.3f}s")

        improvement = cold_ttft - warm_ttft
        speedup = (cold_ttft / warm_ttft) if warm_ttft > 0 else 0.0
        results.append({
            "sample": idx,
            "tokens": token_count,
            "cold_ttft_sec": cold_ttft,
            "warm_ttft_sec": warm_ttft,
            "improvement_sec": improvement,
            "speedup_x": speedup,
        })

    OUTPUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    avg_cold = sum(r["cold_ttft_sec"] for r in results) / len(results)
    avg_warm = sum(r["warm_ttft_sec"] for r in results) / len(results)
    print("\n=== Aggregate ===")
    print(f"Avg cold TTFT: {avg_cold:.3f}s")
    print(f"Avg warm TTFT: {avg_warm:.3f}s")
    print(f"Avg improvement: {avg_cold - avg_warm:.3f}s ({avg_cold/avg_warm:.1f}x)")
    print(f"Saved results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

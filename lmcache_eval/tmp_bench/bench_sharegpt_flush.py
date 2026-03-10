import json
import argparse
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI
from transformers import AutoTokenizer


def load_samples(path: Path, limit: int) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data[:limit]


def to_prompt(conv: List[Dict[str, str]], tokenizer: AutoTokenizer, max_tokens: int) -> str:
    parts = []
    for turn in conv:
        role = "User" if turn.get("from") == "human" else "Assistant"
        parts.append(f"{role}: {turn.get('value', '')}")
    prompt = "\n".join(parts)
    prompt = prompt.strip() + "\n\n请用中文总结这段对话的要点。"
    tokens = tokenizer.encode(prompt)
    if len(tokens) > max_tokens:
        prompt = tokenizer.decode(tokens[:max_tokens], skip_special_tokens=True)
    return prompt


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
        raise RuntimeError("No tokens streamed; check vLLM server logs.")
    return ttft


def send_prompts(client: OpenAI, prompts: List[str], rate_limit_rps: float) -> List[float]:
    times: List[float] = []
    interval = 1.0 / rate_limit_rps if rate_limit_rps > 0 else 0.0

    for p in prompts:
        t = measure_ttft(client, [{"role": "user", "content": p}])
        times.append(t)
        if interval > 0:
            time.sleep(interval)
    return times


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ShareGPT flush benchmark (LMCache)")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model-id", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--data-path", default=str(Path(__file__).resolve().parent / "../ShareGPT_V3_unfiltered_cleaned_split.json"))
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "benchmark_results_sharegpt_flush.json"))
    parser.add_argument("--num-batches", type=int, default=3, help="Number of disjoint batches (A/B/C...)")
    parser.add_argument("--batch-size", type=int, default=8, help="Prompts per batch")
    parser.add_argument("--rounds", type=int, default=3, help="How many rounds per batch")
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument("--max-prompt-tokens", type=int, default=6000)
    parser.add_argument("--rate-limit-rps", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_path = Path(args.data_path)
    output_path = Path(args.output)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "dummy-key"), base_url=args.base_url)

    needed = args.num_batches * args.batch_size
    samples = load_samples(data_path, max(args.max_samples, needed))
    if len(samples) < needed:
        raise ValueError("Dataset too small for requested batches")

    prompts = [to_prompt(s["conversations"], tokenizer, args.max_prompt_tokens) for s in samples[:needed]]
    batches: List[List[str]] = []
    idx = 0
    for _ in range(args.num_batches):
        batches.append(prompts[idx : idx + args.batch_size])
        idx += args.batch_size

    results: Dict[str, Any] = {"rounds": []}

    for r in range(args.rounds):
        round_record = {"round": r, "batches": []}
        for b_idx, batch in enumerate(batches):
            times = send_prompts(client, batch, args.rate_limit_rps)
            round_record["batches"].append({
                "batch_id": b_idx,
                "ttft": times,
                "avg_ttft": sum(times) / len(times),
            })
            print(f"Round {r} Batch {b_idx}: avg TTFT {sum(times)/len(times):.3f}s")
        results["rounds"].append(round_record)

    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results -> {output_path}")


if __name__ == "__main__":
    main()

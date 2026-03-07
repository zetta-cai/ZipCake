import os
import time
from pathlib import Path

from openai import OpenAI
from transformers import AutoTokenizer

BASE_URL = "http://localhost:8000/v1"
LONG_CONTEXT_FILE = Path(__file__).parent / "man-bash.txt"
MODEL_ID = "Qwen/Qwen3-1.7B"
QUESTION = "Summarize bash in 2 sentences."
TRUNCATION_CHARS = 70000  # rough char limit before token-based trim
MAX_PROMPT_TOKENS = 20000  # keep under model max len

def load_context() -> str:
    if not LONG_CONTEXT_FILE.exists():
        raise FileNotFoundError(
            f"Missing {LONG_CONTEXT_FILE}. Run `man bash > man-bash.txt` in the example folder."
        )
    text = LONG_CONTEXT_FILE.read_text()
    return text[:TRUNCATION_CHARS]


def trim_to_tokens(text: str, tokenizer: AutoTokenizer, max_tokens: int) -> str:
    tokens = tokenizer.encode(text)
    if len(tokens) <= max_tokens:
        return text
    # leave headroom for generation tokens
    trimmed = tokenizer.decode(tokens[:max_tokens], skip_special_tokens=True)
    return trimmed

def query_and_measure(prompt: str, client: OpenAI) -> float:
    start = time.perf_counter()
    ttft = None

    completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=client.models.list().data[0].id,
        temperature=0.7,
        stream=True,
    )

    for chunk in completion:
        chunk_message = chunk.choices[0].delta.content
        if chunk_message is not None:
            if ttft is None:
                ttft = time.perf_counter()
            # print(chunk_message, end="", flush=True)

    # print("\n")
    if ttft is None:
        raise RuntimeError("No tokens streamed; check vLLM server logs.")
    return ttft - start

def main() -> None:
    client = OpenAI(api_key="dummy-key", base_url=BASE_URL)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    long_context = load_context()
    prompt = f"{long_context}\n\n{QUESTION}"
    tokens_before = len(tokenizer.encode(prompt))
    prompt = trim_to_tokens(prompt, tokenizer, MAX_PROMPT_TOKENS)
    tokens_after = len(tokenizer.encode(prompt))
    print(f"Prompt tokens: {tokens_after} (original {tokens_before}, capped to {MAX_PROMPT_TOKENS})")

    print("Querying vLLM server with cold LMCache Disk+CPU Offload")
    cold_ttft = query_and_measure(prompt, client)
    print(f"Cold TTFT: {cold_ttft:.3f} seconds")

    print("\nQuerying vLLM server with warm LMCache Disk+CPU Offload")
    warm_ttft = query_and_measure(prompt, client)
    print(f"Warm TTFT: {warm_ttft:.3f} seconds")

    print(
        f"\nTTFT Improvement: {(cold_ttft - warm_ttft):.3f} seconds "
        f"({(cold_ttft / warm_ttft):.1f}x faster)"
    )

if __name__ == "__main__":
    main()

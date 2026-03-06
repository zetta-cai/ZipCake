
import subprocess
import os
import sys

# Define configuration
MODELS = {
    "qwen3": "Qwen/Qwen3-8B",
    "qwen2": "Qwen/Qwen2.5-7B-Instruct",
    "llama3": "/home/jzcai/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B",
    "llama2": "meta-llama/Llama-2-7b-hf",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
    "phi4": "microsoft/Phi-4-mini-instruct",
    "deepseek-r1": "deepseek-ai/deepseek-moe-16b-base"
}

# Dtypes to generate
# DTYPES = ["fp16", "bf16", "fp8_e4m3fn", "fp8_e5m2"]
DTYPES = ["bf16"]

INPUT_JSONL = "data/longbench_all.jsonl"
OUT_ROOT = "raw_kvcache"
CHUNK_SIZE = 256  # Generate small chunks to add more exp
MAX_SAMPLES = 128

def run_command(cmd):
    print(f"Running: {' '.join(cmd)}")
    subprocess.check_call(cmd)

def main():
    # Ensure input data exists
    if not os.path.exists(INPUT_JSONL):
        print(f"Error: {INPUT_JSONL} not found. Please run merge_longbench_jsonl.py first.")
        sys.exit(1)

    for model_key, model_name in MODELS.items():
        for dtype in DTYPES:
            out_dir = os.path.join(OUT_ROOT, f"{model_key}_{dtype}")
            if os.path.exists(out_dir) and len(os.listdir(out_dir)) > 0:
                print(f"Skipping {out_dir}, already exists.")
                # continue 
                # Uncomment continue if you want to skip existing. 
                # For now we might want to ensure it completes or overwrites?
                # The script generate_raw_kvcache.py skips if chunks exist? 
                # It appends. Let's rely on its behavior or cleanup if needed.
                pass
            
            # Determine model compute dtype
            # If target is fp16, we should compute in fp16 to get full precision entropy.
            # Otherwise default to bf16 (for bf16 target or fp8 targets usually bf16 is fine source)
            model_compute_dtype = "bf16"
            if dtype == "fp16":
                model_compute_dtype = "fp16"
            
            cmd = [
                "conda", "run", "-n", "lmcache",
                "python", "generate_raw_kvcache.py",
                "--input-jsonl", INPUT_JSONL,
                "--out-dir", out_dir,
                "--model", model_name,
                "--dtype", dtype,
                "--model-dtype", model_compute_dtype,
                "--chunk-size", str(CHUNK_SIZE),
                "--max-samples", str(MAX_SAMPLES),
                "--drop-last-chunk" # cleaner analysis
            ]
            
            try:
                run_command(cmd)
            except subprocess.CalledProcessError as e:
                print(f"Failed to run generation for {model_key} {dtype}: {e}")
                # We optionally continue to others
                continue

if __name__ == "__main__":
    main()

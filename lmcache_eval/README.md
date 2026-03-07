# LMCache CPU+SSD KV offload example

This example shows how to offload KV cache to DRAM and SSD with LMCache + vLLM.

## Prerequisites
- GPU with enough VRAM for your chosen model (defaults to `meta-llama/Meta-Llama-3.1-8B-Instruct`).
- `vllm` and `lmcache` installed; `LMCACHE_USE_EXPERIMENTAL` is required for LMCache v1 connectors.
- Hugging Face token (`export HF_TOKEN=...`).
- Python deps: `pip install openai transformers`.

## Prepare data
From this folder:
```bash
man bash > man-bash.txt
```

## Start vLLM with LMCache disk+CPU offload
```bash
cd examples/lmcache_local_offload
chmod +x run_vllm_server.sh
LOCAL_DISK_DIR=$PWD/local_disk \  # optional: set a fast SSD path
MODEL_ID=meta-llama/Meta-Llama-3.1-8B-Instruct \  # override as needed
MAX_MODEL_LEN=16384 \  # increase if your GPU allows
./run_vllm_server.sh
```
Key bits:
- `lmcache_offload.yaml` enables DRAM (`local_cpu`) and SSD (`local_disk`) offload.
- `--kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'` tells vLLM to store and load KV via LMCache.

## Measure warm vs cold TTFT
In a new terminal while the server is running:
```bash
cd examples/lmcache_local_offload
python query_twice.py
```
The first request fills LMCache (cold); the second reuses cached KV from DRAM/SSD (warm) so TTFT should drop.

## Multi-turn benchmark (Samsum)
With the server running, measure cold vs warm TTFT on multi-turn dialogues:
```bash
cd examples/lmcache_local_offload
python bench_multi_turn.py  # uses longbench_data/data/samsum.jsonl
```
Results are written to `benchmark_results_multi_turn.json` with per-sample TTFT and average speedup.

## Config knobs
- `chunk_size`: tokens per KV chunk.
- `local_cpu` / `max_local_cpu_size`: DRAM cache.
- `local_disk` / `max_local_disk_size`: SSD cache path and quota. Use a fast NVMe path for best results.

## Cleanup
Stop the vLLM server and remove the generated `local_disk/` directory if you want to reset the cache.

#!/usr/bin/env bash
set -euo pipefail

MODEL_ID=${MODEL_ID:-Qwen/Qwen3-1.7B}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-20000}
GPU_UTIL=${GPU_UTIL:-0.6}
PORT=${PORT:-8000}
LOCAL_DISK_DIR=${LOCAL_DISK_DIR:-"$PWD/local_disk"}
CONFIG_FILE=${CONFIG_FILE:-"$PWD/lmcache_offload.yaml"}

mkdir -p "$LOCAL_DISK_DIR"
# clean up local disk
echo "Cleaning up local disk path: $LOCAL_DISK_DIR"
rm -f "$LOCAL_DISK_DIR"/* || true

export LMCACHE_USE_EXPERIMENTAL=True
export LMCACHE_CONFIG_FILE="$CONFIG_FILE"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN is not set; export your Hugging Face token before running." >&2
  exit 1
fi

LMCACHE_LOCAL_DISK="file://$LOCAL_DISK_DIR/" \
  vllm serve "$MODEL_ID" \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --port "$PORT" \
  --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \
  # --no-enable-chunked-prefill
# --no-enable-chunked-prefill
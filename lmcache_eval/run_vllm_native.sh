#!/bin/bash
# ZipCake Native Backend - vLLM Server Launch Script
#
# This script starts vLLM with LMCache native backend (C++ DietGPU compression).
# The native backend replaces Python-level compression with a fully C++ pipeline
# for maximum PCIe bandwidth utilization.
#
# Prerequisites:
#   1. Build LMCache with native backend:
#      cd LMCache && pip install -e .
#   2. DietGPU library must be built (DIETGPU_ROOT set during build)
#   3. conda activate lmcache
#
# Usage:
#   ./run_vllm_native.sh [MODEL_ID] [CONFIG_FILE]

set -euo pipefail

# ---- Configurable Parameters ----
MODEL_ID="${1:-Qwen/Qwen3-8B}"
CONFIG_FILE="${2:-$(dirname "$0")/lmcache_native.yaml}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
TP="${TP:-1}"                    # tensor parallelism
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"

# ---- Validate ----
if [ ! -f "$CONFIG_FILE" ]; then
    echo "ERROR: Config file not found: $CONFIG_FILE"
    echo "Create it from lmcache_native.yaml template"
    exit 1
fi

echo "=================================================="
echo "ZipCake Native Backend - vLLM Server"
echo "=================================================="
echo "Model:       $MODEL_ID"
echo "Config:      $CONFIG_FILE"
echo "TP:          $TP"
echo "Max tokens:  $MAX_MODEL_LEN"
echo "GPU util:    $GPU_MEMORY_UTILIZATION"
echo "=================================================="

# ---- Set LMCache config ----
export LMCACHE_CONFIG_FILE="$CONFIG_FILE"

# ---- Launch vLLM ----
vllm serve "$MODEL_ID" \
    --host "$HOST" \
    --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \
    --enable-chunked-prefill \
    "$@"

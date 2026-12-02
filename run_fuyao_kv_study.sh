#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1

HEARTBEAT_PID=""
cleanup() {
    if [[ -n "${HEARTBEAT_PID}" ]]; then
        kill "${HEARTBEAT_PID}" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

(
    while true; do
        sleep 120
        echo "[heartbeat] $(date -u '+%Y-%m-%d %H:%M:%S UTC') still running..."
    done
) &
HEARTBEAT_PID=$!

cd /code
export PYTHONPATH="/code:${PYTHONPATH:-}"

echo "=== ENVIRONMENT INFO ==="
df -h || true
ls -la / || true
nvidia-smi || true
which nvcc && nvcc --version || true
python3 -c "import torch, transformers; avail=torch.cuda.is_available(); props=torch.cuda.get_device_properties(0) if avail else None; print('torch:', torch.__version__, 'transformers:', transformers.__version__, 'cuda:', torch.version.cuda, 'dev:', props.name if props else 'none', 'vram_gb:', round(props.total_memory/(1024**3), 2) if props else 0)"

echo "=== BUILDING EXTENSION (-Xptxas=-v) ==="
python3 setup.py build_ext --inplace

echo "=== RUNNING REAL LLM KV CODEC STUDY ==="
JSON_OUT="/tmp/real_kv_codec_study.json"
python3 bench/analyze_real_kv_codecs.py --kv-chunk /code/tmp_data/chunk_000000_000256.pt --seq-len 2048 --max-models 2 --json-out "${JSON_OUT}"

for OUT_DIR in "/workspace-wl/caijz2@xiaopeng.com/WorkSpace/output" "/workspace/caijz2@xiaopeng.com/WorkSpace/output"; do
    if [[ -d "${OUT_DIR}" ]]; then
        cp "${JSON_OUT}" "${OUT_DIR}/real_kv_codec_study.json"
        echo "Copied study JSON to ${OUT_DIR}/real_kv_codec_study.json"
    fi
done

echo "=== REAL_KV_STUDY_JSON_START ==="
cat "${JSON_OUT}"
echo ""
echo "=== REAL_KV_STUDY_JSON_END ==="

echo "=== DONE ==="

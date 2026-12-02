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
nvidia-smi || true
which nvcc && nvcc --version || true
python3 -c "import torch; avail=torch.cuda.is_available(); props=torch.cuda.get_device_properties(0) if avail else None; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'avail:', avail, 'dev:', props.name if props else 'none', 'cap:', f'{props.major}.{props.minor}' if props else 'none', 'sms:', props.multi_processor_count if props else 0, 'vram_gb:', round(props.total_memory/(1024**3), 2) if props else 0)"

echo "=== BUILDING EXTENSION (-Xptxas=-v) ==="
python3 setup.py build_ext --inplace

echo "=== RUNNING CORRECTNESS TESTS ==="
python3 tests/test_correctness.py
python3 tests/test_fast27_m1.py
python3 tests/test_decode_native.py
python3 tests/test_serving_v4.py
python3 tests/test_asym3b_v5.py

echo "=== RUNNING SERVING V4 BENCHMARK ==="
JSON_OUT="/tmp/zipcake_serving_v4_results.json"
python3 bench/bench_serving_throughput.py --json-out "${JSON_OUT}"

for OUT_DIR in "/workspace-wl/caijz2@xiaopeng.com/WorkSpace/output" "/workspace/caijz2@xiaopeng.com/WorkSpace/output"; do
    if [[ -d "${OUT_DIR}" ]]; then
        if [[ "${OUT_DIR}" == /workspace-wl/* ]]; then
            DEST="${OUT_DIR}/zipcake_serving_v4_results_sh_${HOSTNAME:-host}.json"
        else
            DEST="${OUT_DIR}/zipcake_serving_v4_results_${HOSTNAME:-host}.json"
        fi
        cp "${JSON_OUT}" "${DEST}"
        echo "Copied results JSON to ${DEST}"
    fi
done

echo "=== DONE ==="

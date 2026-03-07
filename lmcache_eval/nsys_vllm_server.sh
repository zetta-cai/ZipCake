#!/bin/bash
# NSYS 性能分析脚本
# 使用方法: sudo -E bash -c "source /opt/conda/etc/profile.d/conda.sh && conda activate lmcache && bash nsys_vllm_server.sh vllm"
set -e

# 默认参数
OUTPUT_NAME=${1:-"profile_report"}
MODEL=${2:-"Qwen/Qwen3-1.7B"}
shift 2 2>/dev/null || shift 1 2>/dev/null || true
EXTRA_ARGS="$@"

# 检查 nsys 是否安装
if ! command -v nsys &> /dev/null; then
    echo "错误: 未找到 nsys 命令"
    echo "请先安装 NVIDIA Nsight Systems"
    echo "访问: https://developer.nvidia.com/nsight-systems"
    exit 1
fi

echo "=========================================="
echo "NSYS 性能分析"
echo "=========================================="
echo "输出文件: ${OUTPUT_NAME}.qdrep"
echo "模型: ${MODEL}"
echo "额外参数: ${EXTRA_ARGS}"
echo "=========================================="
echo ""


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


# 运行分析
LMCACHE_LOCAL_DISK="file://$LOCAL_DISK_DIR/" \
nsys profile \
    --output=$OUTPUT_NAME \
    --trace=cuda,nvtx,osrt \
    --cuda-memory-usage=true \
    --gpu-metrics-devices=all \
    --force-overwrite=true \
vllm serve "$MODEL_ID" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --port "$PORT" \
    --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'
        # --disable-timing



echo ""
echo "=========================================="
echo "分析完成！"
echo "=========================================="
echo "使用以下命令查看结果："
echo "  nsys-ui ${OUTPUT_NAME}.qdrep"
echo ""
echo "或者导出文本报告："
echo "  nsys stats --report gputrace --report cputrace ${OUTPUT_NAME}.qdrep"
echo "=========================================="

# sudo -E bash -c "source /opt/conda/etc/profile.d/conda.sh && conda activate lmcache && bash nsys_vllm_server.sh vllm"
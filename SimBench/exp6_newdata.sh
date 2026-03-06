#!/bin/bash

# ==================== 核心配置（仅需修改这里）====================
# llama2
MODELS=("qwen3")          # 要测试的模型列表
DTYPES=("fp16" "fp8_e5m2" "fp8_e4m3fn")             # 要测试的数据类型
#  "fp16" "fp8_e5m2" "fp8_e4m3fn"
MAX_CHUNKS=64                      # 最大chunk数
BASE_PATH="/home/jzcai/CompressTransformer/SimBench/raw_kvcache/"
SCRIPT_PATH="/home/jzcai/CompressTransformer/SimBench/exp_bench_kvcache_e2e_cli.py"
# ==================== 无需修改以下内容 ====================

# 定义两组codecs（和你原命令一致）
CODECS_SETS=(
    "nvcomp-ans nvcomp-zstd"
    "compactkv dietgpu"
)

# 遍历所有组合执行
for model in "${MODELS[@]}"; do
  for dtype in "${DTYPES[@]}"; do
    # 拼接输入路径
    input_root="${BASE_PATH}/${model}_${dtype}/"
    # 跳过不存在的路径（可选，增加健壮性）
    [ ! -d "$input_root" ] && echo "⚠️ 路径不存在：$input_root，跳过" && continue
    echo "🚀 Running for ${model}_${dtype} with input root: $input_root"
    # 执行两组codecs测试
    for codecs in "${CODECS_SETS[@]}"; do
      echo "cmd:  python -u  $SCRIPT_PATH --chunk-size 256 --input-root $input_root --codecs $codecs --max-chunks $MAX_CHUNKS --num-chunks 128"
      python -u  "$SCRIPT_PATH" --chunk-size 256 --input-root "$input_root" --codecs $codecs --max-chunks $MAX_CHUNKS --num-chunks 128
      sleep 2
    done
    
    echo "✅ Done for ${model}_${dtype}"
    sleep 2
  done
done
# 128 /8
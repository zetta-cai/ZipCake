#!/bin/bash

# 定义要执行的所有data-root列表
DATA_ROOTS=(

  "raw_kvcache/mistral_bf16/"
  "raw_kvcache/phi4_bf16/"
  "raw_kvcache/qwen2_bf16/"
  "raw_kvcache/qwen3_bf16/"
  "raw_kvcache/deepseek-r1_bf16/"
    "raw_kvcache/llama2_bf16/"
)

# 遍历所有data-root，执行指令并休眠2秒
for root in "${DATA_ROOTS[@]}"; do
  echo "========================================"
  echo "开始执行: $root"
  echo "========================================"
  
  # 执行Python指令（保留你原有的参数）
  python3 exp1_bench_compression_system_dfll_cachegen.py \
    --data-root "$root" \
    --chunk-size 256 \
    --limit-chunks 32 \
    --batch-size 32
  
  # 检查上一条指令是否执行成功
  if [ $? -eq 0 ]; then
    echo "✅ $root 执行完成"
  else
    echo "❌ $root 执行失败"
  fi
  
  # 执行完一条后休眠2秒
  echo "休眠2秒..."
  sleep 2
  echo -e "\n"  # 空行分隔，便于查看日志
done

echo "🎉 所有指令执行完毕！"
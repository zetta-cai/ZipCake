

# python exp2_bench_compact_kv_tuning.py \
#    --data-roots \
#   raw_kvcache/llama2_bf16 \
#   raw_kvcache/llama2_fp16 \
#   raw_kvcache/llama2_fp8_e4m3fn \
#   raw_kvcache/llama2_fp8_e5m2 \
#   raw_kvcache/llama3_bf16 \
#   raw_kvcache/llama3_fp16 \
#   raw_kvcache/llama3_fp8_e4m3fn \
#   raw_kvcache/llama3_fp8_e5m2 \
#   raw_kvcache/mistral_bf16 \
#   raw_kvcache/mistral_fp16 \
#   raw_kvcache/mistral_fp8_e4m3fn \
#   raw_kvcache/mistral_fp8_e5m2 \
#   raw_kvcache/phi4_bf16 \
#   raw_kvcache/phi4_fp16 \
#   raw_kvcache/phi4_fp8_e4m3fn \
#   raw_kvcache/phi4_fp8_e5m2 \
#   raw_kvcache/qwen2_bf16 \
#   raw_kvcache/qwen2_fp16 \
#   raw_kvcache/qwen2_fp8_e4m3fn \
#   raw_kvcache/qwen2_fp8_e5m2 \
#   raw_kvcache/qwen3_bf16 \
#   raw_kvcache/qwen3_fp16 \
#   raw_kvcache/qwen3_fp8_e4m3fn \
#   raw_kvcache/qwen3_fp8_e5m2 \
#   raw_kvcache/deepseek-r1_bf16 \
#   raw_kvcache/deepseek-r1_fp16 \
#   raw_kvcache/deepseek-r1_fp8_e4m3fn \
#   raw_kvcache/deepseek-r1_fp8_e5m2 \
#   --chunk-size 256 \
#   --limit-chunks 128 \
#   --batch-size 1,2,3,4 \
#   --layer-groups 1,2,4 \
#   --kv-modes=separate  > exp2_new.txt 


# sleep 10

python -u exp2_bench_compact_kv_tuning_old.py \
   --data-roots \
  raw_kvcache/llama2_bf16 \
  raw_kvcache/llama2_fp16 \
  raw_kvcache/llama2_fp8_e4m3fn \
  raw_kvcache/llama2_fp8_e5m2 \
  raw_kvcache/llama3_bf16 \
  raw_kvcache/llama3_fp16 \
  raw_kvcache/llama3_fp8_e4m3fn \
  raw_kvcache/llama3_fp8_e5m2 \
  raw_kvcache/mistral_bf16 \
  raw_kvcache/mistral_fp16 \
  raw_kvcache/mistral_fp8_e4m3fn \
  raw_kvcache/mistral_fp8_e5m2 \
  raw_kvcache/phi4_bf16 \
  raw_kvcache/phi4_fp16 \
  raw_kvcache/phi4_fp8_e4m3fn \
  raw_kvcache/phi4_fp8_e5m2 \
  raw_kvcache/qwen2_bf16 \
  raw_kvcache/qwen2_fp16 \
  raw_kvcache/qwen2_fp8_e4m3fn \
  raw_kvcache/qwen2_fp8_e5m2 \
  raw_kvcache/qwen3_bf16 \
  raw_kvcache/qwen3_fp16 \
  raw_kvcache/qwen3_fp8_e4m3fn \
  raw_kvcache/qwen3_fp8_e5m2 \
  raw_kvcache/deepseek-r1_bf16 \
  raw_kvcache/deepseek-r1_fp16 \
  raw_kvcache/deepseek-r1_fp8_e4m3fn \
  raw_kvcache/deepseek-r1_fp8_e5m2 \
  --chunk-size 256 \
  --limit-chunks 128 \
  --batch-size 1,2,3,4 \
  --layer-groups 1,2,4 \
  --kv-modes=separate  > exp2_all_old_version_final.txt 
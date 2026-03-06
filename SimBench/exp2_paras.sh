
# python exp2_bench_compact_kv_tuning.py    --data-roots   raw_kvcache/llama2_bf16    --chunk-size 256   --limit-chunks 128   --batch-size 1,2,4   --layer-groups 1,2,4   --kv-modes=separate

# python exp2_bench_compact_kv_tuning.py \
#    --data-roots \
#   raw_kvcache/qwen3_bf16 \
#   raw_kvcache/qwen3_fp8_e5m2 \
#   --chunk-size 256 \
#   --limit-chunks 128 \
#   --batch-size 16 \
#   --layer-groups 1,2,4,6,12,18,-1 \
#   --kv-modes=separate,combined    --flush-l2-mb 128 > exp2_para_new_16.txt 


# # sleep 10

# python exp2_bench_compact_kv_tuning_old.py \
#    --data-roots \
#   raw_kvcache/qwen3_bf16 \
#   raw_kvcache/qwen3_fp8_e5m2 \
#   --chunk-size 256 \
#   --limit-chunks 128 \
#   --batch-size 16 \
#   --layer-groups 1,2,4,6,12,18,-1\
#   --kv-modes=separate,combined   --flush-l2-mb 128 > exp2_para_old_16.txt 

# sleep 10
python exp2_bench_compact_kv_tuning.py --data-roots /home/jzcai/CompressTransformer/SimBench/raw_kvcache/qwen3_bf16/ \
   --chunk-size 4096 \
   --limit-chunks 32 \
   --batch-size 4 \
   --layer-groups=1,4,-1 \
   --flush-l2-mb 128  \
   --kv-modes=separate,combined  > exp2_para_new_token_split.txt

sleep 10
python exp2_bench_compact_kv_tuning_old.py --data-roots /home/jzcai/CompressTransformer/SimBench/raw_kvcache/qwen3_bf16/ \
   --chunk-size 4096 \
   --limit-chunks 32 \
   --batch-size 4 \
   --layer-groups=1,4,-1 \
   --flush-l2-mb 128 \
   --kv-modes=separate,combined  > exp2_para_old_token_split.txt


# python exp2_bench_compact_kv_tuning.py \
#    --data-roots \
#   raw_kvcache/qwen3_bf16 \
#   raw_kvcache/qwen3_fp8_e5m2 \
#   --chunk-size 256 \
#   --limit-chunks 128 \
#   --batch-size 1,2,3,4 \
#   --layer-groups 1,2,4,6,12,18,-1 \
#   --kv-modes=separate,combined  > exp2_para_new_head.txt 


# sleep 10

# python exp2_bench_compact_kv_tuning_old.py \
#    --data-roots \
#   raw_kvcache/qwen3_bf16 \
#   raw_kvcache/qwen3_fp8_e5m2 \
#   --chunk-size 256 \
#   --limit-chunks 128 \
#   --batch-size 1,2,3,4 \
#   --layer-groups 1,2,4,6,12,18,-1\
#   --kv-modes=separate,combined  > exp2_para_old_head.txt 
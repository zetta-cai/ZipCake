#!/usr/bin/env bash

NEW_OUT=exp2_para_new_token_split.txt
OLD_OUT=exp2_para_old_token_split.txt

# Clear output files before starting
> "$NEW_OUT"
> "$OLD_OUT"

for CHUNK_SIZE in 64 128 256 512 1024 2048 4096; do
    echo "========== chunk-size=${CHUNK_SIZE} ==========" | tee -a "$NEW_OUT" "$OLD_OUT"

    python exp2_bench_compact_kv_tuning.py \
        --data-roots /home/jzcai/CompressTransformer/SimBench/raw_kvcache/qwen3_bf16/ \
        --chunk-size "$CHUNK_SIZE" \
        --limit-chunks 32 \
        --batch-size 4 \
        --layer-groups=1,4,-1 \
        --flush-l2-mb 128 \
        --kv-modes=separate,combined >> "$NEW_OUT"

    sleep 10

    python exp2_bench_compact_kv_tuning_old.py \
        --data-roots /home/jzcai/CompressTransformer/SimBench/raw_kvcache/qwen3_bf16/ \
        --chunk-size "$CHUNK_SIZE" \
        --limit-chunks 32 \
        --batch-size 4 \
        --layer-groups=1,4,-1 \
        --flush-l2-mb 128 \
        --kv-modes=separate,combined >> "$OLD_OUT"

    sleep 10
done

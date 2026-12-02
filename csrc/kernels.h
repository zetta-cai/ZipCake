#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace zipcake_ans_fa2 {

// Tile and head dimensions fixed for FlashAttention-2 Ampere/Hopper Tensor Core kernels.
constexpr int FA_BR = 64;
constexpr int FA_BC = 64;
constexpr int FA_HD = 128;
constexpr int FA_WARP_ROWS = 16;   // 4 warps * 16 = 64 rows
constexpr int FA_LANE_COLS = 4;    // 32 lanes * 4 = 128 cols
constexpr int FA_LANE_STEPS = 64;  // 16 * 4 = 64 elements per lane per tile

// Per-warp SMEM staging capacity for v3 ILP=2 branchless rANS decode
constexpr int V3_SMEM_STAGE_WORDS = 1088;  // 1024 max fast-path words + 64 overrun padding
constexpr int V3_FAST_MAX_WORDS = 1024;

// Per-warp-tile fixed stride in uint16 words for 1-pass encoder scratch buffer
// (128 header words + 2048 worst-case renorm words = 2176 uint16s)
constexpr int FAST_SCRATCH_STRIDE_WORDS = 2176;

// v4: 64-row Super-Tile (8192 elems/warp), ILP=4 rANS, shared per-layer table
constexpr int V4_FAST_MAX_WORDS = 3072;
constexpr int V4_SMEM_STAGE_WORDS = 3136;    // 3072 + 64 overrun padding
constexpr int V4_MAX_WORDS_PER_TILE = 8448;  // 256 header words (4 states * 32 lanes) + 8192 worst-case words

// ---------------------------------------------------------------------------
// Shared Codec (v1/v2 ILP=1 and v3 ILP=2)
// ---------------------------------------------------------------------------
void launch_build_ans_tables(
    const __nv_bfloat16* kv_data,  // [B, H_kv, S_kv, 128]
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,                 // 9 or 10
    uint32_t* dec_lut,             // [B, H_kv, 1 << prob_bits]
    uint32_t* enc_pdf,             // [B, H_kv, 256]
    uint32_t* enc_cdf,             // [B, H_kv, 256]
    cudaStream_t stream);

void launch_ans_compress_pass1(
    const __nv_bfloat16* kv_data,
    const uint32_t* enc_pdf,
    const uint32_t* enc_cdf,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    uint32_t* raw_lo,
    int64_t* word_counts,
    cudaStream_t stream);

void launch_ans_compress_pass2(
    const __nv_bfloat16* kv_data,
    const uint32_t* enc_pdf,
    const uint32_t* enc_cdf,
    const int64_t* ans_offsets,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    uint16_t* ans_blob,
    cudaStream_t stream);

void launch_ans_decompress_tile(
    const uint32_t* raw_lo,
    const uint16_t* ans_blob,
    const int64_t* ans_offsets,
    const uint32_t* dec_lut,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    __nv_bfloat16* kv_out,
    cudaStream_t stream);

// v3 ILP=2 Codec
void launch_ans_compress_ilp2_pass1(
    const __nv_bfloat16* kv_data,
    const uint32_t* enc_pdf,
    const uint32_t* enc_cdf,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    uint32_t* raw_lo,
    int64_t* word_counts,
    cudaStream_t stream);

void launch_ans_compress_ilp2_pass2(
    const __nv_bfloat16* kv_data,
    const uint32_t* enc_pdf,
    const uint32_t* enc_cdf,
    const int64_t* ans_offsets,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    uint16_t* ans_blob,
    cudaStream_t stream);

void launch_ans_decompress_tile_ilp2(
    const uint32_t* raw_lo,
    const uint16_t* ans_blob,
    const int64_t* ans_offsets,
    const uint32_t* dec_lut,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    __nv_bfloat16* kv_out,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// Attention Kernels (v1/v2)
// ---------------------------------------------------------------------------
void launch_uncompressed_fa2(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    float sm_scale,
    bool causal,
    int num_splits,
    cudaStream_t stream);

void launch_fused_ans_fa2_seq(
    const __nv_bfloat16* q,
    const uint32_t* k_raw_lo,
    const uint16_t* k_ans_blob,
    const int64_t* k_ans_offsets,
    const uint32_t* k_dec_lut,
    const uint32_t* v_raw_lo,
    const uint16_t* v_ans_blob,
    const int64_t* v_ans_offsets,
    const uint32_t* v_dec_lut,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    int prob_bits,
    float sm_scale,
    bool causal,
    int num_splits,
    cudaStream_t stream);

void launch_fused_ans_fa2_ws(
    const __nv_bfloat16* q,
    const uint32_t* k_raw_lo,
    const uint16_t* k_ans_blob,
    const int64_t* k_ans_offsets,
    const uint32_t* k_dec_lut,
    const uint32_t* v_raw_lo,
    const uint16_t* v_ans_blob,
    const int64_t* v_ans_offsets,
    const uint32_t* v_dec_lut,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    int prob_bits,
    float sm_scale,
    bool causal,
    int num_splits,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// Attention Kernels v3 (GQA-Packed CTA + ILP=2 SMEM-Staged rANS + Low-Reg MMA)
// ---------------------------------------------------------------------------
void launch_splitkv_combine(
    const float* out_part,
    const float* lse_part,
    __nv_bfloat16* out,
    int B,
    int H_q,
    int S_q,
    int num_splits,
    cudaStream_t stream);

void launch_uncompressed_fa2_gqa_v3(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    float sm_scale,
    bool causal,
    int num_splits,
    cudaStream_t stream);

void launch_fused_ans_fa2_v3_seq(
    const __nv_bfloat16* q,
    const uint32_t* k_raw_lo,
    const uint16_t* k_ans_blob,
    const int64_t* k_ans_offsets,
    const uint32_t* k_dec_lut,
    const uint32_t* v_raw_lo,
    const uint16_t* v_ans_blob,
    const int64_t* v_ans_offsets,
    const uint32_t* v_dec_lut,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    int prob_bits,
    float sm_scale,
    bool causal,
    int num_splits,
    cudaStream_t stream);

void launch_fused_ans_fa2_v3_ws(
    const __nv_bfloat16* q,
    const uint32_t* k_raw_lo,
    const uint16_t* k_ans_blob,
    const int64_t* k_ans_offsets,
    const uint32_t* k_dec_lut,
    const uint32_t* v_raw_lo,
    const uint16_t* v_ans_blob,
    const int64_t* v_ans_offsets,
    const uint32_t* v_dec_lut,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    int prob_bits,
    float sm_scale,
    bool causal,
    int num_splits,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// FAST '27 Milestone 1 Extensions:
//   1. Fast 1-pass BF16 rANS Encoder (multi-SM hist + Barrett __umulhi div)
//   2. Fused ans_decompress_to_paged_kv + Uncompressed Scatter baseline
//   3. Streaming Partial Attention + Online Softmax Merge
//   4. Fast 1-pass & ILP=2 Codec for 8-bit FP8 tensors (uint8 byte view)
// ---------------------------------------------------------------------------
void launch_build_ans_tables_fast(
    const __nv_bfloat16* kv_data,  // [B, H_kv, S_kv, 128]
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,                 // 9 or 10
    uint32_t* gmem_hist,           // [B, H_kv, 256]
    uint32_t* dec_lut,             // [B, H_kv, 1 << prob_bits]
    uint32_t* enc_pdf,             // [B, H_kv, 256]
    uint32_t* enc_cdf,             // [B, H_kv, 256]
    uint32_t* enc_rcp_mul,         // [B, H_kv, 256]
    uint32_t* enc_rcp_shift,       // [B, H_kv, 256]
    cudaStream_t stream);

void launch_ans_compress_ilp2_1pass(
    const __nv_bfloat16* kv_data,
    const uint32_t* enc_pdf,
    const uint32_t* enc_cdf,
    const uint32_t* enc_rcp_mul,
    const uint32_t* enc_rcp_shift,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    uint32_t* raw_lo,
    int64_t* word_counts,          // [num_wt]
    uint16_t* scratch_blob,        // [num_wt, FAST_SCRATCH_STRIDE_WORDS]
    cudaStream_t stream);

void launch_ans_compact_blob(
    const uint16_t* scratch_blob,  // [num_wt, FAST_SCRATCH_STRIDE_WORDS]
    const int64_t* ans_offsets,    // [num_wt + 1]
    int B,
    int H_kv,
    int num_tiles,
    uint16_t* ans_blob,
    cudaStream_t stream);

void launch_ans_decompress_to_paged_kv(
    const uint32_t* raw_lo,
    const uint16_t* ans_blob,
    const int64_t* ans_offsets,
    const uint32_t* dec_lut,
    const int32_t* block_table,    // [B, num_pages]
    int B,
    int H_kv,
    int S_kv,
    int num_pages,
    int prob_bits,
    __nv_bfloat16* paged_kv,       // [num_blocks, 16, H_kv, 128]
    cudaStream_t stream);

void launch_scatter_to_paged_kv(
    const __nv_bfloat16* kv_in,    // [B, H_kv, S_kv, 128]
    const int32_t* block_table,    // [B, num_pages]
    int B,
    int H_kv,
    int S_kv,
    int num_pages,
    __nv_bfloat16* paged_kv,       // [num_blocks, 16, H_kv, 128]
    cudaStream_t stream);

void launch_online_softmax_merge(
    const float* out_part,         // [B, H_q, num_splits, S_q, 128]
    const float* lse_part,         // [B, H_q, num_splits, S_q] (log2 domain)
    float* out_acc,                // [B, H_q, S_q, 128]
    float* lse_acc,                // [B, H_q, S_q] (log2 domain)
    int B,
    int H_q,
    int S_q,
    int num_splits,
    cudaStream_t stream);

void launch_uncompressed_fa2_gqa_v3_partial(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    float sm_scale,
    bool causal,
    int num_splits,
    cudaStream_t stream);

void launch_fused_ans_fa2_v3_ws_partial(
    const __nv_bfloat16* q,
    const uint32_t* k_raw_lo,
    const uint16_t* k_ans_blob,
    const int64_t* k_ans_offsets,
    const uint32_t* k_dec_lut,
    const uint32_t* v_raw_lo,
    const uint16_t* v_ans_blob,
    const int64_t* v_ans_offsets,
    const uint32_t* v_dec_lut,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    int prob_bits,
    float sm_scale,
    bool causal,
    int num_splits,
    cudaStream_t stream);

void launch_build_ans_tables_u8(
    const uint8_t* data,           // [B, H_kv, S_kv, 128]
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    uint32_t* gmem_hist,           // [B, H_kv, 256]
    uint32_t* dec_lut,             // [B, H_kv, 1 << prob_bits]
    uint32_t* enc_pdf,             // [B, H_kv, 256]
    uint32_t* enc_cdf,             // [B, H_kv, 256]
    uint32_t* enc_rcp_mul,         // [B, H_kv, 256]
    uint32_t* enc_rcp_shift,       // [B, H_kv, 256]
    cudaStream_t stream);

void launch_ans_compress_u8_1pass(
    const uint8_t* data,           // [B, H_kv, S_kv, 128]
    const uint32_t* enc_pdf,
    const uint32_t* enc_cdf,
    const uint32_t* enc_rcp_mul,
    const uint32_t* enc_rcp_shift,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    int64_t* word_counts,          // [num_wt]
    uint16_t* scratch_blob,        // [num_wt, FAST_SCRATCH_STRIDE_WORDS]
    cudaStream_t stream);

void launch_ans_decompress_u8_ilp2(
    const uint16_t* ans_blob,
    const int64_t* ans_offsets,
    const uint32_t* dec_lut,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    uint8_t* out_data,             // [B, H_kv, S_kv, 128]
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// Decode-Native Register-Streamed Kernels (S_q = 1, D = 128, G in {1,2,4,8})
// Mod 1: Register-streamed rANS decode + online softmax
// Mod 2A/2B: Bit-parallel BitPack-4b & BitPack-3b (SignExp4+Mant7)
// Mod 3: Two-stage progressive coarse scoring & selective attention on BP3
// ---------------------------------------------------------------------------
void launch_uncompressed_decode_reg(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_kv,
    float sm_scale,
    int num_splits,
    cudaStream_t stream);

void launch_fused_rans_decode_reg(
    const __nv_bfloat16* q,
    const uint32_t* k_raw_lo,
    const uint16_t* k_ans_blob,
    const int64_t* k_ans_offsets,
    const uint32_t* k_dec_lut,
    const uint32_t* v_raw_lo,
    const uint16_t* v_ans_blob,
    const int64_t* v_ans_offsets,
    const uint32_t* v_dec_lut,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_kv,
    int prob_bits,
    float sm_scale,
    int num_splits,
    cudaStream_t stream);

void launch_bp_compact_outliers(
    const uint8_t* scratch_outliers,  // [num_wt, 2048]
    const int64_t* outlier_offsets,   // [num_wt + 1]
    int B,
    int H_kv,
    int num_tiles,
    uint8_t* outlier_exps,
    cudaStream_t stream);

void launch_bp4_compress_1pass(
    const __nv_bfloat16* kv,          // [B, H_kv, S_kv, 128]
    int B,
    int H_kv,
    int S_kv,
    uint32_t* base_exp,               // [B, H_kv, num_tiles, 32]
    uint32_t* raw_lo,                 // [num_wt, 4, 32, 4] (uint4 view)
    uint32_t* exp4_packed,            // [num_wt, 4, 32, 2] (uint2 view)
    int64_t* outlier_counts,          // [num_wt]
    uint8_t* scratch_outliers,        // [num_wt, 2048]
    cudaStream_t stream);

void launch_bp4_decompress(
    const uint32_t* base_exp,
    const uint32_t* raw_lo,
    const uint32_t* exp4_packed,
    const uint8_t* outlier_exps,
    const int64_t* outlier_offsets,
    int B,
    int H_kv,
    int S_kv,
    __nv_bfloat16* kv_out,
    cudaStream_t stream);

void launch_fused_bp4_decode_reg(
    const __nv_bfloat16* q,
    const uint32_t* k_base,
    const uint32_t* k_raw_lo,
    const uint32_t* k_exp4,
    const uint8_t* k_out_exps,
    const int64_t* k_out_offs,
    const uint32_t* v_base,
    const uint32_t* v_raw_lo,
    const uint32_t* v_exp4,
    const uint8_t* v_out_exps,
    const int64_t* v_out_offs,
    bool packed_meta,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_kv,
    float sm_scale,
    int num_splits,
    cudaStream_t stream);

void launch_bp3_compress_1pass(
    const __nv_bfloat16* kv,          // [B, H_kv, S_kv, 128]
    int B,
    int H_kv,
    int S_kv,
    uint32_t* base_exp,               // [B, H_kv, num_tiles, 32]
    uint32_t* sign_exp4,              // [num_wt, 2, 32, 4] (uint4 view)
    uint32_t* mant7,                  // [num_wt, 2, 7, 32]
    int64_t* outlier_counts,          // [num_wt]
    uint8_t* scratch_outliers,        // [num_wt, 2048]
    cudaStream_t stream);

void launch_bp3_decompress(
    const uint32_t* base_exp,
    const uint32_t* sign_exp4,
    const uint32_t* mant7,
    const uint8_t* outlier_exps,
    const int64_t* outlier_offsets,
    int B,
    int H_kv,
    int S_kv,
    __nv_bfloat16* kv_out,
    cudaStream_t stream);

void launch_fused_bp3_decode_reg(
    const __nv_bfloat16* q,
    const uint32_t* k_base,
    const uint32_t* k_se4,
    const uint32_t* k_mant7,
    const uint8_t* k_out_exps,
    const int64_t* k_out_offs,
    const uint32_t* v_base,
    const uint32_t* v_se4,
    const uint32_t* v_mant7,
    const uint8_t* v_out_exps,
    const int64_t* v_out_offs,
    bool packed_meta,
    const int32_t* selected_tiles,    // nullptr -> all tiles (lossless); else [B*H_kv, num_selected_tiles]
    int num_selected_tiles,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_kv,
    float sm_scale,
    int num_splits,
    cudaStream_t stream);

void launch_bp3_score_pages(
    const __nv_bfloat16* q,
    const uint32_t* k_base,
    const uint32_t* k_se4,
    const uint8_t* k_out_exps,
    const int64_t* k_out_offs,
    bool packed_meta,
    float* page_scores,               // [B, H_kv, num_tiles]
    int B,
    int H_q,
    int H_kv,
    int S_kv,
    float sm_scale,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// rANS v4: 64-Row Super-Tile ILP=4 Shared Layer Table + 1-Pass Atomic Append
// ---------------------------------------------------------------------------
void launch_build_ans_tables_layer(
    const __nv_bfloat16* kv_data,     // [B, H_kv, S_kv, 128]
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,                    // 9 or 10
    uint64_t* gmem_hist_u64,          // [256]
    uint32_t* dec_lut,                // [1 << prob_bits]
    uint32_t* enc_pdf,                // [256]
    uint32_t* enc_cdf,                // [256]
    uint32_t* enc_rcp_mul,            // [256]
    uint32_t* enc_rcp_shift,          // [256]
    cudaStream_t stream);

void launch_ans_v4_64r_compress_atomic(
    const __nv_bfloat16* kv_data,     // [B, H_kv, S_kv, 128]
    const uint32_t* enc_pdf,          // [256]
    const uint32_t* enc_cdf,          // [256]
    const uint32_t* enc_rcp_mul,      // [256]
    const uint32_t* enc_rcp_shift,    // [256]
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,                    // 9 or 10
    uint32_t* raw_lo,                 // [B * H_kv * num_tiles * 64 * 32]
    uint16_t* ans_blob,               // capacity >= B * H_kv * num_tiles * V4_MAX_WORDS_PER_TILE
    int64_t* ans_meta,                // [B * H_kv * num_tiles], (off << 16) | total_words
    uint64_t* global_cursor,          // [1] uint64 word cursor (zeroed inside)
    cudaStream_t stream);

void launch_ans_v4_64r_decompress(
    const uint32_t* raw_lo,
    const uint16_t* ans_blob,
    const int64_t* ans_meta,
    const uint32_t* dec_lut,          // [1 << prob_bits] shared layer table
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    __nv_bfloat16* kv_out,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// 1-Pass Atomic Zero-Sync BitPack-4b & BitPack-3b
// ---------------------------------------------------------------------------
void launch_bp4_compress_atomic(
    const __nv_bfloat16* kv,          // [B, H_kv, S_kv, 128]
    int B,
    int H_kv,
    int S_kv,
    uint32_t* base_exp,               // [B, H_kv, num_tiles, 32]
    uint32_t* raw_lo,                 // [num_wt, 4, 32, 4]
    uint32_t* exp4_packed,            // [num_wt, 4, 32, 2]
    uint8_t* outlier_exps,            // capacity [num_wt * 2048]
    int64_t* outlier_meta,            // [num_wt], (off << 16) | count
    uint64_t* global_cursor,          // [1]
    cudaStream_t stream);

void launch_bp4_decompress_meta(
    const uint32_t* base_exp,
    const uint32_t* raw_lo,
    const uint32_t* exp4_packed,
    const uint8_t* outlier_exps,
    const int64_t* outlier_meta,
    int B,
    int H_kv,
    int S_kv,
    __nv_bfloat16* kv_out,
    cudaStream_t stream);

void launch_bp3_compress_atomic(
    const __nv_bfloat16* kv,          // [B, H_kv, S_kv, 128]
    int B,
    int H_kv,
    int S_kv,
    uint32_t* base_exp,               // [B, H_kv, num_tiles, 32]
    uint32_t* sign_exp4,              // [num_wt, 2, 32, 4]
    uint32_t* mant7,                  // [num_wt, 2, 7, 32]
    uint8_t* outlier_exps,            // capacity [num_wt * 2048]
    int64_t* outlier_meta,            // [num_wt], (off << 16) | count
    uint64_t* global_cursor,          // [1]
    cudaStream_t stream);

void launch_bp3_decompress_meta(
    const uint32_t* base_exp,
    const uint32_t* sign_exp4,
    const uint32_t* mant7,
    const uint8_t* outlier_exps,
    const int64_t* outlier_meta,
    int B,
    int H_kv,
    int S_kv,
    __nv_bfloat16* kv_out,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// Tensor Core MMA Fused BitPack-4b & BitPack-3b Attention (48 KB SMEM)
// ---------------------------------------------------------------------------
void launch_fused_bp4_fa2_v3_seq(
    const __nv_bfloat16* q,
    const uint32_t* k_base,
    const uint32_t* k_raw_lo,
    const uint32_t* k_exp4,
    const uint8_t* k_out_exps,
    const int64_t* k_out_meta_or_offs,
    const uint32_t* v_base,
    const uint32_t* v_raw_lo,
    const uint32_t* v_exp4,
    const uint8_t* v_out_exps,
    const int64_t* v_out_meta_or_offs,
    bool packed_meta,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    float sm_scale,
    bool causal,
    int num_splits,
    cudaStream_t stream);

void launch_fused_bp4_fa2_v3_ws(
    const __nv_bfloat16* q,
    const uint32_t* k_base,
    const uint32_t* k_raw_lo,
    const uint32_t* k_exp4,
    const uint8_t* k_out_exps,
    const int64_t* k_out_meta_or_offs,
    const uint32_t* v_base,
    const uint32_t* v_raw_lo,
    const uint32_t* v_exp4,
    const uint8_t* v_out_exps,
    const int64_t* v_out_meta_or_offs,
    bool packed_meta,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    float sm_scale,
    bool causal,
    int num_splits,
    cudaStream_t stream);

void launch_fused_bp3_fa2_v3_ws(
    const __nv_bfloat16* q,
    const uint32_t* k_base,
    const uint32_t* k_se4,
    const uint32_t* k_mant7,
    const uint8_t* k_out_exps,
    const int64_t* k_out_meta_or_offs,
    const uint32_t* v_base,
    const uint32_t* v_se4,
    const uint32_t* v_mant7,
    const uint8_t* v_out_exps,
    const int64_t* v_out_meta_or_offs,
    bool packed_meta,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    float sm_scale,
    bool causal,
    int num_splits,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// V5: Byte-Aligned Asymmetric 3-bit SWAR (BP3_HeadBase + PRMT_Dict3b)
// ---------------------------------------------------------------------------
void launch_asym3b_calibrate_headbase(
    const __nv_bfloat16* kv,
    int B,
    int H_kv,
    int S_kv,
    uint32_t* head_base,
    cudaStream_t stream);

void launch_asym3b_calibrate_dict3b(
    const __nv_bfloat16* kv,
    int B,
    int H_kv,
    int S_kv,
    uint32_t* head_dict,
    uint8_t* enc_lut,
    cudaStream_t stream);

void launch_asym3b_compress_atomic(
    const __nv_bfloat16* kv,
    const uint32_t* head_meta,
    const uint8_t* enc_lut,
    int B,
    int H_kv,
    int S_kv,
    bool is_dict,
    uint32_t* raw_lo,
    uint32_t* exp3_packed,
    uint32_t* outlier_oob,
    int64_t* outlier_meta,
    uint64_t* global_cursor,
    cudaStream_t stream);

void launch_asym3b_decompress(
    const uint32_t* head_meta,
    const uint32_t* raw_lo,
    const uint32_t* exp3_packed,
    const uint32_t* outlier_oob,
    const int64_t* outlier_meta,
    int B,
    int H_kv,
    int S_kv,
    bool is_dict,
    __nv_bfloat16* kv_out,
    cudaStream_t stream);

void launch_fused_asym3b_decode_reg(
    const __nv_bfloat16* q,
    const uint32_t* k_head_meta,
    const uint32_t* k_raw_lo,
    const uint32_t* k_exp3,
    const uint32_t* k_out_oob,
    const int64_t* k_out_meta,
    bool k_is_dict,
    const uint32_t* v_head_meta,
    const uint32_t* v_raw_lo,
    const uint32_t* v_exp3,
    const uint32_t* v_out_oob,
    const int64_t* v_out_meta,
    bool v_is_dict,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_kv,
    float sm_scale,
    int num_splits,
    cudaStream_t stream);

}  // namespace zipcake_ans_fa2

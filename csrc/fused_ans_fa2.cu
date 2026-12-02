#include "kernels.h"
#include "ans_common.cuh"

namespace zipcake_ans_fa2 {

// ---------------------------------------------------------------------------
// Helpers for Q tile loading and Consumer Tensor Core MMA + Online Softmax
// ---------------------------------------------------------------------------
__device__ __forceinline__ void load_tile_to_swizzled_smem_cp_async(
    int tid_128,                   // 0..127 (4 warps)
    int tile_idx,
    int S_limit,
    const __nv_bfloat16* __restrict__ head_gmem,  // [S_limit, 128]
    uint16_t* __restrict__ dst_smem_u16           // [64, 128] swizzled
) {
    // 64 rows * 16 chunks of 8 BF16s (16 bytes) = 1024 chunks -> 8 chunks per thread
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = tid_128 + i * 128;
        const int row = idx >> 4;        // 0..63
        const int col8 = idx & 15;       // 0..15
        const int sw_col8 = swizzle_col8(row, col8);
        uint16_t* dst = dst_smem_u16 + (row << 7) + (sw_col8 << 3);

        const int global_row = tile_idx * 64 + row;
        if (global_row < S_limit) {
            const void* src = head_gmem + static_cast<int64_t>(global_row) * FA_HD + (col8 << 3);
            cp_async_16b(dst, src);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__device__ __forceinline__ void compute_qk_and_online_softmax(
    int warp_id,      // 0..3
    int lane,         // 0..31
    int q_tile,
    int kv_tile,
    int S_q,
    int S_kv,
    float sm_scale_log2e,
    bool causal,
    const uint16_t* __restrict__ Q_smem,
    const uint16_t* __restrict__ K_smem,
    float (&o_acc)[16][4],
    float (&m_row)[2],
    float (&l_row)[2],
    uint32_t (&p_regs)[4][4]
) {
    float s[8][4];
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        s[nb][0] = 0.0f;
        s[nb][1] = 0.0f;
        s[nb][2] = 0.0f;
        s[nb][3] = 0.0f;
    }

    const int q_row_base = warp_id * 16;

    // Q @ K^T: D = 128 -> 8 iterations of k_off += 16
    #pragma unroll
    for (int k_off = 0; k_off < FA_HD; k_off += 16) {
        uint32_t qa0, qa1, qa2, qa3;
        const int q_r = q_row_base + (lane & 15);
        const int q_c = k_off + ((lane >> 4) << 3);
        ldmatrix_x4(qa0, qa1, qa2, qa3, Q_smem + swizzle_elem_offset(q_r, q_c));

        #pragma unroll
        for (int nb_pair = 0; nb_pair < 4; ++nb_pair) {
            const int n_base = nb_pair * 16;
            const int k_n = n_base + (((lane >> 4) << 3) | (lane & 7));
            const int k_c = k_off + (((lane >> 3) & 1) << 3);
            uint32_t kb0_0, kb0_1, kb1_0, kb1_1;
            ldmatrix_x4(kb0_0, kb0_1, kb1_0, kb1_1, K_smem + swizzle_elem_offset(k_n, k_c));

            const int nb0 = nb_pair * 2;
            const int nb1 = nb0 + 1;
            mma_m16n8k16_bf16(
                s[nb0][0], s[nb0][1], s[nb0][2], s[nb0][3],
                qa0, qa1, qa2, qa3, kb0_0, kb0_1,
                s[nb0][0], s[nb0][1], s[nb0][2], s[nb0][3]);
            mma_m16n8k16_bf16(
                s[nb1][0], s[nb1][1], s[nb1][2], s[nb1][3],
                qa0, qa1, qa2, qa3, kb1_0, kb1_1,
                s[nb1][0], s[nb1][1], s[nb1][2], s[nb1][3]);
        }
    }

    // Masking & Scaling (in log2 domain)
    const int groupID = lane >> 2;
    const int tid_in_group = lane & 3;
    const int q_pos0 = (S_kv - S_q) + q_tile * 64 + q_row_base + groupID;
    const int q_pos1 = q_pos0 + 8;

    float m_tile0 = -INFINITY;
    float m_tile1 = -INFINITY;

    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        const int kv_col0 = kv_tile * 64 + nb * 8 + 2 * tid_in_group;
        const int kv_col1 = kv_col0 + 1;

        const bool valid_col0 = (kv_col0 < S_kv);
        const bool valid_col1 = (kv_col1 < S_kv);

        const bool mask00 = !valid_col0 || (causal && (kv_col0 > q_pos0));
        const bool mask01 = !valid_col1 || (causal && (kv_col1 > q_pos0));
        const bool mask10 = !valid_col0 || (causal && (kv_col0 > q_pos1));
        const bool mask11 = !valid_col1 || (causal && (kv_col1 > q_pos1));

        s[nb][0] = mask00 ? -INFINITY : (s[nb][0] * sm_scale_log2e);
        s[nb][1] = mask01 ? -INFINITY : (s[nb][1] * sm_scale_log2e);
        s[nb][2] = mask10 ? -INFINITY : (s[nb][2] * sm_scale_log2e);
        s[nb][3] = mask11 ? -INFINITY : (s[nb][3] * sm_scale_log2e);

        m_tile0 = fmaxf(m_tile0, fmaxf(s[nb][0], s[nb][1]));
        m_tile1 = fmaxf(m_tile1, fmaxf(s[nb][2], s[nb][3]));
    }

    // Row max across 4 threads sharing groupID (lanes 4*g + 0..3)
    m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 1));
    m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 2));
    m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 1));
    m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 2));

    const float m_new0 = fmaxf(m_row[0], m_tile0);
    const float m_new1 = fmaxf(m_row[1], m_tile1);

    const float alpha0 = (m_row[0] == -INFINITY || m_new0 == -INFINITY) ? 0.0f : exp2f(m_row[0] - m_new0);
    const float alpha1 = (m_row[1] == -INFINITY || m_new1 == -INFINITY) ? 0.0f : exp2f(m_row[1] - m_new1);

    #pragma unroll
    for (int db = 0; db < 16; ++db) {
        o_acc[db][0] *= alpha0;
        o_acc[db][1] *= alpha0;
        o_acc[db][2] *= alpha1;
        o_acc[db][3] *= alpha1;
    }

    float l_tile0 = 0.0f;
    float l_tile1 = 0.0f;

    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        const int nb0 = kb * 2;
        const int nb1 = nb0 + 1;

        const float p00 = (s[nb0][0] == -INFINITY) ? 0.0f : exp2f(s[nb0][0] - m_new0);
        const float p01 = (s[nb0][1] == -INFINITY) ? 0.0f : exp2f(s[nb0][1] - m_new0);
        const float p02 = (s[nb0][2] == -INFINITY) ? 0.0f : exp2f(s[nb0][2] - m_new1);
        const float p03 = (s[nb0][3] == -INFINITY) ? 0.0f : exp2f(s[nb0][3] - m_new1);

        const float p10 = (s[nb1][0] == -INFINITY) ? 0.0f : exp2f(s[nb1][0] - m_new0);
        const float p11 = (s[nb1][1] == -INFINITY) ? 0.0f : exp2f(s[nb1][1] - m_new0);
        const float p12 = (s[nb1][2] == -INFINITY) ? 0.0f : exp2f(s[nb1][2] - m_new1);
        const float p13 = (s[nb1][3] == -INFINITY) ? 0.0f : exp2f(s[nb1][3] - m_new1);

        l_tile0 += (p00 + p01) + (p10 + p11);
        l_tile1 += (p02 + p03) + (p12 + p13);

        p_regs[kb][0] = pack_f32x2_to_bf16x2(p00, p01);
        p_regs[kb][1] = pack_f32x2_to_bf16x2(p02, p03);
        p_regs[kb][2] = pack_f32x2_to_bf16x2(p10, p11);
        p_regs[kb][3] = pack_f32x2_to_bf16x2(p12, p13);
    }

    l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 1);
    l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 2);
    l_tile1 += __shfl_xor_sync(0xFFFFFFFFu, l_tile1, 1);
    l_tile1 += __shfl_xor_sync(0xFFFFFFFFu, l_tile1, 2);

    l_row[0] = l_row[0] * alpha0 + l_tile0;
    l_row[1] = l_row[1] * alpha1 + l_tile1;
    m_row[0] = m_new0;
    m_row[1] = m_new1;
}

__device__ __forceinline__ void compute_pv(
    int lane,
    const uint16_t* __restrict__ V_smem,
    const uint32_t (&p_regs)[4][4],
    float (&o_acc)[16][4]
) {
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        const int kv_off = kb * 16;
        #pragma unroll
        for (int db_pair = 0; db_pair < 8; ++db_pair) {
            const int d_off = db_pair * 16;
            const int v_r = kv_off + (lane & 15);
            const int v_c = d_off + ((lane >> 4) << 3);

            uint32_t vb0_0, vb0_1, vb1_0, vb1_1;
            ldmatrix_x4_trans(vb0_0, vb0_1, vb1_0, vb1_1, V_smem + swizzle_elem_offset(v_r, v_c));

            const int db0 = db_pair * 2;
            const int db1 = db0 + 1;
            mma_m16n8k16_bf16(
                o_acc[db0][0], o_acc[db0][1], o_acc[db0][2], o_acc[db0][3],
                p_regs[kb][0], p_regs[kb][1], p_regs[kb][2], p_regs[kb][3],
                vb0_0, vb0_1,
                o_acc[db0][0], o_acc[db0][1], o_acc[db0][2], o_acc[db0][3]);
            mma_m16n8k16_bf16(
                o_acc[db1][0], o_acc[db1][1], o_acc[db1][2], o_acc[db1][3],
                p_regs[kb][0], p_regs[kb][1], p_regs[kb][2], p_regs[kb][3],
                vb1_0, vb1_1,
                o_acc[db1][0], o_acc[db1][1], o_acc[db1][2], o_acc[db1][3]);
        }
    }
}

__device__ __forceinline__ void compute_tile_range(
    int q_tile,
    int split_idx,
    int num_splits,
    int S_q,
    int S_kv,
    bool causal,
    int& kv_tile_start,
    int& kv_tile_end
) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    int total_tiles = num_tiles;
    if (causal) {
        int q_end_row = q_tile * FA_BR + FA_BR - 1;
        if (q_end_row >= S_q) q_end_row = S_q - 1;
        const int max_kv_pos = (S_kv - S_q) + q_end_row;
        if (max_kv_pos < 0) {
            total_tiles = 0;
        } else {
            const int max_tile = max_kv_pos / FA_BC + 1;
            if (max_tile < total_tiles) total_tiles = max_tile;
        }
    }
    const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    kv_tile_start = split_idx * tiles_per_split;
    kv_tile_end = kv_tile_start + tiles_per_split;
    if (kv_tile_end > total_tiles) kv_tile_end = total_tiles;
    if (kv_tile_start > kv_tile_end) kv_tile_start = kv_tile_end;
}

__device__ __forceinline__ void write_fa2_output(
    int warp_id,
    int lane,
    int b,
    int h_q,
    int H_q,
    int q_tile,
    int split_idx,
    int num_splits,
    int S_q,
    const float (&o_acc)[16][4],
    const float (&m_row)[2],
    const float (&l_row)[2],
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ out_part,
    float* __restrict__ lse_part
) {
    const int groupID = lane >> 2;
    const int tid_in_group = lane & 3;
    const int row0 = q_tile * FA_BR + warp_id * 16 + groupID;
    const int row1 = row0 + 8;

    const float inv_l0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv_l1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;

    if (num_splits == 1) {
        const int64_t bh_q = static_cast<int64_t>(b) * H_q + h_q;
        __nv_bfloat16* __restrict__ out_head = out + bh_q * S_q * FA_HD;
        #pragma unroll
        for (int db = 0; db < 16; ++db) {
            const int col = db * 8 + 2 * tid_in_group;
            if (row0 < S_q) {
                const uint32_t packed0 = pack_f32x2_to_bf16x2(o_acc[db][0] * inv_l0, o_acc[db][1] * inv_l0);
                *reinterpret_cast<uint32_t*>(out_head + static_cast<int64_t>(row0) * FA_HD + col) = packed0;
            }
            if (row1 < S_q) {
                const uint32_t packed1 = pack_f32x2_to_bf16x2(o_acc[db][2] * inv_l1, o_acc[db][3] * inv_l1);
                *reinterpret_cast<uint32_t*>(out_head + static_cast<int64_t>(row1) * FA_HD + col) = packed1;
            }
        }
    } else {
        const int64_t bhs = (static_cast<int64_t>(b) * H_q + h_q) * num_splits + split_idx;
        float* __restrict__ part_head = out_part + bhs * S_q * FA_HD;
        float* __restrict__ lse_head = lse_part + bhs * S_q;

        #pragma unroll
        for (int db = 0; db < 16; ++db) {
            const int col = db * 8 + 2 * tid_in_group;
            if (row0 < S_q) {
                *reinterpret_cast<float2*>(part_head + static_cast<int64_t>(row0) * FA_HD + col) =
                    make_float2(o_acc[db][0] * inv_l0, o_acc[db][1] * inv_l0);
            }
            if (row1 < S_q) {
                *reinterpret_cast<float2*>(part_head + static_cast<int64_t>(row1) * FA_HD + col) =
                    make_float2(o_acc[db][2] * inv_l1, o_acc[db][3] * inv_l1);
            }
        }

        if (tid_in_group == 0) {
            if (row0 < S_q) {
                lse_head[row0] = (l_row[0] > 0.0f) ? (m_row[0] + log2f(l_row[0])) : -INFINITY;
            }
            if (row1 < S_q) {
                lse_head[row1] = (l_row[1] > 0.0f) ? (m_row[1] + log2f(l_row[1])) : -INFINITY;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel A: Custom Uncompressed FlashAttention-2 (cp.async Double-Buffered SMEM)
// 4 warps = 128 threads, 48 KB dynamic SMEM
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 2) void uncompressed_fa2_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ out_part,
    float* __restrict__ lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    float sm_scale_log2e,
    bool causal,
    int num_splits
) {
    extern __shared__ uint8_t smem_raw[];
    uint16_t* Q_smem = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* KV_smem0 = Q_smem + FA_BR * FA_HD;
    uint16_t* KV_smem1 = KV_smem0 + FA_BC * FA_HD;

    const int q_tile = blockIdx.x;
    const int h_q = blockIdx.y;
    const int b = blockIdx.z / num_splits;
    const int split_idx = blockIdx.z % num_splits;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int kv_tile_start, kv_tile_end;
    compute_tile_range(q_tile, split_idx, num_splits, S_q, S_kv, causal, kv_tile_start, kv_tile_end);
    const int num_iters = kv_tile_end - kv_tile_start;

    float o_acc[16][4];
    #pragma unroll
    for (int db = 0; db < 16; ++db) {
        o_acc[db][0] = 0.0f;
        o_acc[db][1] = 0.0f;
        o_acc[db][2] = 0.0f;
        o_acc[db][3] = 0.0f;
    }
    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};

    if (num_iters <= 0) {
        write_fa2_output(
            warp_id, lane, b, h_q, H_q, q_tile, split_idx, num_splits, S_q,
            o_acc, m_row, l_row, out, out_part, lse_part);
        return;
    }

    const int group_size = H_q / H_kv;
    const int h_kv = h_q / group_size;
    const int64_t bh_q = static_cast<int64_t>(b) * H_q + h_q;
    const int64_t bh_kv = static_cast<int64_t>(b) * H_kv + h_kv;

    const __nv_bfloat16* __restrict__ q_head = q + bh_q * S_q * FA_HD;
    const __nv_bfloat16* __restrict__ k_head = k + bh_kv * S_kv * FA_HD;
    const __nv_bfloat16* __restrict__ v_head = v + bh_kv * S_kv * FA_HD;

    // Prologue: load Q and first K tile
    load_tile_to_swizzled_smem_cp_async(tid, q_tile, S_q, q_head, Q_smem);
    cp_async_commit();
    load_tile_to_swizzled_smem_cp_async(tid, kv_tile_start, S_kv, k_head, KV_smem0);
    cp_async_commit();
    cp_async_wait_group<0>();
    __syncthreads();

    for (int iter = 0; iter < num_iters; ++iter) {
        const int tile = kv_tile_start + iter;

        // Overlap V[tile] load with Q @ K[tile]^T
        load_tile_to_swizzled_smem_cp_async(tid, tile, S_kv, v_head, KV_smem1);
        cp_async_commit();

        uint32_t p_regs[4][4];
        compute_qk_and_online_softmax(
            warp_id, lane, q_tile, tile, S_q, S_kv, sm_scale_log2e, causal,
            Q_smem, KV_smem0, o_acc, m_row, l_row, p_regs);

        __syncthreads();

        if (iter + 1 < num_iters) {
            load_tile_to_swizzled_smem_cp_async(tid, tile + 1, S_kv, k_head, KV_smem0);
            cp_async_commit();
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        compute_pv(lane, KV_smem1, p_regs, o_acc);

        if (iter + 1 < num_iters) {
            cp_async_wait_group<0>();
            __syncthreads();
        }
    }

    write_fa2_output(
        warp_id, lane, b, h_q, H_q, q_tile, split_idx, num_splits, S_q,
        o_acc, m_row, l_row, out, out_part, lse_part);
}

// ---------------------------------------------------------------------------
// Kernel B: Fused ANS + FlashAttention-2 Sequential (v1)
// 4 warps = 128 threads, decode K -> Q@K^T -> decode V -> P@V in SMEM
// ---------------------------------------------------------------------------
template <int PROB_BITS>
__global__ __launch_bounds__(128, 1) void fused_ans_fa2_seq_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint32_t* __restrict__ k_raw_lo,
    const uint16_t* __restrict__ k_ans_blob,
    const int64_t* __restrict__ k_ans_offsets,
    const uint32_t* __restrict__ k_dec_lut,
    const uint32_t* __restrict__ v_raw_lo,
    const uint16_t* __restrict__ v_ans_blob,
    const int64_t* __restrict__ v_ans_offsets,
    const uint32_t* __restrict__ v_dec_lut,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ out_part,
    float* __restrict__ lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    float sm_scale_log2e,
    bool causal,
    int num_splits
) {
    constexpr int PROB_SCALE = 1 << PROB_BITS;
    extern __shared__ uint8_t smem_raw[];
    uint16_t* Q_smem = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* KV_smem0 = Q_smem + FA_BR * FA_HD;
    uint16_t* KV_smem1 = KV_smem0 + FA_BC * FA_HD;
    uint32_t* K_lut_smem = reinterpret_cast<uint32_t*>(KV_smem1 + FA_BC * FA_HD);
    uint32_t* V_lut_smem = K_lut_smem + PROB_SCALE;

    const int q_tile = blockIdx.x;
    const int h_q = blockIdx.y;
    const int b = blockIdx.z / num_splits;
    const int split_idx = blockIdx.z % num_splits;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int kv_tile_start, kv_tile_end;
    compute_tile_range(q_tile, split_idx, num_splits, S_q, S_kv, causal, kv_tile_start, kv_tile_end);
    const int num_iters = kv_tile_end - kv_tile_start;

    float o_acc[16][4];
    #pragma unroll
    for (int db = 0; db < 16; ++db) {
        o_acc[db][0] = 0.0f;
        o_acc[db][1] = 0.0f;
        o_acc[db][2] = 0.0f;
        o_acc[db][3] = 0.0f;
    }
    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};

    if (num_iters <= 0) {
        write_fa2_output(
            warp_id, lane, b, h_q, H_q, q_tile, split_idx, num_splits, S_q,
            o_acc, m_row, l_row, out, out_part, lse_part);
        return;
    }

    const int group_size = H_q / H_kv;
    const int h_kv = h_q / group_size;
    const int64_t bh_q = static_cast<int64_t>(b) * H_q + h_q;
    const int bh_kv = b * H_kv + h_kv;
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;

    const __nv_bfloat16* __restrict__ q_head = q + bh_q * S_q * FA_HD;
    load_tile_to_swizzled_smem_cp_async(tid, q_tile, S_q, q_head, Q_smem);
    cp_async_commit();

    const uint32_t* __restrict__ k_head_lut = k_dec_lut + static_cast<int64_t>(bh_kv) * PROB_SCALE;
    const uint32_t* __restrict__ v_head_lut = v_dec_lut + static_cast<int64_t>(bh_kv) * PROB_SCALE;
    for (int i = tid; i < PROB_SCALE; i += 128) {
        K_lut_smem[i] = __ldg(&k_head_lut[i]);
        V_lut_smem[i] = __ldg(&v_head_lut[i]);
    }
    cp_async_wait_group<0>();
    __syncthreads();

    for (int iter = 0; iter < num_iters; ++iter) {
        const int tile = kv_tile_start + iter;

        decode_warp_tile_to_swizzled_smem<PROB_BITS>(
            warp_id, lane, tile, bh_kv, num_tiles,
            k_raw_lo, k_ans_blob, k_ans_offsets, K_lut_smem, KV_smem0);
        __syncthreads();

        uint32_t p_regs[4][4];
        compute_qk_and_online_softmax(
            warp_id, lane, q_tile, tile, S_q, S_kv, sm_scale_log2e, causal,
            Q_smem, KV_smem0, o_acc, m_row, l_row, p_regs);

        decode_warp_tile_to_swizzled_smem<PROB_BITS>(
            warp_id, lane, tile, bh_kv, num_tiles,
            v_raw_lo, v_ans_blob, v_ans_offsets, V_lut_smem, KV_smem1);
        __syncthreads();

        compute_pv(lane, KV_smem1, p_regs, o_acc);
        if (iter + 1 < num_iters) {
            __syncthreads();
        }
    }

    write_fa2_output(
        warp_id, lane, b, h_q, H_q, q_tile, split_idx, num_splits, S_q,
        o_acc, m_row, l_row, out, out_part, lse_part);
}

// ---------------------------------------------------------------------------
// Kernel C: Fused ANS + FlashAttention-2 Warp-Specialized Ping-Pong (v2)
// 8 warps = 256 threads:
//   Warps 0..3: Consumer (Tensor Core MMA + Online Softmax)
//   Warps 4..7: Producer (Warp-Coalesced rANS Decode into KV_smem[2])
// Named barriers:
//   Bar 1: slot 0 full  (Producer arrives, Consumer syncs)
//   Bar 2: slot 0 empty (Consumer arrives, Producer syncs)
//   Bar 3: slot 1 full  (Producer arrives, Consumer syncs)
//   Bar 4: slot 1 empty (Consumer arrives, Producer syncs)
// ---------------------------------------------------------------------------
template <int PROB_BITS>
__global__ __launch_bounds__(256, 1) void fused_ans_fa2_ws_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint32_t* __restrict__ k_raw_lo,
    const uint16_t* __restrict__ k_ans_blob,
    const int64_t* __restrict__ k_ans_offsets,
    const uint32_t* __restrict__ k_dec_lut,
    const uint32_t* __restrict__ v_raw_lo,
    const uint16_t* __restrict__ v_ans_blob,
    const int64_t* __restrict__ v_ans_offsets,
    const uint32_t* __restrict__ v_dec_lut,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ out_part,
    float* __restrict__ lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    float sm_scale_log2e,
    bool causal,
    int num_splits
) {
    constexpr int PROB_SCALE = 1 << PROB_BITS;
    extern __shared__ uint8_t smem_raw[];
    uint16_t* Q_smem = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* KV_smem0 = Q_smem + FA_BR * FA_HD;
    uint16_t* KV_smem1 = KV_smem0 + FA_BC * FA_HD;
    uint32_t* K_lut_smem = reinterpret_cast<uint32_t*>(KV_smem1 + FA_BC * FA_HD);
    uint32_t* V_lut_smem = K_lut_smem + PROB_SCALE;

    const int q_tile = blockIdx.x;
    const int h_q = blockIdx.y;
    const int b = blockIdx.z / num_splits;
    const int split_idx = blockIdx.z % num_splits;

    const int tid = threadIdx.x;     // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int lane = tid & 31;       // 0..31

    int kv_tile_start, kv_tile_end;
    compute_tile_range(q_tile, split_idx, num_splits, S_q, S_kv, causal, kv_tile_start, kv_tile_end);
    const int num_iters = kv_tile_end - kv_tile_start;

    if (num_iters <= 0) {
        if (warp_id < 4) {
            float o_acc[16][4];
            #pragma unroll
            for (int db = 0; db < 16; ++db) {
                o_acc[db][0] = 0.0f;
                o_acc[db][1] = 0.0f;
                o_acc[db][2] = 0.0f;
                o_acc[db][3] = 0.0f;
            }
            const float m_row[2] = {-INFINITY, -INFINITY};
            const float l_row[2] = {0.0f, 0.0f};
            write_fa2_output(
                warp_id, lane, b, h_q, H_q, q_tile, split_idx, num_splits, S_q,
                o_acc, m_row, l_row, out, out_part, lse_part);
        }
        return;
    }

    const int group_size = H_q / H_kv;
    const int h_kv = h_q / group_size;
    const int64_t bh_q = static_cast<int64_t>(b) * H_q + h_q;
    const int bh_kv = b * H_kv + h_kv;
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;

    // Prologue: Consumer loads Q_smem via cp.async, Producer loads K/V LUTs
    if (warp_id < 4) {
        const __nv_bfloat16* __restrict__ q_head = q + bh_q * S_q * FA_HD;
        load_tile_to_swizzled_smem_cp_async(tid, q_tile, S_q, q_head, Q_smem);
        cp_async_commit();
        cp_async_wait_group<0>();
    } else {
        const int p_tid = tid - 128;  // 0..127
        const uint32_t* __restrict__ k_head_lut = k_dec_lut + static_cast<int64_t>(bh_kv) * PROB_SCALE;
        const uint32_t* __restrict__ v_head_lut = v_dec_lut + static_cast<int64_t>(bh_kv) * PROB_SCALE;
        for (int i = p_tid; i < PROB_SCALE; i += 128) {
            K_lut_smem[i] = __ldg(&k_head_lut[i]);
            V_lut_smem[i] = __ldg(&v_head_lut[i]);
        }
    }
    __syncthreads();

    if (warp_id >= 4) {
        // Producer warps (p_warp = 0..3)
        const int p_warp = warp_id - 4;
        for (int iter = 0; iter < num_iters; ++iter) {
            const int tile = kv_tile_start + iter;

            if (iter > 0) {
                bar_sync<2, 256>();  // wait slot 0 empty
            }
            decode_warp_tile_to_swizzled_smem<PROB_BITS>(
                p_warp, lane, tile, bh_kv, num_tiles,
                k_raw_lo, k_ans_blob, k_ans_offsets, K_lut_smem, KV_smem0);
            bar_arrive<1, 256>();    // signal slot 0 full

            if (iter > 0) {
                bar_sync<4, 256>();  // wait slot 1 empty
            }
            decode_warp_tile_to_swizzled_smem<PROB_BITS>(
                p_warp, lane, tile, bh_kv, num_tiles,
                v_raw_lo, v_ans_blob, v_ans_offsets, V_lut_smem, KV_smem1);
            bar_arrive<3, 256>();    // signal slot 1 full
        }
    } else {
        // Consumer warps (warp_id = 0..3)
        float o_acc[16][4];
        #pragma unroll
        for (int db = 0; db < 16; ++db) {
            o_acc[db][0] = 0.0f;
            o_acc[db][1] = 0.0f;
            o_acc[db][2] = 0.0f;
            o_acc[db][3] = 0.0f;
        }
        float m_row[2] = {-INFINITY, -INFINITY};
        float l_row[2] = {0.0f, 0.0f};

        for (int iter = 0; iter < num_iters; ++iter) {
            const int tile = kv_tile_start + iter;

            bar_sync<1, 256>();  // wait slot 0 full (K[tile])
            uint32_t p_regs[4][4];
            compute_qk_and_online_softmax(
                warp_id, lane, q_tile, tile, S_q, S_kv, sm_scale_log2e, causal,
                Q_smem, KV_smem0, o_acc, m_row, l_row, p_regs);
            if (iter + 1 < num_iters) {
                bar_arrive<2, 256>();  // release slot 0 for K[tile+1]
            }

            bar_sync<3, 256>();  // wait slot 1 full (V[tile])
            compute_pv(lane, KV_smem1, p_regs, o_acc);
            if (iter + 1 < num_iters) {
                bar_arrive<4, 256>();  // release slot 1 for V[tile+1]
            }
        }

        write_fa2_output(
            warp_id, lane, b, h_q, H_q, q_tile, split_idx, num_splits, S_q,
            o_acc, m_row, l_row, out, out_part, lse_part);
    }
}

// ---------------------------------------------------------------------------
// Kernel D: Split-KV Log-Sum-Exp Reduction
// ---------------------------------------------------------------------------
__global__ void flash_attn_splitkv_combine_kernel(
    const float* __restrict__ out_part,  // [B, H_q, num_splits, S_q, 128]
    const float* __restrict__ lse_part,  // [B, H_q, num_splits, S_q] (log2 domain)
    __nv_bfloat16* __restrict__ out,     // [B, H_q, S_q, 128]
    int B,
    int H_q,
    int S_q,
    int num_splits
) {
    const int q_row = blockIdx.x;
    const int h_q = blockIdx.y;
    const int b = blockIdx.z;
    const int d = threadIdx.x;  // 0..127

    if (b >= B || h_q >= H_q || q_row >= S_q || d >= FA_HD) return;

    const int64_t bh = static_cast<int64_t>(b) * H_q + h_q;
    const int64_t split_stride_out = static_cast<int64_t>(S_q) * FA_HD;

    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        const float lse = lse_part[(bh * num_splits + s) * S_q + q_row];
        m_max = fmaxf(m_max, lse);
    }

    float sum_w = 0.0f;
    float acc = 0.0f;
    if (m_max != -INFINITY) {
        for (int s = 0; s < num_splits; ++s) {
            const float lse = lse_part[(bh * num_splits + s) * S_q + q_row];
            if (lse != -INFINITY) {
                const float w = exp2f(lse - m_max);
                const float val = out_part[(bh * num_splits + s) * split_stride_out + static_cast<int64_t>(q_row) * FA_HD + d];
                sum_w += w;
                acc += w * val;
            }
        }
    }

    const float res = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f;
    out[(bh * S_q + q_row) * FA_HD + d] = __float2bfloat16_rn(res);
}

__global__ void flash_attn_online_merge_kernel(
    const float* __restrict__ out_part,  // [B, H_q, num_splits, S_q, 128]
    const float* __restrict__ lse_part,  // [B, H_q, num_splits, S_q] (log2 domain)
    float* __restrict__ out_acc,         // [B, H_q, S_q, 128]
    float* __restrict__ lse_acc,         // [B, H_q, S_q] (log2 domain)
    int B,
    int H_q,
    int S_q,
    int num_splits
) {
    const int q_row = blockIdx.x;
    const int h_q = blockIdx.y;
    const int b = blockIdx.z;
    const int d = threadIdx.x;  // 0..127

    if (b >= B || h_q >= H_q || q_row >= S_q || d >= FA_HD) return;

    const int64_t bh = static_cast<int64_t>(b) * H_q + h_q;
    const int64_t acc_lse_idx = bh * S_q + q_row;
    const int64_t acc_out_idx = acc_lse_idx * FA_HD + d;
    const int64_t split_stride_out = static_cast<int64_t>(S_q) * FA_HD;

    const float acc_lse = lse_acc[acc_lse_idx];
    const float acc_o = out_acc[acc_out_idx];

    float m_max = acc_lse;
    for (int s = 0; s < num_splits; ++s) {
        const float lse_s = lse_part[(bh * num_splits + s) * S_q + q_row];
        m_max = fmaxf(m_max, lse_s);
    }

    if (m_max != -INFINITY) {
        float sum_w = (acc_lse != -INFINITY) ? exp2f(acc_lse - m_max) : 0.0f;
        float num = sum_w * acc_o;
        for (int s = 0; s < num_splits; ++s) {
            const float lse_s = lse_part[(bh * num_splits + s) * S_q + q_row];
            if (lse_s != -INFINITY) {
                const float w = exp2f(lse_s - m_max);
                const float val = out_part[(bh * num_splits + s) * split_stride_out +
                                           static_cast<int64_t>(q_row) * FA_HD + d];
                sum_w += w;
                num += w * val;
            }
        }
        out_acc[acc_out_idx] = (sum_w > 0.0f) ? (num / sum_w) : 0.0f;
        if (d == 0) {
            lse_acc[acc_lse_idx] = (sum_w > 0.0f) ? (m_max + log2f(sum_w)) : -INFINITY;
        }
    }
}

// ---------------------------------------------------------------------------
// Host Dispatchers
// ---------------------------------------------------------------------------
namespace {

void configure_dynamic_smem(const void* kernel_ptr, int smem_bytes) {
    if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            kernel_ptr,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes);
    }
}

void maybe_launch_splitkv_combine(
    const float* out_part,
    const float* lse_part,
    __nv_bfloat16* out,
    int B,
    int H_q,
    int S_q,
    int num_splits,
    cudaStream_t stream) {
    launch_splitkv_combine(out_part, lse_part, out, B, H_q, S_q, num_splits, stream);
}

}  // namespace

void launch_splitkv_combine(
    const float* out_part,
    const float* lse_part,
    __nv_bfloat16* out,
    int B,
    int H_q,
    int S_q,
    int num_splits,
    cudaStream_t stream) {
    if (num_splits > 1) {
        dim3 grid(S_q, H_q, B);
        flash_attn_splitkv_combine_kernel<<<grid, FA_HD, 0, stream>>>(
            out_part, lse_part, out, B, H_q, S_q, num_splits);
    }
}

void launch_online_softmax_merge(
    const float* out_part,
    const float* lse_part,
    float* out_acc,
    float* lse_acc,
    int B,
    int H_q,
    int S_q,
    int num_splits,
    cudaStream_t stream) {
    if (B == 0 || H_q == 0 || S_q == 0 || num_splits <= 0) return;
    dim3 grid(S_q, H_q, B);
    flash_attn_online_merge_kernel<<<grid, FA_HD, 0, stream>>>(
        out_part, lse_part, out_acc, lse_acc, B, H_q, S_q, num_splits);
}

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
    cudaStream_t stream) {
    const int num_q_tiles = (S_q + FA_BR - 1) / FA_BR;
    if (B == 0 || H_q == 0 || num_q_tiles == 0) return;

    const float sm_scale_log2e = sm_scale * LOG2_E;
    const int smem_bytes = (FA_BR * FA_HD + 2 * FA_BC * FA_HD) * sizeof(uint16_t);  // 48 KB
    dim3 grid(num_q_tiles, H_q, B * num_splits);

    uncompressed_fa2_kernel<<<grid, 128, smem_bytes, stream>>>(
        q, k, v, out, out_part, lse_part,
        B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits);
    maybe_launch_splitkv_combine(out_part, lse_part, out, B, H_q, S_q, num_splits, stream);
}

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
    cudaStream_t stream) {
    const int num_q_tiles = (S_q + FA_BR - 1) / FA_BR;
    if (B == 0 || H_q == 0 || num_q_tiles == 0) return;

    const float sm_scale_log2e = sm_scale * LOG2_E;
    const int prob_scale = 1 << prob_bits;
    const int smem_bytes =
        (FA_BR * FA_HD + 2 * FA_BC * FA_HD) * sizeof(uint16_t) +
        2 * prob_scale * sizeof(uint32_t);
    dim3 grid(num_q_tiles, H_q, B * num_splits);

    if (prob_bits == 9) {
        configure_dynamic_smem(reinterpret_cast<const void*>(fused_ans_fa2_seq_kernel<9>), smem_bytes);
        fused_ans_fa2_seq_kernel<9><<<grid, 128, smem_bytes, stream>>>(
            q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut,
            v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut,
            out, out_part, lse_part,
            B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits);
    } else {
        configure_dynamic_smem(reinterpret_cast<const void*>(fused_ans_fa2_seq_kernel<10>), smem_bytes);
        fused_ans_fa2_seq_kernel<10><<<grid, 128, smem_bytes, stream>>>(
            q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut,
            v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut,
            out, out_part, lse_part,
            B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits);
    }
    maybe_launch_splitkv_combine(out_part, lse_part, out, B, H_q, S_q, num_splits, stream);
}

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
    cudaStream_t stream) {
    const int num_q_tiles = (S_q + FA_BR - 1) / FA_BR;
    if (B == 0 || H_q == 0 || num_q_tiles == 0) return;

    const float sm_scale_log2e = sm_scale * LOG2_E;
    const int prob_scale = 1 << prob_bits;
    const int smem_bytes =
        (FA_BR * FA_HD + 2 * FA_BC * FA_HD) * sizeof(uint16_t) +
        2 * prob_scale * sizeof(uint32_t);
    dim3 grid(num_q_tiles, H_q, B * num_splits);

    if (prob_bits == 9) {
        configure_dynamic_smem(reinterpret_cast<const void*>(fused_ans_fa2_ws_kernel<9>), smem_bytes);
        fused_ans_fa2_ws_kernel<9><<<grid, 256, smem_bytes, stream>>>(
            q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut,
            v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut,
            out, out_part, lse_part,
            B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits);
    } else {
        configure_dynamic_smem(reinterpret_cast<const void*>(fused_ans_fa2_ws_kernel<10>), smem_bytes);
        fused_ans_fa2_ws_kernel<10><<<grid, 256, smem_bytes, stream>>>(
            q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut,
            v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut,
            out, out_part, lse_part,
            B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits);
    }
    maybe_launch_splitkv_combine(out_part, lse_part, out, B, H_q, S_q, num_splits, stream);
}

}  // namespace zipcake_ans_fa2

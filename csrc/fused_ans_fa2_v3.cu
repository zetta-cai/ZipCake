#include "kernels.h"
#include "ans_common.cuh"

namespace zipcake_ans_fa2 {

// ---------------------------------------------------------------------------
// GQA-Packed Helpers (G in {1, 2, 4, 8}, B_q = 64 / G)
// ---------------------------------------------------------------------------
template <int G>
__device__ __forceinline__ void load_q_tile_gqa_to_swizzled_smem(
    int tid_128,
    int b,
    int h_kv,
    int H_q,
    int q_tile,
    int S_q,
    const __nv_bfloat16* __restrict__ q,
    uint16_t* __restrict__ dst_smem_u16
) {
    constexpr int B_Q = FA_BR / G;
    const int64_t b_q_base = static_cast<int64_t>(b) * H_q;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = tid_128 + i * 128;
        const int row = idx >> 4;        // 0..63
        const int col8 = idx & 15;       // 0..15
        const int sw_col8 = swizzle_col8(row, col8);
        uint16_t* dst = dst_smem_u16 + (row << 7) + (sw_col8 << 3);

        const int g_local = row / B_Q;
        const int q_row = q_tile * B_Q + (row & (B_Q - 1));
        if (q_row < S_q) {
            const int64_t bh_q = b_q_base + (h_kv * G + g_local);
            const void* src = q + (bh_q * S_q + q_row) * FA_HD + (col8 << 3);
            cp_async_16b(dst, src);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__device__ __forceinline__ void load_kv_tile_to_swizzled_smem_cp_async(
    int tid_128,
    int tile_idx,
    int S_kv,
    const __nv_bfloat16* __restrict__ head_gmem,
    uint16_t* __restrict__ dst_smem_u16
) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = tid_128 + i * 128;
        const int row = idx >> 4;
        const int col8 = idx & 15;
        const int sw_col8 = swizzle_col8(row, col8);
        uint16_t* dst = dst_smem_u16 + (row << 7) + (sw_col8 << 3);

        const int global_row = tile_idx * FA_BC + row;
        if (global_row < S_kv) {
            const void* src = head_gmem + static_cast<int64_t>(global_row) * FA_HD + (col8 << 3);
            cp_async_16b(dst, src);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int G>
__device__ __forceinline__ void compute_tile_range_gqa(
    int q_tile,
    int split_idx,
    int num_splits,
    int S_q,
    int S_kv,
    bool causal,
    int& kv_tile_start,
    int& kv_tile_end
) {
    constexpr int B_Q = FA_BR / G;
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    int total_tiles = num_tiles;
    if (causal) {
        int q_end_row = q_tile * B_Q + B_Q - 1;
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

template <int G>
__device__ __forceinline__ void compute_qk_and_online_softmax_v3(
    int warp_id,
    int lane,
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
    constexpr int B_Q = FA_BR / G;
    float s[8][4];
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        s[nb][0] = 0.0f;
        s[nb][1] = 0.0f;
        s[nb][2] = 0.0f;
        s[nb][3] = 0.0f;
    }

    const int q_row_base = warp_id * 16;

    // #pragma unroll 1 avoids hoisting 8x ldmatrix fragments simultaneously
    #pragma unroll 1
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

    const int groupID = lane >> 2;
    const int tid_in_group = lane & 3;
    const int r0 = q_row_base + groupID;
    const int r1 = r0 + 8;
    const int q_pos0 = (S_kv - S_q) + q_tile * B_Q + (r0 & (B_Q - 1));
    const int q_pos1 = (S_kv - S_q) + q_tile * B_Q + (r1 & (B_Q - 1));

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

__device__ __forceinline__ void compute_pv_v3(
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
            if ((db_pair & 1) == 1) {
                asm volatile("" ::: "memory");
            }
        }
    }
}

template <int G>
__device__ __forceinline__ void write_fa2_output_gqa(
    int warp_id,
    int lane,
    int b,
    int h_kv,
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
    constexpr int B_Q = FA_BR / G;
    const int groupID = lane >> 2;
    const int tid_in_group = lane & 3;
    const int r0 = warp_id * 16 + groupID;
    const int r1 = r0 + 8;

    const int h_q0 = h_kv * G + (r0 / B_Q);
    const int q_row0 = q_tile * B_Q + (r0 & (B_Q - 1));
    const int h_q1 = h_kv * G + (r1 / B_Q);
    const int q_row1 = q_tile * B_Q + (r1 & (B_Q - 1));

    const float inv_l0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv_l1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;

    const int64_t b_q_base = static_cast<int64_t>(b) * H_q;

    if (num_splits == 1) {
        __nv_bfloat16* __restrict__ out0 = out + (b_q_base + h_q0) * S_q * FA_HD;
        __nv_bfloat16* __restrict__ out1 = out + (b_q_base + h_q1) * S_q * FA_HD;

        #pragma unroll
        for (int db = 0; db < 16; ++db) {
            const int col = db * 8 + 2 * tid_in_group;
            if (q_row0 < S_q) {
                const uint32_t packed0 = pack_f32x2_to_bf16x2(o_acc[db][0] * inv_l0, o_acc[db][1] * inv_l0);
                *reinterpret_cast<uint32_t*>(out0 + static_cast<int64_t>(q_row0) * FA_HD + col) = packed0;
            }
            if (q_row1 < S_q) {
                const uint32_t packed1 = pack_f32x2_to_bf16x2(o_acc[db][2] * inv_l1, o_acc[db][3] * inv_l1);
                *reinterpret_cast<uint32_t*>(out1 + static_cast<int64_t>(q_row1) * FA_HD + col) = packed1;
            }
        }
    } else {
        const int64_t bhs0 = (b_q_base + h_q0) * num_splits + split_idx;
        const int64_t bhs1 = (b_q_base + h_q1) * num_splits + split_idx;
        float* __restrict__ part0 = out_part + bhs0 * S_q * FA_HD;
        float* __restrict__ part1 = out_part + bhs1 * S_q * FA_HD;

        #pragma unroll
        for (int db = 0; db < 16; ++db) {
            const int col = db * 8 + 2 * tid_in_group;
            if (q_row0 < S_q) {
                *reinterpret_cast<float2*>(part0 + static_cast<int64_t>(q_row0) * FA_HD + col) =
                    make_float2(o_acc[db][0] * inv_l0, o_acc[db][1] * inv_l0);
            }
            if (q_row1 < S_q) {
                *reinterpret_cast<float2*>(part1 + static_cast<int64_t>(q_row1) * FA_HD + col) =
                    make_float2(o_acc[db][2] * inv_l1, o_acc[db][3] * inv_l1);
            }
        }

        if (tid_in_group == 0) {
            if (q_row0 < S_q) {
                lse_part[bhs0 * S_q + q_row0] = (l_row[0] > 0.0f) ? (m_row[0] + log2f(l_row[0])) : -INFINITY;
            }
            if (q_row1 < S_q) {
                lse_part[bhs1 * S_q + q_row1] = (l_row[1] > 0.0f) ? (m_row[1] + log2f(l_row[1])) : -INFINITY;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel v3-A: Uncompressed GQA-Packed FA2 (4 warps, 48 KB SMEM)
// ---------------------------------------------------------------------------
template <int G>
__global__ __launch_bounds__(128, 3) void uncompressed_fa2_gqa_v3_kernel(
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
    const int h_kv = blockIdx.y;
    const int b = blockIdx.z / num_splits;
    const int split_idx = blockIdx.z % num_splits;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int kv_tile_start, kv_tile_end;
    compute_tile_range_gqa<G>(q_tile, split_idx, num_splits, S_q, S_kv, causal, kv_tile_start, kv_tile_end);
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
        write_fa2_output_gqa<G>(
            warp_id, lane, b, h_kv, H_q, q_tile, split_idx, num_splits, S_q,
            o_acc, m_row, l_row, out, out_part, lse_part);
        return;
    }

    const int64_t bh_kv = static_cast<int64_t>(b) * H_kv + h_kv;
    const __nv_bfloat16* __restrict__ k_head = k + bh_kv * S_kv * FA_HD;
    const __nv_bfloat16* __restrict__ v_head = v + bh_kv * S_kv * FA_HD;

    load_q_tile_gqa_to_swizzled_smem<G>(tid, b, h_kv, H_q, q_tile, S_q, q, Q_smem);
    cp_async_commit();
    load_kv_tile_to_swizzled_smem_cp_async(tid, kv_tile_start, S_kv, k_head, KV_smem0);
    cp_async_commit();
    cp_async_wait_group<0>();
    __syncthreads();

    for (int iter = 0; iter < num_iters; ++iter) {
        const int tile = kv_tile_start + iter;

        load_kv_tile_to_swizzled_smem_cp_async(tid, tile, S_kv, v_head, KV_smem1);
        cp_async_commit();

        uint32_t p_regs[4][4];
        compute_qk_and_online_softmax_v3<G>(
            warp_id, lane, q_tile, tile, S_q, S_kv, sm_scale_log2e, causal,
            Q_smem, KV_smem0, o_acc, m_row, l_row, p_regs);

        __syncthreads();

        if (iter + 1 < num_iters) {
            load_kv_tile_to_swizzled_smem_cp_async(tid, tile + 1, S_kv, k_head, KV_smem0);
            cp_async_commit();
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        compute_pv_v3(lane, KV_smem1, p_regs, o_acc);

        if (iter + 1 < num_iters) {
            cp_async_wait_group<0>();
            __syncthreads();
        }
    }

    write_fa2_output_gqa<G>(
        warp_id, lane, b, h_kv, H_q, q_tile, split_idx, num_splits, S_q,
        o_acc, m_row, l_row, out, out_part, lse_part);
}

// ---------------------------------------------------------------------------
// Kernel v3-B: Fused ANS + FA2 v3 Sequential (GQA-Packed + ILP=2 SMEM-Staged)
// 4 warps = 128 threads, 3 CTAs/SM -> max 168 regs -> 0 spills
// ---------------------------------------------------------------------------
template <int PROB_BITS, int G>
__global__ __launch_bounds__(128, 3) void fused_ans_fa2_v3_seq_kernel(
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
    uint16_t* warp_stream_smem = reinterpret_cast<uint16_t*>(V_lut_smem + PROB_SCALE);

    const int q_tile = blockIdx.x;
    const int h_kv = blockIdx.y;
    const int b = blockIdx.z / num_splits;
    const int split_idx = blockIdx.z % num_splits;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int kv_tile_start, kv_tile_end;
    compute_tile_range_gqa<G>(q_tile, split_idx, num_splits, S_q, S_kv, causal, kv_tile_start, kv_tile_end);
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
        write_fa2_output_gqa<G>(
            warp_id, lane, b, h_kv, H_q, q_tile, split_idx, num_splits, S_q,
            o_acc, m_row, l_row, out, out_part, lse_part);
        return;
    }

    const int bh_kv = b * H_kv + h_kv;
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;

    load_q_tile_gqa_to_swizzled_smem<G>(tid, b, h_kv, H_q, q_tile, S_q, q, Q_smem);
    cp_async_commit();

    const uint32_t* __restrict__ k_head_lut = k_dec_lut + static_cast<int64_t>(bh_kv) * PROB_SCALE;
    const uint32_t* __restrict__ v_head_lut = v_dec_lut + static_cast<int64_t>(bh_kv) * PROB_SCALE;
    for (int i = tid; i < PROB_SCALE; i += 128) {
        K_lut_smem[i] = __ldg(&k_head_lut[i]);
        V_lut_smem[i] = __ldg(&v_head_lut[i]);
    }
    cp_async_wait_group<0>();
    __syncthreads();

    uint16_t* my_stream = warp_stream_smem + warp_id * V3_SMEM_STAGE_WORDS;

    for (int iter = 0; iter < num_iters; ++iter) {
        const int tile = kv_tile_start + iter;

        decode_warp_tile_ilp2_to_swizzled_smem<PROB_BITS>(
            warp_id, lane, tile, bh_kv, num_tiles,
            k_raw_lo, k_ans_blob, k_ans_offsets, K_lut_smem, my_stream, KV_smem0);
        __syncthreads();

        uint32_t p_regs[4][4];
        compute_qk_and_online_softmax_v3<G>(
            warp_id, lane, q_tile, tile, S_q, S_kv, sm_scale_log2e, causal,
            Q_smem, KV_smem0, o_acc, m_row, l_row, p_regs);

        decode_warp_tile_ilp2_to_swizzled_smem<PROB_BITS>(
            warp_id, lane, tile, bh_kv, num_tiles,
            v_raw_lo, v_ans_blob, v_ans_offsets, V_lut_smem, my_stream, KV_smem1);
        __syncthreads();

        compute_pv_v3(lane, KV_smem1, p_regs, o_acc);
        if (iter + 1 < num_iters) {
            __syncthreads();
        }
    }

    write_fa2_output_gqa<G>(
        warp_id, lane, b, h_kv, H_q, q_tile, split_idx, num_splits, S_q,
        o_acc, m_row, l_row, out, out_part, lse_part);
}

// ---------------------------------------------------------------------------
// Kernel v3-C: Fused ANS + FA2 v3 Warp-Specialized Ping-Pong
// 8 warps = 256 threads, target <= 128 regs -> 2 CTAs/SM = 8 Producer warps/SM
// ---------------------------------------------------------------------------
template <int PROB_BITS, int G>
__global__ __launch_bounds__(256, 2) void fused_ans_fa2_v3_ws_kernel(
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
    uint16_t* warp_stream_smem = reinterpret_cast<uint16_t*>(V_lut_smem + PROB_SCALE);

    const int q_tile = blockIdx.x;
    const int h_kv = blockIdx.y;
    const int b = blockIdx.z / num_splits;
    const int split_idx = blockIdx.z % num_splits;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int kv_tile_start, kv_tile_end;
    compute_tile_range_gqa<G>(q_tile, split_idx, num_splits, S_q, S_kv, causal, kv_tile_start, kv_tile_end);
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
            write_fa2_output_gqa<G>(
                warp_id, lane, b, h_kv, H_q, q_tile, split_idx, num_splits, S_q,
                o_acc, m_row, l_row, out, out_part, lse_part);
        }
        return;
    }

    const int bh_kv = b * H_kv + h_kv;
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;

    if (warp_id < 4) {
        load_q_tile_gqa_to_swizzled_smem<G>(tid, b, h_kv, H_q, q_tile, S_q, q, Q_smem);
        cp_async_commit();
        cp_async_wait_group<0>();
    } else {
        const int p_tid = tid - 128;
        const uint32_t* __restrict__ k_head_lut = k_dec_lut + static_cast<int64_t>(bh_kv) * PROB_SCALE;
        const uint32_t* __restrict__ v_head_lut = v_dec_lut + static_cast<int64_t>(bh_kv) * PROB_SCALE;
        for (int i = p_tid; i < PROB_SCALE; i += 128) {
            K_lut_smem[i] = __ldg(&k_head_lut[i]);
            V_lut_smem[i] = __ldg(&v_head_lut[i]);
        }
    }
    __syncthreads();

    if (warp_id >= 4) {
        const int p_warp = warp_id - 4;
        uint16_t* my_stream = warp_stream_smem + p_warp * V3_SMEM_STAGE_WORDS;
        for (int iter = 0; iter < num_iters; ++iter) {
            const int tile = kv_tile_start + iter;

            if (iter > 0) {
                bar_sync<2, 256>();
            }
            decode_warp_tile_ilp2_to_swizzled_smem<PROB_BITS>(
                p_warp, lane, tile, bh_kv, num_tiles,
                k_raw_lo, k_ans_blob, k_ans_offsets, K_lut_smem, my_stream, KV_smem0);
            bar_arrive<1, 256>();

            if (iter > 0) {
                bar_sync<4, 256>();
            }
            decode_warp_tile_ilp2_to_swizzled_smem<PROB_BITS>(
                p_warp, lane, tile, bh_kv, num_tiles,
                v_raw_lo, v_ans_blob, v_ans_offsets, V_lut_smem, my_stream, KV_smem1);
            bar_arrive<3, 256>();
        }
    } else {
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

            bar_sync<1, 256>();
            uint32_t p_regs[4][4];
            compute_qk_and_online_softmax_v3<G>(
                warp_id, lane, q_tile, tile, S_q, S_kv, sm_scale_log2e, causal,
                Q_smem, KV_smem0, o_acc, m_row, l_row, p_regs);
            if (iter + 1 < num_iters) {
                bar_arrive<2, 256>();
            }

            bar_sync<3, 256>();
            compute_pv_v3(lane, KV_smem1, p_regs, o_acc);
            if (iter + 1 < num_iters) {
                bar_arrive<4, 256>();
            }
        }

        write_fa2_output_gqa<G>(
            warp_id, lane, b, h_kv, H_q, q_tile, split_idx, num_splits, S_q,
            o_acc, m_row, l_row, out, out_part, lse_part);
    }
}

// ---------------------------------------------------------------------------
// Kernel v3-D: Tensor Core MMA Fused BitPack-4b & BitPack-3b (48 KB SMEM)
// ---------------------------------------------------------------------------
template <bool PACKED_META>
__device__ __forceinline__ void bp4_decode_warp_tile_to_swizzled_smem(
    int warp_in_group,
    int lane,
    int tile_idx,
    int bh_idx,
    int num_tiles,
    const uint32_t* __restrict__ base_exp,
    const uint32_t* __restrict__ raw_lo,
    const uint32_t* __restrict__ exp4_packed,
    const uint8_t* __restrict__ outlier_exps,
    const int64_t* __restrict__ outlier_offsets_or_meta,
    uint16_t* __restrict__ dst_smem_u16
) {
    const int64_t wt = (static_cast<int64_t>(bh_idx) * num_tiles + tile_idx) * 4 + warp_in_group;
    const uint32_t b_packed = __ldg(&base_exp[(static_cast<int64_t>(bh_idx) * num_tiles + tile_idx) * 32 + lane]);
    const uint8_t b_arr[4] = {
        static_cast<uint8_t>(b_packed & 0xFFu),
        static_cast<uint8_t>((b_packed >> 8) & 0xFFu),
        static_cast<uint8_t>((b_packed >> 16) & 0xFFu),
        static_cast<uint8_t>(b_packed >> 24),
    };

    int64_t out_off;
    int out_cnt;
    if constexpr (PACKED_META) {
        const uint64_t meta = static_cast<uint64_t>(__ldg(&outlier_offsets_or_meta[wt]));
        out_off = static_cast<int64_t>(meta >> 16);
        out_cnt = static_cast<int>(meta & 0xFFFFu);
    } else {
        out_off = __ldg(&outlier_offsets_or_meta[wt]);
        out_cnt = static_cast<int>(__ldg(&outlier_offsets_or_meta[wt + 1]) - out_off);
    }
    const uint8_t* __restrict__ out_stream = outlier_exps + out_off;
    const bool has_out = (out_cnt > 0);
    int out_pos = 0;

    const uint4* __restrict__ src_raw = reinterpret_cast<const uint4*>(raw_lo) + wt * 4 * 32;
    const uint2* __restrict__ src_exp4 = reinterpret_cast<const uint2*>(exp4_packed) + wt * 4 * 32;
    const uint32_t lanemask_lt = (1u << lane) - 1u;
    const int col8 = lane >> 1;
    const int half_offset = (lane & 1) * 4;

    auto run_loop = [&](auto has_out_tag) {
        constexpr bool WITH_OUT = decltype(has_out_tag)::value;
        #pragma unroll 1
        for (int g4 = 0; g4 < 4; ++g4) {
            const uint4 rlo = __ldg(&src_raw[g4 * 32 + lane]);
            const uint2 ep = __ldg(&src_exp4[g4 * 32 + lane]);
            const uint32_t rlo_w[4] = {rlo.x, rlo.y, rlo.z, rlo.w};
            const uint32_t ep_w[2] = {ep.x, ep.y};

            #pragma unroll
            for (int r4 = 0; r4 < 4; ++r4) {
                const uint32_t raw4 = rlo_w[r4];
                const uint16_t nib4 = static_cast<uint16_t>((ep_w[r4 >> 1] >> (16 * (r4 & 1))) & 0xFFFFu);
                uint16_t bf[4];

                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t delta = (nib4 >> (4 * c)) & 0xFu;
                    uint8_t exp_sym = b_arr[c] - static_cast<uint8_t>(delta);
                    if constexpr (WITH_OUT) {
                        const bool is_out = (delta == 15u);
                        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_out);
                        if (mask != 0u) {
                            if (is_out) {
                                exp_sym = __ldg(&out_stream[out_pos + __popc(mask & lanemask_lt)]);
                            }
                            out_pos += __popc(mask);
                        }
                    }
                    bf[c] = bf16_combine_u16(exp_sym, static_cast<uint8_t>((raw4 >> (8 * c)) & 0xFFu));
                }

                const int row = warp_in_group * 16 + g4 * 4 + r4;
                const int sw_col8 = swizzle_col8(row, col8);
                const int smem_idx = (row << 7) + (sw_col8 << 3) + half_offset;
                const uint64_t packed =
                    static_cast<uint64_t>(bf[0]) |
                    (static_cast<uint64_t>(bf[1]) << 16) |
                    (static_cast<uint64_t>(bf[2]) << 32) |
                    (static_cast<uint64_t>(bf[3]) << 48);
                *reinterpret_cast<uint64_t*>(dst_smem_u16 + smem_idx) = packed;
            }
        }
    };

    if (has_out) {
        run_loop(std::true_type{});
    } else {
        run_loop(std::false_type{});
    }
}

template <bool PACKED_META>
__device__ __forceinline__ void bp3_decode_warp_tile_to_swizzled_smem(
    int warp_in_group,
    int lane,
    int tile_idx,
    int bh_idx,
    int num_tiles,
    const uint32_t* __restrict__ base_exp,
    const uint32_t* __restrict__ sign_exp4,
    const uint32_t* __restrict__ mant7,
    const uint8_t* __restrict__ outlier_exps,
    const int64_t* __restrict__ outlier_offsets_or_meta,
    uint16_t* __restrict__ dst_smem_u16
) {
    const int64_t wt = (static_cast<int64_t>(bh_idx) * num_tiles + tile_idx) * 4 + warp_in_group;
    const uint32_t b_packed = __ldg(&base_exp[(static_cast<int64_t>(bh_idx) * num_tiles + tile_idx) * 32 + lane]);
    const uint8_t b_arr[4] = {
        static_cast<uint8_t>(b_packed & 0xFFu),
        static_cast<uint8_t>((b_packed >> 8) & 0xFFu),
        static_cast<uint8_t>((b_packed >> 16) & 0xFFu),
        static_cast<uint8_t>(b_packed >> 24),
    };

    int64_t out_off;
    int out_cnt;
    if constexpr (PACKED_META) {
        const uint64_t meta = static_cast<uint64_t>(__ldg(&outlier_offsets_or_meta[wt]));
        out_off = static_cast<int64_t>(meta >> 16);
        out_cnt = static_cast<int>(meta & 0xFFFFu);
    } else {
        out_off = __ldg(&outlier_offsets_or_meta[wt]);
        out_cnt = static_cast<int>(__ldg(&outlier_offsets_or_meta[wt + 1]) - out_off);
    }
    const uint8_t* __restrict__ out_stream = outlier_exps + out_off;
    const bool has_out = (out_cnt > 0);
    int out_pos = 0;

    const uint4* __restrict__ src_se4 = reinterpret_cast<const uint4*>(sign_exp4) + wt * 2 * 32;
    const uint32_t lanemask_lt = (1u << lane) - 1u;
    const int col8 = lane >> 1;
    const int half_offset = (lane & 1) * 4;

    #pragma unroll 1
    for (int g8 = 0; g8 < 2; ++g8) {
        const uint4 se = __ldg(&src_se4[g8 * 32 + lane]);
        const uint32_t se_w[4] = {se.x, se.y, se.z, se.w};
        uint32_t m_w[7];
        const int64_t m_base = (wt * 2 + g8) * 7 * 32 + lane;
        #pragma unroll
        for (int j = 0; j < 7; ++j) {
            m_w[j] = __ldg(&mant7[m_base + j * 32]);
        }

        #pragma unroll
        for (int r_sub = 0; r_sub < 8; ++r_sub) {
            const uint16_t row_se = static_cast<uint16_t>((se_w[r_sub >> 1] >> (16 * (r_sub & 1))) & 0xFFFFu);
            uint16_t bf[4];

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t nib4 = (row_se >> (4 * c)) & 0xFu;
                const uint32_t sign = nib4 >> 3;
                const uint32_t delta3 = nib4 & 0x7u;
                uint8_t exp_sym = b_arr[c] - static_cast<uint8_t>(delta3);
                if (has_out) {
                    const bool is_out = (delta3 == 7u);
                    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_out);
                    if (mask != 0u) {
                        if (is_out) {
                            exp_sym = __ldg(&out_stream[out_pos + __popc(mask & lanemask_lt)]);
                        }
                        out_pos += __popc(mask);
                    }
                }

                const int k = r_sub * 4 + c;
                const int bit_pos = k * 7;
                const int wi = bit_pos >> 5;
                const int bi = bit_pos & 31;
                uint32_t mant = m_w[wi] >> bi;
                if (bi > 25) {
                    mant |= (m_w[wi + 1] << (32 - bi));
                }
                mant &= 0x7Fu;
                bf[c] = static_cast<uint16_t>((sign << 15) | (static_cast<uint32_t>(exp_sym) << 7) | mant);
            }

            const int row = warp_in_group * 16 + g8 * 8 + r_sub;
            const int sw_col8 = swizzle_col8(row, col8);
            const int smem_idx = (row << 7) + (sw_col8 << 3) + half_offset;
            const uint64_t packed =
                static_cast<uint64_t>(bf[0]) |
                (static_cast<uint64_t>(bf[1]) << 16) |
                (static_cast<uint64_t>(bf[2]) << 32) |
                (static_cast<uint64_t>(bf[3]) << 48);
            *reinterpret_cast<uint64_t*>(dst_smem_u16 + smem_idx) = packed;
        }
    }
}

template <int G, bool PACKED_META>
__global__ __launch_bounds__(128, 3) void fused_bp4_fa2_v3_seq_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint32_t* __restrict__ k_base,
    const uint32_t* __restrict__ k_raw_lo,
    const uint32_t* __restrict__ k_exp4,
    const uint8_t* __restrict__ k_out_exps,
    const int64_t* __restrict__ k_out_offs,
    const uint32_t* __restrict__ v_base,
    const uint32_t* __restrict__ v_raw_lo,
    const uint32_t* __restrict__ v_exp4,
    const uint8_t* __restrict__ v_out_exps,
    const int64_t* __restrict__ v_out_offs,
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
    const int h_kv = blockIdx.y;
    const int b = blockIdx.z / num_splits;
    const int split_idx = blockIdx.z % num_splits;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int kv_tile_start, kv_tile_end;
    compute_tile_range_gqa<G>(q_tile, split_idx, num_splits, S_q, S_kv, causal, kv_tile_start, kv_tile_end);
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
        write_fa2_output_gqa<G>(
            warp_id, lane, b, h_kv, H_q, q_tile, split_idx, num_splits, S_q,
            o_acc, m_row, l_row, out, out_part, lse_part);
        return;
    }

    const int bh_kv = b * H_kv + h_kv;
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;

    load_q_tile_gqa_to_swizzled_smem<G>(tid, b, h_kv, H_q, q_tile, S_q, q, Q_smem);
    cp_async_commit();
    cp_async_wait_group<0>();
    __syncthreads();

    for (int iter = 0; iter < num_iters; ++iter) {
        const int tile = kv_tile_start + iter;

        bp4_decode_warp_tile_to_swizzled_smem<PACKED_META>(
            warp_id, lane, tile, bh_kv, num_tiles,
            k_base, k_raw_lo, k_exp4, k_out_exps, k_out_offs, KV_smem0);
        __syncthreads();

        uint32_t p_regs[4][4];
        compute_qk_and_online_softmax_v3<G>(
            warp_id, lane, q_tile, tile, S_q, S_kv, sm_scale_log2e, causal,
            Q_smem, KV_smem0, o_acc, m_row, l_row, p_regs);

        bp4_decode_warp_tile_to_swizzled_smem<PACKED_META>(
            warp_id, lane, tile, bh_kv, num_tiles,
            v_base, v_raw_lo, v_exp4, v_out_exps, v_out_offs, KV_smem1);
        __syncthreads();

        compute_pv_v3(lane, KV_smem1, p_regs, o_acc);
        if (iter + 1 < num_iters) {
            __syncthreads();
        }
    }

    write_fa2_output_gqa<G>(
        warp_id, lane, b, h_kv, H_q, q_tile, split_idx, num_splits, S_q,
        o_acc, m_row, l_row, out, out_part, lse_part);
}

template <int G, bool IS_BP3, bool PACKED_META>
__global__ __launch_bounds__(256, 1) void fused_bp_fa2_v3_ws_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint32_t* __restrict__ k_base,
    const uint32_t* __restrict__ k_t1,
    const uint32_t* __restrict__ k_t2,
    const uint8_t* __restrict__ k_out_exps,
    const int64_t* __restrict__ k_out_offs,
    const uint32_t* __restrict__ v_base,
    const uint32_t* __restrict__ v_t1,
    const uint32_t* __restrict__ v_t2,
    const uint8_t* __restrict__ v_out_exps,
    const int64_t* __restrict__ v_out_offs,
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
    const int h_kv = blockIdx.y;
    const int b = blockIdx.z / num_splits;
    const int split_idx = blockIdx.z % num_splits;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int kv_tile_start, kv_tile_end;
    compute_tile_range_gqa<G>(q_tile, split_idx, num_splits, S_q, S_kv, causal, kv_tile_start, kv_tile_end);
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
            write_fa2_output_gqa<G>(
                warp_id, lane, b, h_kv, H_q, q_tile, split_idx, num_splits, S_q,
                o_acc, m_row, l_row, out, out_part, lse_part);
        }
        return;
    }

    const int bh_kv = b * H_kv + h_kv;
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;

    if (warp_id < 4) {
        load_q_tile_gqa_to_swizzled_smem<G>(tid, b, h_kv, H_q, q_tile, S_q, q, Q_smem);
        cp_async_commit();
        cp_async_wait_group<0>();
    }
    __syncthreads();

    if (warp_id >= 4) {
        const int p_warp = warp_id - 4;
        for (int iter = 0; iter < num_iters; ++iter) {
            const int tile = kv_tile_start + iter;

            if (iter > 0) {
                bar_sync<2, 256>();
            }
            if constexpr (IS_BP3) {
                bp3_decode_warp_tile_to_swizzled_smem<PACKED_META>(
                    p_warp, lane, tile, bh_kv, num_tiles,
                    k_base, k_t1, k_t2, k_out_exps, k_out_offs, KV_smem0);
            } else {
                bp4_decode_warp_tile_to_swizzled_smem<PACKED_META>(
                    p_warp, lane, tile, bh_kv, num_tiles,
                    k_base, k_t1, k_t2, k_out_exps, k_out_offs, KV_smem0);
            }
            bar_arrive<1, 256>();

            if (iter > 0) {
                bar_sync<4, 256>();
            }
            if constexpr (IS_BP3) {
                bp3_decode_warp_tile_to_swizzled_smem<PACKED_META>(
                    p_warp, lane, tile, bh_kv, num_tiles,
                    v_base, v_t1, v_t2, v_out_exps, v_out_offs, KV_smem1);
            } else {
                bp4_decode_warp_tile_to_swizzled_smem<PACKED_META>(
                    p_warp, lane, tile, bh_kv, num_tiles,
                    v_base, v_t1, v_t2, v_out_exps, v_out_offs, KV_smem1);
            }
            bar_arrive<3, 256>();
        }
    } else {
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

            bar_sync<1, 256>();
            uint32_t p_regs[4][4];
            compute_qk_and_online_softmax_v3<G>(
                warp_id, lane, q_tile, tile, S_q, S_kv, sm_scale_log2e, causal,
                Q_smem, KV_smem0, o_acc, m_row, l_row, p_regs);
            if (iter + 1 < num_iters) {
                bar_arrive<2, 256>();
            }

            bar_sync<3, 256>();
            compute_pv_v3(lane, KV_smem1, p_regs, o_acc);
            if (iter + 1 < num_iters) {
                bar_arrive<4, 256>();
            }
        }

        write_fa2_output_gqa<G>(
            warp_id, lane, b, h_kv, H_q, q_tile, split_idx, num_splits, S_q,
            o_acc, m_row, l_row, out, out_part, lse_part);
    }
}

// ---------------------------------------------------------------------------
// Host Dispatchers
// ---------------------------------------------------------------------------
namespace {

inline void configure_dynamic_smem_v3(const void* kernel_ptr, int smem_bytes) {
    if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            kernel_ptr,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes);
    }
}

template <int G>
void dispatch_uncompressed_v3_g(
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
    float sm_scale_log2e,
    bool causal,
    int num_splits,
    cudaStream_t stream) {
    constexpr int B_Q = FA_BR / G;
    const int num_q_tiles = (S_q + B_Q - 1) / B_Q;
    const int smem_bytes = (FA_BR * FA_HD + 2 * FA_BC * FA_HD) * sizeof(uint16_t);
    dim3 grid(num_q_tiles, H_kv, B * num_splits);
    uncompressed_fa2_gqa_v3_kernel<G><<<grid, 128, smem_bytes, stream>>>(
        q, k, v, out, out_part, lse_part,
        B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits);
}

template <int PROB_BITS, int G>
void dispatch_fused_v3_seq_pg(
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
    float sm_scale_log2e,
    bool causal,
    int num_splits,
    cudaStream_t stream) {
    constexpr int B_Q = FA_BR / G;
    constexpr int PROB_SCALE = 1 << PROB_BITS;
    const int num_q_tiles = (S_q + B_Q - 1) / B_Q;
    const int smem_bytes =
        (FA_BR * FA_HD + 2 * FA_BC * FA_HD + 4 * V3_SMEM_STAGE_WORDS) * sizeof(uint16_t) +
        2 * PROB_SCALE * sizeof(uint32_t);
    dim3 grid(num_q_tiles, H_kv, B * num_splits);
    configure_dynamic_smem_v3(
        reinterpret_cast<const void*>(fused_ans_fa2_v3_seq_kernel<PROB_BITS, G>), smem_bytes);
    fused_ans_fa2_v3_seq_kernel<PROB_BITS, G><<<grid, 128, smem_bytes, stream>>>(
        q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut,
        v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut,
        out, out_part, lse_part,
        B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits);
}

template <int PROB_BITS, int G>
void dispatch_fused_v3_ws_pg(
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
    float sm_scale_log2e,
    bool causal,
    int num_splits,
    cudaStream_t stream) {
    constexpr int B_Q = FA_BR / G;
    constexpr int PROB_SCALE = 1 << PROB_BITS;
    const int num_q_tiles = (S_q + B_Q - 1) / B_Q;
    const int smem_bytes =
        (FA_BR * FA_HD + 2 * FA_BC * FA_HD + 4 * V3_SMEM_STAGE_WORDS) * sizeof(uint16_t) +
        2 * PROB_SCALE * sizeof(uint32_t);
    dim3 grid(num_q_tiles, H_kv, B * num_splits);
    configure_dynamic_smem_v3(
        reinterpret_cast<const void*>(fused_ans_fa2_v3_ws_kernel<PROB_BITS, G>), smem_bytes);
    fused_ans_fa2_v3_ws_kernel<PROB_BITS, G><<<grid, 256, smem_bytes, stream>>>(
        q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut,
        v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut,
        out, out_part, lse_part,
        B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits);
}

template <bool RUN_COMBINE>
void launch_uncompressed_fa2_gqa_v3_impl(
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
    if (B == 0 || H_q == 0 || H_kv == 0 || S_q == 0) return;
    const float sm_scale_log2e = sm_scale * LOG2_E;
    const int G = H_q / H_kv;
    if (G == 1) {
        dispatch_uncompressed_v3_g<1>(q, k, v, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
    } else if (G == 2) {
        dispatch_uncompressed_v3_g<2>(q, k, v, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
    } else if (G == 4) {
        dispatch_uncompressed_v3_g<4>(q, k, v, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
    } else if (G == 8) {
        dispatch_uncompressed_v3_g<8>(q, k, v, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
    }
    if constexpr (RUN_COMBINE) {
        launch_splitkv_combine(out_part, lse_part, out, B, H_q, S_q, num_splits, stream);
    }
}

template <bool RUN_COMBINE>
void launch_fused_ans_fa2_v3_ws_impl(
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
    if (B == 0 || H_q == 0 || H_kv == 0 || S_q == 0) return;
    const float sm_scale_log2e = sm_scale * LOG2_E;
    const int G = H_q / H_kv;
    if (prob_bits == 9) {
        if (G == 1) dispatch_fused_v3_ws_pg<9, 1>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 2) dispatch_fused_v3_ws_pg<9, 2>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 4) dispatch_fused_v3_ws_pg<9, 4>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 8) dispatch_fused_v3_ws_pg<9, 8>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
    } else {
        if (G == 1) dispatch_fused_v3_ws_pg<10, 1>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 2) dispatch_fused_v3_ws_pg<10, 2>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 4) dispatch_fused_v3_ws_pg<10, 4>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 8) dispatch_fused_v3_ws_pg<10, 8>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
    }
    if constexpr (RUN_COMBINE) {
        launch_splitkv_combine(out_part, lse_part, out, B, H_q, S_q, num_splits, stream);
    }
}

template <int G, bool PACKED_META>
void dispatch_bp4_v3_seq_g(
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
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    float sm_scale_log2e,
    bool causal,
    int num_splits,
    cudaStream_t stream) {
    constexpr int B_Q = FA_BR / G;
    const int num_q_tiles = (S_q + B_Q - 1) / B_Q;
    const int smem_bytes = (FA_BR * FA_HD + 2 * FA_BC * FA_HD) * sizeof(uint16_t);
    dim3 grid(num_q_tiles, H_kv, B * num_splits);
    fused_bp4_fa2_v3_seq_kernel<G, PACKED_META><<<grid, 128, smem_bytes, stream>>>(
        q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_offs,
        v_base, v_raw_lo, v_exp4, v_out_exps, v_out_offs,
        out, out_part, lse_part,
        B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits);
}

template <int G, bool IS_BP3, bool PACKED_META>
void dispatch_bp_v3_ws_g(
    const __nv_bfloat16* q,
    const uint32_t* k_base,
    const uint32_t* k_t1,
    const uint32_t* k_t2,
    const uint8_t* k_out_exps,
    const int64_t* k_out_offs,
    const uint32_t* v_base,
    const uint32_t* v_t1,
    const uint32_t* v_t2,
    const uint8_t* v_out_exps,
    const int64_t* v_out_offs,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_q,
    int S_kv,
    float sm_scale_log2e,
    bool causal,
    int num_splits,
    cudaStream_t stream) {
    constexpr int B_Q = FA_BR / G;
    const int num_q_tiles = (S_q + B_Q - 1) / B_Q;
    const int smem_bytes = (FA_BR * FA_HD + 2 * FA_BC * FA_HD) * sizeof(uint16_t);
    dim3 grid(num_q_tiles, H_kv, B * num_splits);
    fused_bp_fa2_v3_ws_kernel<G, IS_BP3, PACKED_META><<<grid, 256, smem_bytes, stream>>>(
        q, k_base, k_t1, k_t2, k_out_exps, k_out_offs,
        v_base, v_t1, v_t2, v_out_exps, v_out_offs,
        out, out_part, lse_part,
        B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits);
}

}  // namespace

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
    cudaStream_t stream) {
    launch_uncompressed_fa2_gqa_v3_impl<true>(
        q, k, v, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale, causal, num_splits, stream);
}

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
    cudaStream_t stream) {
    launch_uncompressed_fa2_gqa_v3_impl<false>(
        q, k, v, nullptr, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale, causal, num_splits, stream);
}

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
    cudaStream_t stream) {
    if (B == 0 || H_q == 0 || H_kv == 0 || S_q == 0) return;
    const float sm_scale_log2e = sm_scale * LOG2_E;
    const int G = H_q / H_kv;
    if (prob_bits == 9) {
        if (G == 1) dispatch_fused_v3_seq_pg<9, 1>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 2) dispatch_fused_v3_seq_pg<9, 2>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 4) dispatch_fused_v3_seq_pg<9, 4>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 8) dispatch_fused_v3_seq_pg<9, 8>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
    } else {
        if (G == 1) dispatch_fused_v3_seq_pg<10, 1>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 2) dispatch_fused_v3_seq_pg<10, 2>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 4) dispatch_fused_v3_seq_pg<10, 4>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 8) dispatch_fused_v3_seq_pg<10, 8>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
    }
    launch_splitkv_combine(out_part, lse_part, out, B, H_q, S_q, num_splits, stream);
}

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
    cudaStream_t stream) {
    launch_fused_ans_fa2_v3_ws_impl<true>(
        q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut,
        v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut,
        out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, prob_bits, sm_scale, causal, num_splits, stream);
}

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
    cudaStream_t stream) {
    launch_fused_ans_fa2_v3_ws_impl<false>(
        q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut,
        v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut,
        nullptr, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, prob_bits, sm_scale, causal, num_splits, stream);
}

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
    cudaStream_t stream) {
    if (B == 0 || H_q == 0 || H_kv == 0 || S_q == 0) return;
    const float sm_scale_log2e = sm_scale * LOG2_E;
    const int G = H_q / H_kv;
    if (packed_meta) {
        if (G == 1) dispatch_bp4_v3_seq_g<1, true>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_meta_or_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 2) dispatch_bp4_v3_seq_g<2, true>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_meta_or_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 4) dispatch_bp4_v3_seq_g<4, true>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_meta_or_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 8) dispatch_bp4_v3_seq_g<8, true>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_meta_or_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
    } else {
        if (G == 1) dispatch_bp4_v3_seq_g<1, false>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_meta_or_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 2) dispatch_bp4_v3_seq_g<2, false>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_meta_or_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 4) dispatch_bp4_v3_seq_g<4, false>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_meta_or_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 8) dispatch_bp4_v3_seq_g<8, false>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_meta_or_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
    }
    launch_splitkv_combine(out_part, lse_part, out, B, H_q, S_q, num_splits, stream);
}

template <bool IS_BP3>
void launch_fused_bp_fa2_v3_ws_impl(
    const __nv_bfloat16* q,
    const uint32_t* k_base,
    const uint32_t* k_t1,
    const uint32_t* k_t2,
    const uint8_t* k_out_exps,
    const int64_t* k_out_meta_or_offs,
    const uint32_t* v_base,
    const uint32_t* v_t1,
    const uint32_t* v_t2,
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
    cudaStream_t stream) {
    if (B == 0 || H_q == 0 || H_kv == 0 || S_q == 0) return;
    const float sm_scale_log2e = sm_scale * LOG2_E;
    const int G = H_q / H_kv;
    if (packed_meta) {
        if (G == 1) dispatch_bp_v3_ws_g<1, IS_BP3, true>(q, k_base, k_t1, k_t2, k_out_exps, k_out_meta_or_offs, v_base, v_t1, v_t2, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 2) dispatch_bp_v3_ws_g<2, IS_BP3, true>(q, k_base, k_t1, k_t2, k_out_exps, k_out_meta_or_offs, v_base, v_t1, v_t2, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 4) dispatch_bp_v3_ws_g<4, IS_BP3, true>(q, k_base, k_t1, k_t2, k_out_exps, k_out_meta_or_offs, v_base, v_t1, v_t2, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 8) dispatch_bp_v3_ws_g<8, IS_BP3, true>(q, k_base, k_t1, k_t2, k_out_exps, k_out_meta_or_offs, v_base, v_t1, v_t2, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
    } else {
        if (G == 1) dispatch_bp_v3_ws_g<1, IS_BP3, false>(q, k_base, k_t1, k_t2, k_out_exps, k_out_meta_or_offs, v_base, v_t1, v_t2, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 2) dispatch_bp_v3_ws_g<2, IS_BP3, false>(q, k_base, k_t1, k_t2, k_out_exps, k_out_meta_or_offs, v_base, v_t1, v_t2, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 4) dispatch_bp_v3_ws_g<4, IS_BP3, false>(q, k_base, k_t1, k_t2, k_out_exps, k_out_meta_or_offs, v_base, v_t1, v_t2, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
        else if (G == 8) dispatch_bp_v3_ws_g<8, IS_BP3, false>(q, k_base, k_t1, k_t2, k_out_exps, k_out_meta_or_offs, v_base, v_t1, v_t2, v_out_exps, v_out_meta_or_offs, out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale_log2e, causal, num_splits, stream);
    }
    launch_splitkv_combine(out_part, lse_part, out, B, H_q, S_q, num_splits, stream);
}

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
    cudaStream_t stream) {
    launch_fused_bp_fa2_v3_ws_impl<false>(
        q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_meta_or_offs,
        v_base, v_raw_lo, v_exp4, v_out_exps, v_out_meta_or_offs, packed_meta,
        out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale, causal, num_splits, stream);
}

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
    cudaStream_t stream) {
    launch_fused_bp_fa2_v3_ws_impl<true>(
        q, k_base, k_se4, k_mant7, k_out_exps, k_out_meta_or_offs,
        v_base, v_se4, v_mant7, v_out_exps, v_out_meta_or_offs, packed_meta,
        out, out_part, lse_part, B, H_q, H_kv, S_q, S_kv, sm_scale, causal, num_splits, stream);
}

}  // namespace zipcake_ans_fa2

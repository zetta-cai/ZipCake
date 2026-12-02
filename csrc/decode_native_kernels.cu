#include "kernels.h"
#include "ans_common.cuh"

namespace zipcake_ans_fa2 {

namespace {

// ---------------------------------------------------------------------------
// Decode-Native Register-Streamed Attention Shared Primitives (S_q = 1, D = 128)
// Every thread lane in [0..31] owns 4 contiguous dimensions: lane*4 .. lane*4+3
// ---------------------------------------------------------------------------
template <int G>
__device__ __forceinline__ void load_q_regs(
    const __nv_bfloat16* __restrict__ q,
    int b,
    int h_kv,
    int H_q,
    int lane,
    uint32_t (&q_bf2)[G][2]
) {
    const int64_t q_base = (static_cast<int64_t>(b) * H_q + h_kv * G) * FA_HD + lane * 4;
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const uint64_t q64 = __ldg(reinterpret_cast<const uint64_t*>(q + q_base + static_cast<int64_t>(g) * FA_HD));
        q_bf2[g][0] = static_cast<uint32_t>(q64 & 0xFFFFFFFFu);
        q_bf2[g][1] = static_cast<uint32_t>(q64 >> 32);
    }
}

__device__ __forceinline__ float dot_packed_bf16x2_pair(
    uint32_t a0,
    uint32_t a1,
    uint32_t b0,
    uint32_t b1
) {
    const float2 fa0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0));
    const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0));
    const float2 fa1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1));
    const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1));
    return fmaf(fa0.x, fb0.x, fmaf(fa0.y, fb0.y, fmaf(fa1.x, fb1.x, fa1.y * fb1.y)));
}

template <int G>
__device__ __forceinline__ void dot_q_k_row(
    const uint32_t (&q_bf2)[G][2],
    uint32_t k01,
    uint32_t k23,
    float sm_scale_log2e,
    bool valid_row,
    int w,
    int r_local,
    int lane,
    float (*smem_scores)[G][16],
    float (&m_tile)[G]
) {
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        float d = dot_packed_bf16x2_pair(q_bf2[g][0], q_bf2[g][1], k01, k23);
        d += __shfl_xor_sync(0xFFFFFFFFu, d, 16);
        d += __shfl_xor_sync(0xFFFFFFFFu, d, 8);
        d += __shfl_xor_sync(0xFFFFFFFFu, d, 4);
        d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
        d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
        if (lane == 0) {
            const float s = valid_row ? (d * sm_scale_log2e) : -INFINITY;
            smem_scores[w][g][r_local] = s;
            m_tile[g] = fmaxf(m_tile[g], s);
        }
    }
}

template <int G>
__device__ __forceinline__ void update_softmax_16(
    int w,
    int lane,
    float (*smem_scores)[G][16],
    float (&m_tile)[G],
    float (&m_w)[G],
    float (&l_w)[G],
    float (&o_acc)[G][4]
) {
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float mt = __shfl_sync(0xFFFFFFFFu, m_tile[g], 0);
        const float m_new = fmaxf(m_w[g], mt);
        const float alpha = (m_w[g] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2f(m_w[g] - m_new);

        o_acc[g][0] *= alpha;
        o_acc[g][1] *= alpha;
        o_acc[g][2] *= alpha;
        o_acc[g][3] *= alpha;

        float p = 0.0f;
        if (lane < 16) {
            const float s = smem_scores[w][g][lane];
            p = (s == -INFINITY) ? 0.0f : exp2f(s - m_new);
            smem_scores[w][g][lane] = p;
        }
        float p_sum = p;
        p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, 8);
        p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, 4);
        p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, 2);
        p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, 1);
        const float l_tile = __shfl_sync(0xFFFFFFFFu, p_sum, 0);

        l_w[g] = l_w[g] * alpha + l_tile;
        m_w[g] = m_new;
    }
    __syncwarp();
}

template <int G>
__device__ __forceinline__ void accum_pv_row(
    uint32_t v01,
    uint32_t v23,
    int w,
    int r_local,
    const float (*smem_scores)[G][16],
    float (&o_acc)[G][4]
) {
    const float2 fv0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v01));
    const float2 fv1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v23));
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float p = smem_scores[w][g][r_local];
        o_acc[g][0] = fmaf(p, fv0.x, o_acc[g][0]);
        o_acc[g][1] = fmaf(p, fv0.y, o_acc[g][1]);
        o_acc[g][2] = fmaf(p, fv1.x, o_acc[g][2]);
        o_acc[g][3] = fmaf(p, fv1.y, o_acc[g][3]);
    }
}

template <int G>
__device__ __forceinline__ void load_q_f32_scaled(
    const __nv_bfloat16* __restrict__ q,
    int b,
    int h_q_base,
    int H_q,
    int lane,
    float scale,
    float (&q_f)[G][4]
) {
    const int64_t q_base = (static_cast<int64_t>(b) * H_q + h_q_base) * FA_HD + lane * 4;
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const uint64_t q64 = __ldg(reinterpret_cast<const uint64_t*>(q + q_base + static_cast<int64_t>(g) * FA_HD));
        const uint32_t w01 = static_cast<uint32_t>(q64 & 0xFFFFFFFFu);
        const uint32_t w23 = static_cast<uint32_t>(q64 >> 32);
        q_f[g][0] = __uint_as_float(w01 << 16) * scale;
        q_f[g][1] = __uint_as_float(w01 & 0xFFFF0000u) * scale;
        q_f[g][2] = __uint_as_float(w23 << 16) * scale;
        q_f[g][3] = __uint_as_float(w23 & 0xFFFF0000u) * scale;
    }
}

__device__ __forceinline__ void bp4_swar_row_to_bf16x2(
    uint32_t b_packed,
    uint32_t raw4,
    uint16_t nib4,
    uint32_t& bf01,
    uint32_t& bf23
) {
    const uint32_t d_u32 =
        (static_cast<uint32_t>(nib4) & 0x000Fu) |
        ((static_cast<uint32_t>(nib4) & 0x00F0u) << 4) |
        ((static_cast<uint32_t>(nib4) & 0x0F00u) << 8) |
        ((static_cast<uint32_t>(nib4) & 0xF000u) << 12);
    const uint32_t exp4 = b_packed - d_u32;
    const uint32_t r01 = __byte_perm(raw4, exp4, 0x5140u);
    const uint32_t r23 = __byte_perm(raw4, exp4, 0x7362u);
    bf01 = ((r01 >> 1) & 0x7FFF7FFFu) | ((r01 & 0x00010001u) << 15);
    bf23 = ((r23 >> 1) & 0x7FFF7FFFu) | ((r23 & 0x00010001u) << 15);
}

__device__ __forceinline__ void bp4_decode_row_with_outliers(
    const uint8_t (&b_arr)[4],
    uint32_t raw4,
    uint16_t nib4,
    uint32_t lanemask_lt,
    const uint8_t* __restrict__ out_stream,
    int& out_pos,
    uint32_t& bf01,
    uint32_t& bf23
) {
    uint16_t bf[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t delta = (nib4 >> (4 * c)) & 0xFu;
        uint8_t exp_sym = b_arr[c] - static_cast<uint8_t>(delta);
        const bool is_out = (delta == 15u);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_out);
        if (mask != 0u) {
            if (is_out) {
                exp_sym = __ldg(&out_stream[out_pos + __popc(mask & lanemask_lt)]);
            }
            out_pos += __popc(mask);
        }
        bf[c] = bf16_combine_u16(exp_sym, static_cast<uint8_t>((raw4 >> (8 * c)) & 0xFFu));
    }
    bf01 = static_cast<uint32_t>(bf[0]) | (static_cast<uint32_t>(bf[1]) << 16);
    bf23 = static_cast<uint32_t>(bf[2]) | (static_cast<uint32_t>(bf[3]) << 16);
}

template <int G, int BATCH>
__device__ __forceinline__ void batch_reduce_qk_scores(
    int w,
    int lane,
    int tile_row_base,
    int r_local_base,
    int S_kv,
    float (&d)[BATCH][G],
    float (*smem_scores)[G][16],
    float (&m_tile)[G]
) {
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) {
        #pragma unroll
        for (int rb = 0; rb < BATCH; ++rb) {
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                d[rb][g] += __shfl_xor_sync(0xFFFFFFFFu, d[rb][g], sh);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int rb = 0; rb < BATCH; ++rb) {
            const bool valid = (tile_row_base + rb) < S_kv;
            const int r_local = r_local_base + rb;
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const float s = valid ? d[rb][g] : -INFINITY;
                smem_scores[w][g][r_local] = s;
                m_tile[g] = fmaxf(m_tile[g], s);
            }
        }
    }
}

template <int G>
__device__ __forceinline__ void accum_pv_row_f32(
    uint32_t v01,
    uint32_t v23,
    int w,
    int r_local,
    const float (*smem_scores)[G][16],
    float (&o_acc)[G][4]
) {
    const float f0 = __uint_as_float(v01 << 16);
    const float f1 = __uint_as_float(v01 & 0xFFFF0000u);
    const float f2 = __uint_as_float(v23 << 16);
    const float f3 = __uint_as_float(v23 & 0xFFFF0000u);
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float p = smem_scores[w][g][r_local];
        o_acc[g][0] = fmaf(p, f0, o_acc[g][0]);
        o_acc[g][1] = fmaf(p, f1, o_acc[g][1]);
        o_acc[g][2] = fmaf(p, f2, o_acc[g][2]);
        o_acc[g][3] = fmaf(p, f3, o_acc[g][3]);
    }
}

template <int G>
struct DecodeEpilogueSmem {
    float o[4][G][FA_HD];
    float lse[4][G];
};

template <int G>
__device__ __forceinline__ void reduce_warps_and_write(
    int w,
    int lane,
    int b,
    int h_q_base,
    int H_q,
    int split_idx,
    int num_splits,
    const float (&o_acc)[G][4],
    const float (&m_w)[G],
    const float (&l_w)[G],
    DecodeEpilogueSmem<G>& ep,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ out_part,
    float* __restrict__ lse_part
) {
    __syncthreads();
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float inv_l = (l_w[g] > 0.0f) ? (1.0f / l_w[g]) : 0.0f;
        ep.o[w][g][lane * 4 + 0] = o_acc[g][0] * inv_l;
        ep.o[w][g][lane * 4 + 1] = o_acc[g][1] * inv_l;
        ep.o[w][g][lane * 4 + 2] = o_acc[g][2] * inv_l;
        ep.o[w][g][lane * 4 + 3] = o_acc[g][3] * inv_l;
        if (lane == 0) {
            ep.lse[w][g] = (l_w[g] > 0.0f) ? (m_w[g] + log2f(l_w[g])) : -INFINITY;
        }
    }
    __syncthreads();

    const int d = threadIdx.x;  // 0..127
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float lse0 = ep.lse[0][g];
        const float lse1 = ep.lse[1][g];
        const float lse2 = ep.lse[2][g];
        const float lse3 = ep.lse[3][g];
        const float m_max = fmaxf(fmaxf(lse0, lse1), fmaxf(lse2, lse3));

        float res = 0.0f;
        float lse_cta = -INFINITY;
        if (m_max != -INFINITY) {
            const float w0 = (lse0 != -INFINITY) ? exp2f(lse0 - m_max) : 0.0f;
            const float w1 = (lse1 != -INFINITY) ? exp2f(lse1 - m_max) : 0.0f;
            const float w2 = (lse2 != -INFINITY) ? exp2f(lse2 - m_max) : 0.0f;
            const float w3 = (lse3 != -INFINITY) ? exp2f(lse3 - m_max) : 0.0f;
            const float sum_w = (w0 + w1) + (w2 + w3);
            if (sum_w > 0.0f) {
                const float num =
                    w0 * ep.o[0][g][d] +
                    w1 * ep.o[1][g][d] +
                    w2 * ep.o[2][g][d] +
                    w3 * ep.o[3][g][d];
                res = num / sum_w;
                lse_cta = m_max + log2f(sum_w);
            }
        }

        const int64_t bh_q = static_cast<int64_t>(b) * H_q + h_q_base + g;
        if (num_splits == 1) {
            out[bh_q * FA_HD + d] = __float2bfloat16_rn(res);
        } else {
            const int64_t idx = bh_q * num_splits + split_idx;
            out_part[idx * FA_HD + d] = res;
            if (d == 0) {
                lse_part[idx] = lse_cta;
            }
        }
    }
}

__device__ __forceinline__ void split_tile_range(
    int total_tiles,
    int split_idx,
    int num_splits,
    int& tile_start,
    int& tile_end
) {
    const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    tile_start = split_idx * tiles_per_split;
    tile_end = min(total_tiles, tile_start + tiles_per_split);
}

// ---------------------------------------------------------------------------
// Kernel 0: Uncompressed Decode-Native Register-Streamed Attention
// ---------------------------------------------------------------------------
template <int G>
__global__ __launch_bounds__(128, (G == 8) ? 4 : 6) void uncompressed_decode_reg_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ out_part,
    float* __restrict__ lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_kv,
    float sm_scale_log2e,
    int num_splits
) {
    union SmemUnion {
        float scores[4][G][16];
        DecodeEpilogueSmem<G> ep;
    };
    __shared__ SmemUnion smem;

    const int h_kv = blockIdx.x;
    const int b = blockIdx.y;
    const int split_idx = blockIdx.z;
    if (b >= B || h_kv >= H_kv || split_idx >= num_splits) return;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;

    uint32_t q_bf2[G][2];
    load_q_regs<G>(q, b, h_kv, H_q, lane, q_bf2);

    float o_acc[G][4];
    float m_w[G];
    float l_w[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        m_w[g] = -INFINITY;
        l_w[g] = 0.0f;
        o_acc[g][0] = 0.0f;
        o_acc[g][1] = 0.0f;
        o_acc[g][2] = 0.0f;
        o_acc[g][3] = 0.0f;
    }

    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    int tile_start, tile_end;
    split_tile_range(num_tiles, split_idx, num_splits, tile_start, tile_end);

    const int64_t bh_kv = static_cast<int64_t>(b) * H_kv + h_kv;
    const __nv_bfloat16* __restrict__ k_head = k + bh_kv * S_kv * FA_HD + lane * 4;
    const __nv_bfloat16* __restrict__ v_head = v + bh_kv * S_kv * FA_HD + lane * 4;

    for (int tile_idx = tile_start; tile_idx < tile_end; ++tile_idx) {
        float m_tile[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) m_tile[g] = -INFINITY;

        const int warp_row_base = tile_idx * FA_BC + w * 16;
        #pragma unroll 4
        for (int r_local = 0; r_local < 16; ++r_local) {
            const int global_row = warp_row_base + r_local;
            const bool valid = (global_row < S_kv);
            uint32_t k01 = 0u, k23 = 0u;
            if (valid) {
                const uint64_t k64 = __ldg(reinterpret_cast<const uint64_t*>(
                    k_head + static_cast<int64_t>(global_row) * FA_HD));
                k01 = static_cast<uint32_t>(k64 & 0xFFFFFFFFu);
                k23 = static_cast<uint32_t>(k64 >> 32);
            }
            dot_q_k_row<G>(q_bf2, k01, k23, sm_scale_log2e, valid, w, r_local, lane, smem.scores, m_tile);
        }

        update_softmax_16<G>(w, lane, smem.scores, m_tile, m_w, l_w, o_acc);

        #pragma unroll 4
        for (int r_local = 0; r_local < 16; ++r_local) {
            const int global_row = warp_row_base + r_local;
            if (global_row < S_kv) {
                const uint64_t v64 = __ldg(reinterpret_cast<const uint64_t*>(
                    v_head + static_cast<int64_t>(global_row) * FA_HD));
                const uint32_t v01 = static_cast<uint32_t>(v64 & 0xFFFFFFFFu);
                const uint32_t v23 = static_cast<uint32_t>(v64 >> 32);
                accum_pv_row<G>(v01, v23, w, r_local, smem.scores, o_acc);
            }
        }
    }

    reduce_warps_and_write<G>(
        w, lane, b, h_kv * G, H_q, split_idx, num_splits, o_acc, m_w, l_w, smem.ep, out, out_part, lse_part);
}

// ---------------------------------------------------------------------------
// Kernel 1 (Mod 1): Decode-Native Register-Streamed rANS Attention (ILP=2 SMEM)
// ---------------------------------------------------------------------------
template <int PROB_BITS, int G, bool IS_KEY, bool USE_SMEM>
__device__ __forceinline__ void rans_decode_warp_tile_reg_loop(
    int w,
    int lane,
    int tile_idx,
    int S_kv,
    uint32_t s0,
    uint32_t s1,
    const uint32_t* __restrict__ raw_lo_warp,
    const uint16_t* __restrict__ gmem_stream,
    const uint16_t* __restrict__ warp_stream_smem,
    const uint32_t* __restrict__ smem_lut,
    const uint32_t (&q_bf2)[G][2],
    float sm_scale_log2e,
    float (*smem_scores)[G][16],
    float (&m_tile)[G],
    float (&o_acc)[G][4]
) {
    constexpr uint32_t PROB_MASK = (1u << PROB_BITS) - 1u;
    const uint32_t lanemask_lt = (1u << lane) - 1u;
    int read_pos = 0;

    #pragma unroll 1
    for (int r_local = 0; r_local < 16; ++r_local) {
        const uint32_t raw4 = __ldg(&raw_lo_warp[r_local * 32 + lane]);
        uint16_t bf[4];

        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const uint32_t e0 = smem_lut[s0 & PROB_MASK];
            const uint32_t e1 = smem_lut[s1 & PROB_MASK];

            const uint8_t sym0 = static_cast<uint8_t>(e0 & 0xFFu);
            const uint32_t pdf0 = (e0 >> 8) & 0xFFFu;
            const uint32_t delta0 = e0 >> 20;

            const uint8_t sym1 = static_cast<uint8_t>(e1 & 0xFFu);
            const uint32_t pdf1 = (e1 >> 8) & 0xFFFu;
            const uint32_t delta1 = e1 >> 20;

            s0 = pdf0 * (s0 >> PROB_BITS) + delta0;
            s1 = pdf1 * (s1 >> PROB_BITS) + delta1;

            const bool n0 = (s0 < RANS_L);
            const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, n0);
            if constexpr (USE_SMEM) {
                const int o0 = __popc(m0 & lanemask_lt);
                const uint32_t w0 = static_cast<uint32_t>(warp_stream_smem[read_pos + o0]);
                s0 = n0 ? ((s0 << 16) | w0) : s0;
            } else if (n0) {
                const int o0 = __popc(m0 & lanemask_lt);
                s0 = (s0 << 16) | static_cast<uint32_t>(__ldg(&gmem_stream[read_pos + o0]));
            }
            read_pos += __popc(m0);

            const bool n1 = (s1 < RANS_L);
            const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, n1);
            if constexpr (USE_SMEM) {
                const int o1 = __popc(m1 & lanemask_lt);
                const uint32_t w1 = static_cast<uint32_t>(warp_stream_smem[read_pos + o1]);
                s1 = n1 ? ((s1 << 16) | w1) : s1;
            } else if (n1) {
                const int o1 = __popc(m1 & lanemask_lt);
                s1 = (s1 << 16) | static_cast<uint32_t>(__ldg(&gmem_stream[read_pos + o1]));
            }
            read_pos += __popc(m1);

            const int c0 = pair * 2;
            const int c1 = c0 + 1;
            bf[c0] = bf16_combine_u16(sym0, static_cast<uint8_t>((raw4 >> (8 * c0)) & 0xFFu));
            bf[c1] = bf16_combine_u16(sym1, static_cast<uint8_t>((raw4 >> (8 * c1)) & 0xFFu));
        }

        const int global_row = tile_idx * FA_BC + w * 16 + r_local;
        const bool valid = (global_row < S_kv);
        const uint32_t w01 = static_cast<uint32_t>(bf[0]) | (static_cast<uint32_t>(bf[1]) << 16);
        const uint32_t w23 = static_cast<uint32_t>(bf[2]) | (static_cast<uint32_t>(bf[3]) << 16);

        if constexpr (IS_KEY) {
            dot_q_k_row<G>(q_bf2, w01, w23, sm_scale_log2e, valid, w, r_local, lane, smem_scores, m_tile);
        } else if (valid) {
            accum_pv_row<G>(w01, w23, w, r_local, smem_scores, o_acc);
        }
    }
}

template <int PROB_BITS, int G, bool IS_KEY>
__device__ __forceinline__ void rans_decode_warp_tile_reg(
    int w,
    int lane,
    int tile_idx,
    int bh_idx,
    int num_tiles,
    int S_kv,
    const uint32_t* __restrict__ raw_lo,
    const uint16_t* __restrict__ ans_blob,
    const int64_t* __restrict__ ans_offsets,
    const uint32_t* __restrict__ smem_lut,
    uint16_t* __restrict__ warp_stream_smem,
    const uint32_t (&q_bf2)[G][2],
    float sm_scale_log2e,
    float (*smem_scores)[G][16],
    float (&m_tile)[G],
    float (&o_acc)[G][4]
) {
    const int64_t wt = (static_cast<int64_t>(bh_idx) * num_tiles + tile_idx) * 4 + w;
    const int64_t off = ans_offsets[wt];
    const int64_t next_off = ans_offsets[wt + 1];
    const int w_words = static_cast<int>(next_off - off) - 128;

    const uint32_t* __restrict__ init_ptr = reinterpret_cast<const uint32_t*>(ans_blob + off);
    const uint32_t s0 = __ldg(&init_ptr[lane]);
    const uint32_t s1 = __ldg(&init_ptr[32 + lane]);
    const uint16_t* __restrict__ gmem_stream = ans_blob + off + 128;
    const uint32_t* __restrict__ raw_lo_warp = raw_lo + (wt * 16) * 32;

    if (w_words <= V3_FAST_MAX_WORDS) {
        const uint32_t* __restrict__ g_u32 = reinterpret_cast<const uint32_t*>(gmem_stream);
        uint32_t* __restrict__ s_u32 = reinterpret_cast<uint32_t*>(warp_stream_smem);
        const int w_u32 = (w_words + 1) >> 1;
        for (int i = lane; i < w_u32; i += 32) {
            s_u32[i] = __ldg(&g_u32[i]);
        }
        __syncwarp();
        rans_decode_warp_tile_reg_loop<PROB_BITS, G, IS_KEY, true>(
            w, lane, tile_idx, S_kv, s0, s1, raw_lo_warp, gmem_stream, warp_stream_smem, smem_lut,
            q_bf2, sm_scale_log2e, smem_scores, m_tile, o_acc);
    } else {
        rans_decode_warp_tile_reg_loop<PROB_BITS, G, IS_KEY, false>(
            w, lane, tile_idx, S_kv, s0, s1, raw_lo_warp, gmem_stream, warp_stream_smem, smem_lut,
            q_bf2, sm_scale_log2e, smem_scores, m_tile, o_acc);
    }
}

template <int PROB_BITS, int G>
__global__ __launch_bounds__(128, 4) void fused_rans_decode_reg_kernel(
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
    int S_kv,
    float sm_scale_log2e,
    int num_splits
) {
    constexpr int PROB_SCALE = 1 << PROB_BITS;
    union SmemUnion {
        struct {
            uint32_t k_lut[PROB_SCALE];
            uint32_t v_lut[PROB_SCALE];
            uint16_t warp_stream[4][V3_SMEM_STAGE_WORDS];
            float scores[4][G][16];
        } loop;
        DecodeEpilogueSmem<G> ep;
    };
    __shared__ SmemUnion smem;

    const int h_kv = blockIdx.x;
    const int b = blockIdx.y;
    const int split_idx = blockIdx.z;
    if (b >= B || h_kv >= H_kv || split_idx >= num_splits) return;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int bh_kv = b * H_kv + h_kv;

    const uint32_t* __restrict__ k_head_lut = k_dec_lut + static_cast<int64_t>(bh_kv) * PROB_SCALE;
    const uint32_t* __restrict__ v_head_lut = v_dec_lut + static_cast<int64_t>(bh_kv) * PROB_SCALE;
    for (int i = tid; i < PROB_SCALE; i += 128) {
        smem.loop.k_lut[i] = __ldg(&k_head_lut[i]);
        smem.loop.v_lut[i] = __ldg(&v_head_lut[i]);
    }
    __syncthreads();

    uint32_t q_bf2[G][2];
    load_q_regs<G>(q, b, h_kv, H_q, lane, q_bf2);

    float o_acc[G][4];
    float m_w[G];
    float l_w[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        m_w[g] = -INFINITY;
        l_w[g] = 0.0f;
        o_acc[g][0] = 0.0f;
        o_acc[g][1] = 0.0f;
        o_acc[g][2] = 0.0f;
        o_acc[g][3] = 0.0f;
    }

    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    int tile_start, tile_end;
    split_tile_range(num_tiles, split_idx, num_splits, tile_start, tile_end);

    for (int tile_idx = tile_start; tile_idx < tile_end; ++tile_idx) {
        float m_tile[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) m_tile[g] = -INFINITY;

        rans_decode_warp_tile_reg<PROB_BITS, G, true>(
            w, lane, tile_idx, bh_kv, num_tiles, S_kv,
            k_raw_lo, k_ans_blob, k_ans_offsets, smem.loop.k_lut, smem.loop.warp_stream[w],
            q_bf2, sm_scale_log2e, smem.loop.scores, m_tile, o_acc);

        update_softmax_16<G>(w, lane, smem.loop.scores, m_tile, m_w, l_w, o_acc);

        rans_decode_warp_tile_reg<PROB_BITS, G, false>(
            w, lane, tile_idx, bh_kv, num_tiles, S_kv,
            v_raw_lo, v_ans_blob, v_ans_offsets, smem.loop.v_lut, smem.loop.warp_stream[w],
            q_bf2, sm_scale_log2e, smem.loop.scores, m_tile, o_acc);
    }

    reduce_warps_and_write<G>(
        w, lane, b, h_kv * G, H_q, split_idx, num_splits, o_acc, m_w, l_w, smem.ep, out, out_part, lse_part);
}

// ---------------------------------------------------------------------------
// Shared Channel-Base Exponent Selection & Outlier Compaction (BP4 & BP3)
// ---------------------------------------------------------------------------
template <int WINDOW>
__device__ __forceinline__ void load_tile_and_pick_channel_base(
    const __nv_bfloat16* __restrict__ head_kv,
    int S_kv,
    int tile_idx,
    int tid,
    int w,
    int lane,
    uint16_t (&smem_tile)[64][132],
    uint8_t (&smem_base)[128]
) {
    // Stage 64 x 128 BF16 elements once into SMEM
    #pragma unroll
    for (int r_local = 0; r_local < 16; ++r_local) {
        const int tile_row = w * 16 + r_local;
        const int global_row = tile_idx * 64 + tile_row;
        uint64_t v = 0ULL;
        if (global_row < S_kv) {
            v = __ldg(reinterpret_cast<const uint64_t*>(
                head_kv + static_cast<int64_t>(global_row) * FA_HD + lane * 4));
        }
        *reinterpret_cast<uint64_t*>(&smem_tile[tile_row][lane * 4]) = v;
    }
    __syncthreads();

    // Thread tid in [0..127] scans its column tid across rows 0..63 to choose optimal base_exp
    uint8_t e_min = 255u;
    uint8_t e_max = 0u;
    uint8_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    #pragma unroll 1
    for (int r = 0; r < 64; ++r) {
        const uint8_t e = static_cast<uint8_t>((smem_tile[r][tid] >> 7) & 0xFFu);
        if (e < e_min) e_min = e;
        if (e > e_max) e_max = e;
        if (r == 0) s0 = e;
        else if (r == 16) s1 = e;
        else if (r == 32) s2 = e;
        else if (r == 48) s3 = e;
    }

    uint8_t best_b = e_max;
    if (static_cast<int>(e_max) - static_cast<int>(e_min) >= WINDOW) {
        auto swap_u8 = [](uint8_t& a, uint8_t& b) {
            if (a > b) { uint8_t t = a; a = b; b = t; }
        };
        swap_u8(s0, s1); swap_u8(s2, s3);
        swap_u8(s0, s2); swap_u8(s1, s3);
        swap_u8(s1, s2);
        const int e_ref = static_cast<int>(s2);
        const int em = static_cast<int>(e_max);
        const uint8_t cands[8] = {
            static_cast<uint8_t>(em),
            static_cast<uint8_t>(max(0, em - 1)),
            static_cast<uint8_t>(max(0, em - 2)),
            static_cast<uint8_t>(max(0, em - 3)),
            static_cast<uint8_t>(min(255, e_ref + 3)),
            static_cast<uint8_t>(min(255, e_ref + 2)),
            static_cast<uint8_t>(min(255, e_ref + 1)),
            static_cast<uint8_t>(e_ref),
        };
        int cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll 1
        for (int r = 0; r < 64; ++r) {
            const uint8_t e = static_cast<uint8_t>((smem_tile[r][tid] >> 7) & 0xFFu);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint8_t b = cands[k];
                if (e <= b && static_cast<int>(b - e) < WINDOW) {
                    cnt[k] += 1;
                }
            }
        }
        int best_cnt = -1;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (cnt[k] > best_cnt) {
                best_cnt = cnt[k];
                best_b = cands[k];
            }
        }
    }
    smem_base[tid] = best_b;
    __syncthreads();
}

__global__ void bp_compact_outliers_kernel(
    const uint8_t* __restrict__ scratch_outliers,
    const int64_t* __restrict__ outlier_offsets,
    int B,
    int H_kv,
    int num_tiles,
    uint8_t* __restrict__ outlier_exps
) {
    const int tile_idx = blockIdx.x;
    const int bh = blockIdx.y;
    if (bh >= B * H_kv || tile_idx >= num_tiles) return;

    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t wt = (static_cast<int64_t>(bh) * num_tiles + tile_idx) * 4 + w;
    const int64_t off = outlier_offsets[wt];
    const int cnt = static_cast<int>(outlier_offsets[wt + 1] - off);

    const uint8_t* __restrict__ src = scratch_outliers + wt * 2048;
    uint8_t* __restrict__ dst = outlier_exps + off;
    for (int i = lane; i < cnt; i += 32) {
        dst[i] = __ldg(&src[i]);
    }
}

template <bool ATOMIC>
__device__ __forceinline__ void emit_bp_outliers(
    int lane,
    int64_t wt,
    int out_pos,
    const uint8_t* __restrict__ warp_out_w,
    int64_t* __restrict__ outlier_counts,
    uint8_t* __restrict__ scratch_outliers,
    uint8_t* __restrict__ outlier_exps,
    int64_t* __restrict__ outlier_meta,
    uint64_t* __restrict__ global_cursor
) {
    if constexpr (ATOMIC) {
        unsigned long long my_off = 0ULL;
        if (out_pos > 0 && lane == 0) {
            my_off = atomicAdd(
                reinterpret_cast<unsigned long long*>(global_cursor),
                static_cast<unsigned long long>(out_pos));
        }
        if (lane == 0) {
            outlier_meta[wt] = static_cast<int64_t>(
                (my_off << 16) | static_cast<unsigned long long>(out_pos));
        }
        my_off = __shfl_sync(0xFFFFFFFFu, my_off, 0);
        if (out_pos > 0) {
            uint8_t* __restrict__ dst = outlier_exps + my_off;
            for (int i = lane; i < out_pos; i += 32) {
                dst[i] = warp_out_w[i];
            }
        }
    } else {
        if (lane == 0) {
            outlier_counts[wt] = static_cast<int64_t>(out_pos);
        }
        uint8_t* __restrict__ scratch_wt = scratch_outliers + wt * 2048;
        for (int i = lane; i < out_pos; i += 32) {
            scratch_wt[i] = warp_out_w[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2A (Mod 2A): BitPack-4b (4-bit exp delta + 8-bit raw_lo + sparse outliers)
// ---------------------------------------------------------------------------
template <bool ATOMIC>
__global__ void bp4_compress_1pass_kernel(
    const __nv_bfloat16* __restrict__ kv_data,
    int B,
    int H_kv,
    int S_kv,
    uint32_t* __restrict__ base_exp,         // [B, H_kv, num_tiles, 32]
    uint32_t* __restrict__ raw_lo,           // [num_wt, 4, 32, 4] (uint4)
    uint32_t* __restrict__ exp4_packed,      // [num_wt, 4, 32, 2] (uint2)
    int64_t* __restrict__ outlier_counts,    // [num_wt] (!ATOMIC)
    uint8_t* __restrict__ scratch_outliers,  // [num_wt, 2048] (!ATOMIC)
    uint8_t* __restrict__ outlier_exps,      // [<= num_wt * 2048] (ATOMIC)
    int64_t* __restrict__ outlier_meta,      // [num_wt] (ATOMIC)
    uint64_t* __restrict__ global_cursor     // [1] (ATOMIC)
) {
    const int tile_idx = blockIdx.x;
    const int bh = blockIdx.y;
    const int num_tiles = gridDim.x;
    if (bh >= B * H_kv || tile_idx >= num_tiles) return;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;

    alignas(16) __shared__ uint16_t smem_tile[64][132];
    __shared__ uint8_t smem_base[128];
    __shared__ uint8_t warp_out[4][2048];

    const __nv_bfloat16* __restrict__ head_kv = kv_data + static_cast<int64_t>(bh) * S_kv * FA_HD;
    load_tile_and_pick_channel_base<15>(head_kv, S_kv, tile_idx, tid, w, lane, smem_tile, smem_base);

    const uint8_t b0 = smem_base[lane * 4 + 0];
    const uint8_t b1 = smem_base[lane * 4 + 1];
    const uint8_t b2 = smem_base[lane * 4 + 2];
    const uint8_t b3 = smem_base[lane * 4 + 3];
    if (w == 0) {
        const uint32_t b_packed =
            static_cast<uint32_t>(b0) |
            (static_cast<uint32_t>(b1) << 8) |
            (static_cast<uint32_t>(b2) << 16) |
            (static_cast<uint32_t>(b3) << 24);
        base_exp[(static_cast<int64_t>(bh) * num_tiles + tile_idx) * 32 + lane] = b_packed;
    }

    const int64_t wt = (static_cast<int64_t>(bh) * num_tiles + tile_idx) * 4 + w;
    const uint32_t lanemask_lt = (1u << lane) - 1u;
    const uint8_t b_arr[4] = {b0, b1, b2, b3};
    int out_pos = 0;

    uint4* __restrict__ dst_raw = reinterpret_cast<uint4*>(raw_lo) + wt * 4 * 32;
    uint2* __restrict__ dst_exp4 = reinterpret_cast<uint2*>(exp4_packed) + wt * 4 * 32;

    #pragma unroll 1
    for (int g4 = 0; g4 < 4; ++g4) {
        uint32_t rlo_words[4];
        uint32_t exp_words[2] = {0u, 0u};

        #pragma unroll
        for (int r4 = 0; r4 < 4; ++r4) {
            const int tile_row = w * 16 + g4 * 4 + r4;
            const uint64_t u64 = *reinterpret_cast<const uint64_t*>(&smem_tile[tile_row][lane * 4]);
            uint32_t raw4 = 0u;
            uint32_t nib4 = 0u;

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint16_t u = static_cast<uint16_t>((u64 >> (16 * c)) & 0xFFFFu);
                uint8_t exp_sym, raw_byte;
                bf16_split_u16(u, exp_sym, raw_byte);
                raw4 |= (static_cast<uint32_t>(raw_byte) << (8 * c));

                const uint8_t base = b_arr[c];
                const bool in_win = (exp_sym <= base) && ((base - exp_sym) < 15u);
                const uint32_t delta = in_win ? static_cast<uint32_t>(base - exp_sym) : 15u;
                nib4 |= (delta << (4 * c));

                const bool is_out = !in_win;
                const uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_out);
                if (mask != 0u) {
                    const int off = __popc(mask & lanemask_lt);
                    if (is_out) warp_out[w][out_pos + off] = exp_sym;
                    out_pos += __popc(mask);
                }
            }
            rlo_words[r4] = raw4;
            exp_words[r4 >> 1] |= (nib4 << (16 * (r4 & 1)));
        }

        dst_raw[g4 * 32 + lane] = make_uint4(rlo_words[0], rlo_words[1], rlo_words[2], rlo_words[3]);
        dst_exp4[g4 * 32 + lane] = make_uint2(exp_words[0], exp_words[1]);
    }

    emit_bp_outliers<ATOMIC>(
        lane, wt, out_pos, warp_out[w],
        outlier_counts, scratch_outliers, outlier_exps, outlier_meta, global_cursor);
}

template <int G, bool TO_GMEM, bool PACKED_META = false>
__device__ __forceinline__ void bp4_decode_warp_tile_impl(
    int w,
    int lane,
    int tile_idx,
    int bh_idx,
    int num_tiles,
    int S_kv,
    const uint32_t* __restrict__ base_exp,
    const uint32_t* __restrict__ raw_lo,
    const uint32_t* __restrict__ exp4_packed,
    const uint8_t* __restrict__ outlier_exps,
    const int64_t* __restrict__ outlier_offsets,
    uint16_t* __restrict__ kv_out_u16,
    const float (&q_f)[G][4],
    float (*smem_scores)[G][16],
    float (&m_w)[G],
    float (&l_w)[G],
    float (&o_acc)[G][4]
) {
    const int64_t wt = (static_cast<int64_t>(bh_idx) * num_tiles + tile_idx) * 4 + w;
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
        const uint64_t meta = static_cast<uint64_t>(__ldg(&outlier_offsets[wt]));
        out_off = static_cast<int64_t>(meta >> 16);
        out_cnt = static_cast<int>(meta & 0xFFFFu);
    } else {
        out_off = outlier_offsets[wt];
        out_cnt = static_cast<int>(outlier_offsets[wt + 1] - out_off);
    }
    const uint8_t* __restrict__ out_stream = outlier_exps + out_off;
    const bool has_out = (out_cnt > 0);
    int out_pos = 0;

    const uint4* __restrict__ src_raw = reinterpret_cast<const uint4*>(raw_lo) + wt * 4 * 32;
    const uint2* __restrict__ src_exp4 = reinterpret_cast<const uint2*>(exp4_packed) + wt * 4 * 32;
    uint16_t* __restrict__ head_out = TO_GMEM ? (kv_out_u16 + static_cast<int64_t>(bh_idx) * S_kv * FA_HD) : nullptr;
    const uint32_t lanemask_lt = (1u << lane) - 1u;

    float m_tile[G];
    if constexpr (!TO_GMEM) {
        #pragma unroll
        for (int g = 0; g < G; ++g) m_tile[g] = -INFINITY;
    }

    auto run_loop = [&](auto has_out_tag) {
        constexpr bool WITH_OUT = decltype(has_out_tag)::value;
        constexpr int BATCH = (G <= 4) ? 4 : 2;
        constexpr int NUM_B = 4 / BATCH;
        #pragma unroll 1
        for (int g4 = 0; g4 < 4; ++g4) {
            const uint4 rlo = __ldg(&src_raw[g4 * 32 + lane]);
            const uint2 ep = __ldg(&src_exp4[g4 * 32 + lane]);
            const uint32_t rlo_w[4] = {rlo.x, rlo.y, rlo.z, rlo.w};
            const uint32_t ep_w[2] = {ep.x, ep.y};

            if constexpr (TO_GMEM) {
                #pragma unroll
                for (int r4 = 0; r4 < 4; ++r4) {
                    const uint32_t raw4 = rlo_w[r4];
                    const uint16_t nib4 = static_cast<uint16_t>((ep_w[r4 >> 1] >> (16 * (r4 & 1))) & 0xFFFFu);
                    uint32_t w01, w23;
                    if constexpr (!WITH_OUT) {
                        bp4_swar_row_to_bf16x2(b_packed, raw4, nib4, w01, w23);
                    } else {
                        bp4_decode_row_with_outliers(b_arr, raw4, nib4, lanemask_lt, out_stream, out_pos, w01, w23);
                    }
                    const int global_row = tile_idx * 64 + w * 16 + g4 * 4 + r4;
                    if (global_row < S_kv) {
                        const uint64_t packed = static_cast<uint64_t>(w01) | (static_cast<uint64_t>(w23) << 32);
                        *reinterpret_cast<uint64_t*>(
                            head_out + static_cast<int64_t>(global_row) * FA_HD + lane * 4) = packed;
                    }
                }
            } else {
                #pragma unroll
                for (int b_sub = 0; b_sub < NUM_B; ++b_sub) {
                    float d[BATCH][G];
                    #pragma unroll
                    for (int rb = 0; rb < BATCH; ++rb) {
                        const int r4 = b_sub * BATCH + rb;
                        const uint32_t raw4 = rlo_w[r4];
                        const uint16_t nib4 = static_cast<uint16_t>((ep_w[r4 >> 1] >> (16 * (r4 & 1))) & 0xFFFFu);
                        uint32_t w01, w23;
                        if constexpr (!WITH_OUT) {
                            bp4_swar_row_to_bf16x2(b_packed, raw4, nib4, w01, w23);
                        } else {
                            bp4_decode_row_with_outliers(b_arr, raw4, nib4, lanemask_lt, out_stream, out_pos, w01, w23);
                        }
                        const float k0 = __uint_as_float(w01 << 16);
                        const float k1 = __uint_as_float(w01 & 0xFFFF0000u);
                        const float k2 = __uint_as_float(w23 << 16);
                        const float k3 = __uint_as_float(w23 & 0xFFFF0000u);
                        #pragma unroll
                        for (int g = 0; g < G; ++g) {
                            d[rb][g] = fmaf(q_f[g][0], k0, fmaf(q_f[g][1], k1, fmaf(q_f[g][2], k2, q_f[g][3] * k3)));
                        }
                    }
                    const int r_local_base = g4 * 4 + b_sub * BATCH;
                    const int tile_row_base = tile_idx * 64 + w * 16 + r_local_base;
                    batch_reduce_qk_scores<G, BATCH>(
                        w, lane, tile_row_base, r_local_base, S_kv, d, smem_scores, m_tile);
                }
            }
        }
    };

    if (has_out) {
        run_loop(std::true_type{});
    } else {
        run_loop(std::false_type{});
    }

    if constexpr (!TO_GMEM) {
        update_softmax_16<G>(w, lane, smem_scores, m_tile, m_w, l_w, o_acc);
    }
}

template <int G, bool PACKED_META = false>
__device__ __forceinline__ void bp4_accum_v_warp_tile(
    int w,
    int lane,
    int tile_idx,
    int bh_idx,
    int num_tiles,
    int S_kv,
    const uint32_t* __restrict__ base_exp,
    const uint32_t* __restrict__ raw_lo,
    const uint32_t* __restrict__ exp4_packed,
    const uint8_t* __restrict__ outlier_exps,
    const int64_t* __restrict__ outlier_offsets,
    const float (*smem_scores)[G][16],
    float (&o_acc)[G][4]
) {
    const int64_t wt = (static_cast<int64_t>(bh_idx) * num_tiles + tile_idx) * 4 + w;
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
        const uint64_t meta = static_cast<uint64_t>(__ldg(&outlier_offsets[wt]));
        out_off = static_cast<int64_t>(meta >> 16);
        out_cnt = static_cast<int>(meta & 0xFFFFu);
    } else {
        out_off = outlier_offsets[wt];
        out_cnt = static_cast<int>(outlier_offsets[wt + 1] - out_off);
    }
    const uint8_t* __restrict__ out_stream = outlier_exps + out_off;
    const bool has_out = (out_cnt > 0);
    int out_pos = 0;

    const uint4* __restrict__ src_raw = reinterpret_cast<const uint4*>(raw_lo) + wt * 4 * 32;
    const uint2* __restrict__ src_exp4 = reinterpret_cast<const uint2*>(exp4_packed) + wt * 4 * 32;
    const uint32_t lanemask_lt = (1u << lane) - 1u;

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
                uint32_t w01, w23;
                if constexpr (!WITH_OUT) {
                    bp4_swar_row_to_bf16x2(b_packed, raw4, nib4, w01, w23);
                } else {
                    bp4_decode_row_with_outliers(b_arr, raw4, nib4, lanemask_lt, out_stream, out_pos, w01, w23);
                }
                const int r_local = g4 * 4 + r4;
                const int global_row = tile_idx * 64 + w * 16 + r_local;
                if (global_row < S_kv) {
                    accum_pv_row_f32<G>(w01, w23, w, r_local, smem_scores, o_acc);
                }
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
__global__ void bp4_decompress_kernel(
    const uint32_t* __restrict__ base_exp,
    const uint32_t* __restrict__ raw_lo,
    const uint32_t* __restrict__ exp4_packed,
    const uint8_t* __restrict__ outlier_exps,
    const int64_t* __restrict__ outlier_offsets,
    int B,
    int H_kv,
    int S_kv,
    __nv_bfloat16* __restrict__ kv_out
) {
    const int tile_idx = blockIdx.x;
    const int bh = blockIdx.y;
    const int num_tiles = gridDim.x;
    if (bh >= B * H_kv || tile_idx >= num_tiles) return;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;

    float dummy_q[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    float dummy_m[1] = {0.0f}, dummy_l[1] = {0.0f}, dummy_o[1][4] = {{0, 0, 0, 0}};
    bp4_decode_warp_tile_impl<1, true, PACKED_META>(
        w, lane, tile_idx, bh, num_tiles, S_kv,
        base_exp, raw_lo, exp4_packed, outlier_exps, outlier_offsets,
        reinterpret_cast<uint16_t*>(kv_out), dummy_q, nullptr, dummy_m, dummy_l, dummy_o);
}

template <int G, bool PACKED_META, int Q_GROUPS = 1>
__global__ __launch_bounds__(128, (G == 8) ? 3 : 5) void fused_bp4_decode_reg_kernel(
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
    int S_kv,
    float sm_scale_log2e,
    int num_splits
) {
    union SmemUnion {
        float scores[4][G][16];
        DecodeEpilogueSmem<G> ep;
    };
    __shared__ SmemUnion smem;

    const int h_kv = (Q_GROUPS == 1) ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.x / Q_GROUPS);
    const int q_grp = (Q_GROUPS == 1) ? 0 : static_cast<int>(blockIdx.x % Q_GROUPS);
    const int b = blockIdx.y;
    const int split_idx = blockIdx.z;
    if (b >= B || h_kv >= H_kv || split_idx >= num_splits) return;
    const int h_q_base = (h_kv * Q_GROUPS + q_grp) * G;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int bh_kv = b * H_kv + h_kv;

    float q_f[G][4];
    load_q_f32_scaled<G>(q, b, h_q_base, H_q, lane, sm_scale_log2e, q_f);

    float o_acc[G][4];
    float m_w[G];
    float l_w[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        m_w[g] = -INFINITY;
        l_w[g] = 0.0f;
        o_acc[g][0] = 0.0f;
        o_acc[g][1] = 0.0f;
        o_acc[g][2] = 0.0f;
        o_acc[g][3] = 0.0f;
    }

    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    int tile_start, tile_end;
    split_tile_range(num_tiles, split_idx, num_splits, tile_start, tile_end);

    for (int tile_idx = tile_start; tile_idx < tile_end; ++tile_idx) {
        bp4_decode_warp_tile_impl<G, false, PACKED_META>(
            w, lane, tile_idx, bh_kv, num_tiles, S_kv,
            k_base, k_raw_lo, k_exp4, k_out_exps, k_out_offs,
            nullptr, q_f, smem.scores, m_w, l_w, o_acc);

        bp4_accum_v_warp_tile<G, PACKED_META>(
            w, lane, tile_idx, bh_kv, num_tiles, S_kv,
            v_base, v_raw_lo, v_exp4, v_out_exps, v_out_offs,
            smem.scores, o_acc);
    }

    reduce_warps_and_write<G>(
        w, lane, b, h_q_base, H_q, split_idx, num_splits, o_acc, m_w, l_w, smem.ep, out, out_part, lse_part);
}

// ---------------------------------------------------------------------------
// Kernel 2B (Mod 2B & Mod 3 Stage 2): BitPack-3b (SignExp4 + Mant7 + outliers)
// ---------------------------------------------------------------------------
template <bool ATOMIC>
__global__ void bp3_compress_1pass_kernel(
    const __nv_bfloat16* __restrict__ kv_data,
    int B,
    int H_kv,
    int S_kv,
    uint32_t* __restrict__ base_exp,         // [B, H_kv, num_tiles, 32]
    uint32_t* __restrict__ sign_exp4,        // [num_wt, 2, 32, 4] (uint4)
    uint32_t* __restrict__ mant7,            // [num_wt, 2, 7, 32]
    int64_t* __restrict__ outlier_counts,    // [num_wt] (!ATOMIC)
    uint8_t* __restrict__ scratch_outliers,  // [num_wt, 2048] (!ATOMIC)
    uint8_t* __restrict__ outlier_exps,      // [<= num_wt * 2048] (ATOMIC)
    int64_t* __restrict__ outlier_meta,      // [num_wt] (ATOMIC)
    uint64_t* __restrict__ global_cursor     // [1] (ATOMIC)
) {
    const int tile_idx = blockIdx.x;
    const int bh = blockIdx.y;
    const int num_tiles = gridDim.x;
    if (bh >= B * H_kv || tile_idx >= num_tiles) return;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;

    alignas(16) __shared__ uint16_t smem_tile[64][132];
    __shared__ uint8_t smem_base[128];
    __shared__ uint8_t warp_out[4][2048];

    const __nv_bfloat16* __restrict__ head_kv = kv_data + static_cast<int64_t>(bh) * S_kv * FA_HD;
    load_tile_and_pick_channel_base<7>(head_kv, S_kv, tile_idx, tid, w, lane, smem_tile, smem_base);

    const uint8_t b0 = smem_base[lane * 4 + 0];
    const uint8_t b1 = smem_base[lane * 4 + 1];
    const uint8_t b2 = smem_base[lane * 4 + 2];
    const uint8_t b3 = smem_base[lane * 4 + 3];
    if (w == 0) {
        const uint32_t b_packed =
            static_cast<uint32_t>(b0) |
            (static_cast<uint32_t>(b1) << 8) |
            (static_cast<uint32_t>(b2) << 16) |
            (static_cast<uint32_t>(b3) << 24);
        base_exp[(static_cast<int64_t>(bh) * num_tiles + tile_idx) * 32 + lane] = b_packed;
    }

    const int64_t wt = (static_cast<int64_t>(bh) * num_tiles + tile_idx) * 4 + w;
    const uint32_t lanemask_lt = (1u << lane) - 1u;
    const uint8_t b_arr[4] = {b0, b1, b2, b3};
    int out_pos = 0;

    uint4* __restrict__ dst_se4 = reinterpret_cast<uint4*>(sign_exp4) + wt * 2 * 32;

    #pragma unroll 1
    for (int g8 = 0; g8 < 2; ++g8) {
        uint32_t se_w[4] = {0u, 0u, 0u, 0u};
        uint32_t m_w[7] = {0u, 0u, 0u, 0u, 0u, 0u, 0u};

        #pragma unroll
        for (int r_sub = 0; r_sub < 8; ++r_sub) {
            const int tile_row = w * 16 + g8 * 8 + r_sub;
            const uint64_t u64 = *reinterpret_cast<const uint64_t*>(&smem_tile[tile_row][lane * 4]);
            uint32_t row_se = 0u;

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint16_t u = static_cast<uint16_t>((u64 >> (16 * c)) & 0xFFFFu);
                const uint32_t sign = (u >> 15) & 1u;
                const uint8_t exp_sym = static_cast<uint8_t>((u >> 7) & 0xFFu);
                const uint32_t mant = u & 0x7Fu;

                const uint8_t base = b_arr[c];
                const bool in_win = (exp_sym <= base) && ((base - exp_sym) < 7u);
                const uint32_t delta3 = in_win ? static_cast<uint32_t>(base - exp_sym) : 7u;
                const uint32_t nib4 = (sign << 3) | delta3;
                row_se |= (nib4 << (4 * c));

                const bool is_out = !in_win;
                const uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_out);
                if (mask != 0u) {
                    const int off = __popc(mask & lanemask_lt);
                    if (is_out) warp_out[w][out_pos + off] = exp_sym;
                    out_pos += __popc(mask);
                }

                const int k = r_sub * 4 + c;
                const int bit_pos = k * 7;
                const int wi = bit_pos >> 5;
                const int bi = bit_pos & 31;
                m_w[wi] |= (mant << bi);
                if (bi > 25) {
                    m_w[wi + 1] |= (mant >> (32 - bi));
                }
            }
            se_w[r_sub >> 1] |= (row_se << (16 * (r_sub & 1)));
        }

        dst_se4[g8 * 32 + lane] = make_uint4(se_w[0], se_w[1], se_w[2], se_w[3]);
        const int64_t m_base = (wt * 2 + g8) * 7 * 32 + lane;
        #pragma unroll
        for (int j = 0; j < 7; ++j) {
            mant7[m_base + j * 32] = m_w[j];
        }
    }

    emit_bp_outliers<ATOMIC>(
        lane, wt, out_pos, warp_out[w],
        outlier_counts, scratch_outliers, outlier_exps, outlier_meta, global_cursor);
}

template <bool WITH_OUT>
__device__ __forceinline__ void bp3_decode_row(
    const uint8_t (&b_arr)[4],
    const uint32_t (&se_w)[4],
    const uint32_t (&m_w)[7],
    int r_sub,
    uint32_t lanemask_lt,
    const uint8_t* __restrict__ out_stream,
    int& out_pos,
    uint32_t& bf01,
    uint32_t& bf23
) {
    const uint16_t row_se = static_cast<uint16_t>((se_w[r_sub >> 1] >> (16 * (r_sub & 1))) & 0xFFFFu);
    uint16_t bf[4];

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t nib4 = (row_se >> (4 * c)) & 0xFu;
        const uint32_t sign = nib4 >> 3;
        const uint32_t delta3 = nib4 & 0x7u;
        uint8_t exp_sym = b_arr[c] - static_cast<uint8_t>(delta3);
        if constexpr (WITH_OUT) {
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

    bf01 = static_cast<uint32_t>(bf[0]) | (static_cast<uint32_t>(bf[1]) << 16);
    bf23 = static_cast<uint32_t>(bf[2]) | (static_cast<uint32_t>(bf[3]) << 16);
}

template <int G, int MODE, bool PACKED_META = false>
// MODE: 0 = TO_GMEM_DECOMP, 1 = FUSED_K, 2 = FUSED_V
__device__ __forceinline__ void bp3_decode_warp_tile_impl(
    int w,
    int lane,
    int tile_idx,
    int bh_idx,
    int num_tiles,
    int S_kv,
    const uint32_t* __restrict__ base_exp,
    const uint32_t* __restrict__ sign_exp4,
    const uint32_t* __restrict__ mant7,
    const uint8_t* __restrict__ outlier_exps,
    const int64_t* __restrict__ outlier_offsets,
    uint16_t* __restrict__ kv_out_u16,
    const float (&q_f)[G][4],
    float (*smem_scores)[G][16],
    float (&m_tile)[G],
    float (&o_acc)[G][4]
) {
    const int64_t wt = (static_cast<int64_t>(bh_idx) * num_tiles + tile_idx) * 4 + w;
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
        const uint64_t meta = static_cast<uint64_t>(__ldg(&outlier_offsets[wt]));
        out_off = static_cast<int64_t>(meta >> 16);
        out_cnt = static_cast<int>(meta & 0xFFFFu);
    } else {
        out_off = outlier_offsets[wt];
        out_cnt = static_cast<int>(outlier_offsets[wt + 1] - out_off);
    }
    const uint8_t* __restrict__ out_stream = outlier_exps + out_off;
    const bool has_out = (out_cnt > 0);
    int out_pos = 0;

    const uint4* __restrict__ src_se4 = reinterpret_cast<const uint4*>(sign_exp4) + wt * 2 * 32;
    uint16_t* __restrict__ head_out = (MODE == 0) ? (kv_out_u16 + static_cast<int64_t>(bh_idx) * S_kv * FA_HD) : nullptr;
    const uint32_t lanemask_lt = (1u << lane) - 1u;

    auto run_loop = [&](auto has_out_tag) {
        constexpr bool WITH_OUT = decltype(has_out_tag)::value;
        constexpr int BATCH = (G <= 4) ? 4 : 2;
        constexpr int NUM_B = 8 / BATCH;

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

            if constexpr (MODE == 1) {
                #pragma unroll
                for (int b_sub = 0; b_sub < NUM_B; ++b_sub) {
                    float d[BATCH][G];
                    #pragma unroll
                    for (int rb = 0; rb < BATCH; ++rb) {
                        const int r_sub = b_sub * BATCH + rb;
                        uint32_t w01, w23;
                        bp3_decode_row<WITH_OUT>(
                            b_arr, se_w, m_w, r_sub, lanemask_lt, out_stream, out_pos, w01, w23);
                        const float k0 = __uint_as_float(w01 << 16);
                        const float k1 = __uint_as_float(w01 & 0xFFFF0000u);
                        const float k2 = __uint_as_float(w23 << 16);
                        const float k3 = __uint_as_float(w23 & 0xFFFF0000u);
                        #pragma unroll
                        for (int g = 0; g < G; ++g) {
                            d[rb][g] = fmaf(q_f[g][0], k0, fmaf(q_f[g][1], k1, fmaf(q_f[g][2], k2, q_f[g][3] * k3)));
                        }
                    }
                    const int r_local_base = g8 * 8 + b_sub * BATCH;
                    const int tile_row_base = tile_idx * 64 + w * 16 + r_local_base;
                    batch_reduce_qk_scores<G, BATCH>(
                        w, lane, tile_row_base, r_local_base, S_kv, d, smem_scores, m_tile);
                }
            } else {
                #pragma unroll
                for (int r_sub = 0; r_sub < 8; ++r_sub) {
                    uint32_t w01, w23;
                    bp3_decode_row<WITH_OUT>(
                        b_arr, se_w, m_w, r_sub, lanemask_lt, out_stream, out_pos, w01, w23);
                    const int r_local = g8 * 8 + r_sub;
                    const int global_row = tile_idx * 64 + w * 16 + r_local;
                    if (global_row < S_kv) {
                        if constexpr (MODE == 0) {
                            const uint64_t packed = static_cast<uint64_t>(w01) | (static_cast<uint64_t>(w23) << 32);
                            *reinterpret_cast<uint64_t*>(
                                head_out + static_cast<int64_t>(global_row) * FA_HD + lane * 4) = packed;
                        } else {
                            accum_pv_row_f32<G>(w01, w23, w, r_local, smem_scores, o_acc);
                        }
                    }
                }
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
__global__ void bp3_decompress_kernel(
    const uint32_t* __restrict__ base_exp,
    const uint32_t* __restrict__ sign_exp4,
    const uint32_t* __restrict__ mant7,
    const uint8_t* __restrict__ outlier_exps,
    const int64_t* __restrict__ outlier_offsets,
    int B,
    int H_kv,
    int S_kv,
    __nv_bfloat16* __restrict__ kv_out
) {
    const int tile_idx = blockIdx.x;
    const int bh = blockIdx.y;
    const int num_tiles = gridDim.x;
    if (bh >= B * H_kv || tile_idx >= num_tiles) return;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;

    float dummy_q[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    float dummy_m[1] = {0.0f}, dummy_o[1][4] = {{0, 0, 0, 0}};
    bp3_decode_warp_tile_impl<1, 0, PACKED_META>(
        w, lane, tile_idx, bh, num_tiles, S_kv,
        base_exp, sign_exp4, mant7, outlier_exps, outlier_offsets,
        reinterpret_cast<uint16_t*>(kv_out), dummy_q, nullptr, dummy_m, dummy_o);
}

template <int G, bool PACKED_META, int Q_GROUPS = 1>
__global__ __launch_bounds__(128, (G == 8) ? 3 : ((G == 4) ? 4 : 5)) void fused_bp3_decode_reg_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint32_t* __restrict__ k_base,
    const uint32_t* __restrict__ k_se4,
    const uint32_t* __restrict__ k_mant7,
    const uint8_t* __restrict__ k_out_exps,
    const int64_t* __restrict__ k_out_offs,
    const uint32_t* __restrict__ v_base,
    const uint32_t* __restrict__ v_se4,
    const uint32_t* __restrict__ v_mant7,
    const uint8_t* __restrict__ v_out_exps,
    const int64_t* __restrict__ v_out_offs,
    const int32_t* __restrict__ selected_tiles,
    int num_selected_tiles,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ out_part,
    float* __restrict__ lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_kv,
    float sm_scale_log2e,
    int num_splits
) {
    union SmemUnion {
        float scores[4][G][16];
        DecodeEpilogueSmem<G> ep;
    };
    __shared__ SmemUnion smem;

    const int h_kv = (Q_GROUPS == 1) ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.x / Q_GROUPS);
    const int q_grp = (Q_GROUPS == 1) ? 0 : static_cast<int>(blockIdx.x % Q_GROUPS);
    const int b = blockIdx.y;
    const int split_idx = blockIdx.z;
    if (b >= B || h_kv >= H_kv || split_idx >= num_splits) return;
    const int h_q_base = (h_kv * Q_GROUPS + q_grp) * G;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int bh_kv = b * H_kv + h_kv;

    float q_f[G][4];
    load_q_f32_scaled<G>(q, b, h_q_base, H_q, lane, sm_scale_log2e, q_f);

    float o_acc[G][4];
    float m_w[G];
    float l_w[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        m_w[g] = -INFINITY;
        l_w[g] = 0.0f;
        o_acc[g][0] = 0.0f;
        o_acc[g][1] = 0.0f;
        o_acc[g][2] = 0.0f;
        o_acc[g][3] = 0.0f;
    }

    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int active_tiles = (selected_tiles != nullptr) ? num_selected_tiles : num_tiles;
    int pos_start, pos_end;
    split_tile_range(active_tiles, split_idx, num_splits, pos_start, pos_end);
    const int32_t* __restrict__ sel_bh =
        (selected_tiles != nullptr) ? (selected_tiles + static_cast<int64_t>(bh_kv) * num_selected_tiles) : nullptr;

    for (int pos = pos_start; pos < pos_end; ++pos) {
        const int tile_idx = (sel_bh != nullptr) ? __ldg(&sel_bh[pos]) : pos;
        float m_tile[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) m_tile[g] = -INFINITY;

        bp3_decode_warp_tile_impl<G, 1, PACKED_META>(
            w, lane, tile_idx, bh_kv, num_tiles, S_kv,
            k_base, k_se4, k_mant7, k_out_exps, k_out_offs,
            nullptr, q_f, smem.scores, m_tile, o_acc);

        update_softmax_16<G>(w, lane, smem.scores, m_tile, m_w, l_w, o_acc);

        bp3_decode_warp_tile_impl<G, 2, PACKED_META>(
            w, lane, tile_idx, bh_kv, num_tiles, S_kv,
            v_base, v_se4, v_mant7, v_out_exps, v_out_offs,
            nullptr, q_f, smem.scores, m_tile, o_acc);
    }

    reduce_warps_and_write<G>(
        w, lane, b, h_q_base, H_q, split_idx, num_splits, o_acc, m_w, l_w, smem.ep, out, out_part, lse_part);
}

// ---------------------------------------------------------------------------
// Kernel 3 (Mod 3 Stage 1): Coarse Page Scoring Using ONLY K.sign_exp4
// ---------------------------------------------------------------------------
template <int G, bool PACKED_META>
__global__ void bp3_score_pages_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint32_t* __restrict__ k_base,
    const uint32_t* __restrict__ k_se4,
    const uint8_t* __restrict__ k_out_exps,
    const int64_t* __restrict__ k_out_offs,
    float* __restrict__ page_scores,
    int B,
    int H_q,
    int H_kv,
    int S_kv,
    float sm_scale
) {
    const int tile_idx = blockIdx.x;
    const int h_kv = blockIdx.y;
    const int b = blockIdx.z;
    const int num_tiles = gridDim.x;
    if (b >= B || h_kv >= H_kv || tile_idx >= num_tiles) return;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int bh_kv = b * H_kv + h_kv;

    float q_f[G][4];
    load_q_f32_scaled<G>(q, b, h_kv * G, H_q, lane, sm_scale, q_f);

    const int64_t wt = (static_cast<int64_t>(bh_kv) * num_tiles + tile_idx) * 4 + w;
    const uint32_t b_packed = __ldg(&k_base[(static_cast<int64_t>(bh_kv) * num_tiles + tile_idx) * 32 + lane]);
    const uint8_t b_arr[4] = {
        static_cast<uint8_t>(b_packed & 0xFFu),
        static_cast<uint8_t>((b_packed >> 8) & 0xFFu),
        static_cast<uint8_t>((b_packed >> 16) & 0xFFu),
        static_cast<uint8_t>(b_packed >> 24),
    };

    int64_t out_off;
    int out_cnt;
    if constexpr (PACKED_META) {
        const uint64_t meta = static_cast<uint64_t>(__ldg(&k_out_offs[wt]));
        out_off = static_cast<int64_t>(meta >> 16);
        out_cnt = static_cast<int>(meta & 0xFFFFu);
    } else {
        out_off = k_out_offs[wt];
        out_cnt = static_cast<int>(k_out_offs[wt + 1] - out_off);
    }
    const uint8_t* __restrict__ out_stream = k_out_exps + out_off;
    const bool has_out = (out_cnt > 0);
    int out_pos = 0;

    const uint4* __restrict__ src_se4 = reinterpret_cast<const uint4*>(k_se4) + wt * 2 * 32;
    const uint32_t lanemask_lt = (1u << lane) - 1u;

    float max_score = -INFINITY;

    auto run_loop = [&](auto has_out_tag) {
        constexpr bool WITH_OUT = decltype(has_out_tag)::value;
        #pragma unroll
        for (int g8 = 0; g8 < 2; ++g8) {
            const uint4 se = __ldg(&src_se4[g8 * 32 + lane]);
            const uint32_t se_w[4] = {se.x, se.y, se.z, se.w};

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
                    if constexpr (WITH_OUT) {
                        const bool is_out = (delta3 == 7u);
                        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_out);
                        if (mask != 0u) {
                            if (is_out) {
                                exp_sym = __ldg(&out_stream[out_pos + __popc(mask & lanemask_lt)]);
                            }
                            out_pos += __popc(mask);
                        }
                    }
                    // Midpoint BF16 reconstruction (mantissa midpoint 0x40 when normal)
                    const uint32_t mid_mant = (exp_sym != 0u) ? 0x40u : 0x00u;
                    bf[c] = static_cast<uint16_t>((sign << 15) | (static_cast<uint32_t>(exp_sym) << 7) | mid_mant);
                }

                const int global_row = tile_idx * 64 + w * 16 + g8 * 8 + r_sub;
                const bool valid = (global_row < S_kv);
                const uint32_t w01 = static_cast<uint32_t>(bf[0]) | (static_cast<uint32_t>(bf[1]) << 16);
                const uint32_t w23 = static_cast<uint32_t>(bf[2]) | (static_cast<uint32_t>(bf[3]) << 16);
                const float k0 = __uint_as_float(w01 << 16);
                const float k1 = __uint_as_float(w01 & 0xFFFF0000u);
                const float k2 = __uint_as_float(w23 << 16);
                const float k3 = __uint_as_float(w23 & 0xFFFF0000u);

                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    float d = fmaf(q_f[g][0], k0, fmaf(q_f[g][1], k1, fmaf(q_f[g][2], k2, q_f[g][3] * k3)));
                    d += __shfl_xor_sync(0xFFFFFFFFu, d, 16);
                    d += __shfl_xor_sync(0xFFFFFFFFu, d, 8);
                    d += __shfl_xor_sync(0xFFFFFFFFu, d, 4);
                    d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
                    d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
                    if (lane == 0 && valid) {
                        max_score = fmaxf(max_score, d);
                    }
                }
            }
        }
    };

    if (has_out) {
        run_loop(std::true_type{});
    } else {
        run_loop(std::false_type{});
    }

    __shared__ float warp_max[4];
    if (lane == 0) {
        warp_max[w] = max_score;
    }
    __syncthreads();
    if (tid == 0) {
        const float tile_max = fmaxf(fmaxf(warp_max[0], warp_max[1]), fmaxf(warp_max[2], warp_max[3]));
        page_scores[static_cast<int64_t>(bh_kv) * num_tiles + tile_idx] = tile_max;
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Host Launch Wrappers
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
    cudaStream_t stream) {
    if (B == 0 || H_q == 0 || H_kv == 0) return;
    const float sm_scale_log2e = sm_scale * LOG2_E;
    const int G = H_q / H_kv;
    dim3 grid(H_kv, B, num_splits);
    if (G == 1) uncompressed_decode_reg_kernel<1><<<grid, 128, 0, stream>>>(q, k, v, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
    else if (G == 2) uncompressed_decode_reg_kernel<2><<<grid, 128, 0, stream>>>(q, k, v, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
    else if (G == 4) uncompressed_decode_reg_kernel<4><<<grid, 128, 0, stream>>>(q, k, v, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
    else if (G == 8) uncompressed_decode_reg_kernel<8><<<grid, 128, 0, stream>>>(q, k, v, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
    launch_splitkv_combine(out_part, lse_part, out, B, H_q, 1, num_splits, stream);
}

template <int PROB_BITS>
void dispatch_fused_rans_decode_reg_p(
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
    float sm_scale_log2e,
    int num_splits,
    cudaStream_t stream) {
    const int G = H_q / H_kv;
    dim3 grid(H_kv, B, num_splits);
    if (G == 1) fused_rans_decode_reg_kernel<PROB_BITS, 1><<<grid, 128, 0, stream>>>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
    else if (G == 2) fused_rans_decode_reg_kernel<PROB_BITS, 2><<<grid, 128, 0, stream>>>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
    else if (G == 4) fused_rans_decode_reg_kernel<PROB_BITS, 4><<<grid, 128, 0, stream>>>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
    else if (G == 8) fused_rans_decode_reg_kernel<PROB_BITS, 8><<<grid, 128, 0, stream>>>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
}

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
    cudaStream_t stream) {
    if (B == 0 || H_q == 0 || H_kv == 0) return;
    const float sm_scale_log2e = sm_scale * LOG2_E;
    if (prob_bits == 9) {
        dispatch_fused_rans_decode_reg_p<9>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits, stream);
    } else {
        dispatch_fused_rans_decode_reg_p<10>(q, k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits, stream);
    }
    launch_splitkv_combine(out_part, lse_part, out, B, H_q, 1, num_splits, stream);
}

void launch_bp_compact_outliers(
    const uint8_t* scratch_outliers,
    const int64_t* outlier_offsets,
    int B,
    int H_kv,
    int num_tiles,
    uint8_t* outlier_exps,
    cudaStream_t stream) {
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    bp_compact_outliers_kernel<<<grid, 128, 0, stream>>>(
        scratch_outliers, outlier_offsets, B, H_kv, num_tiles, outlier_exps);
}

void launch_bp4_compress_1pass(
    const __nv_bfloat16* kv,
    int B,
    int H_kv,
    int S_kv,
    uint32_t* base_exp,
    uint32_t* raw_lo,
    uint32_t* exp4_packed,
    int64_t* outlier_counts,
    uint8_t* scratch_outliers,
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    bp4_compress_1pass_kernel<false><<<grid, 128, 0, stream>>>(
        kv, B, H_kv, S_kv, base_exp, raw_lo, exp4_packed,
        outlier_counts, scratch_outliers, nullptr, nullptr, nullptr);
}

void launch_bp4_compress_atomic(
    const __nv_bfloat16* kv,
    int B,
    int H_kv,
    int S_kv,
    uint32_t* base_exp,
    uint32_t* raw_lo,
    uint32_t* exp4_packed,
    uint8_t* outlier_exps,
    int64_t* outlier_meta,
    uint64_t* global_cursor,
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    cudaMemsetAsync(global_cursor, 0, sizeof(uint64_t), stream);
    dim3 grid(num_tiles, B * H_kv);
    bp4_compress_1pass_kernel<true><<<grid, 128, 0, stream>>>(
        kv, B, H_kv, S_kv, base_exp, raw_lo, exp4_packed,
        nullptr, nullptr, outlier_exps, outlier_meta, global_cursor);
}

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
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    bp4_decompress_kernel<false><<<grid, 128, 0, stream>>>(
        base_exp, raw_lo, exp4_packed, outlier_exps, outlier_offsets, B, H_kv, S_kv, kv_out);
}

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
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    bp4_decompress_kernel<true><<<grid, 128, 0, stream>>>(
        base_exp, raw_lo, exp4_packed, outlier_exps, outlier_meta, B, H_kv, S_kv, kv_out);
}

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
    cudaStream_t stream) {
    if (B == 0 || H_q == 0 || H_kv == 0) return;
    const float sm_scale_log2e = sm_scale * LOG2_E;
    const int G = H_q / H_kv;
    const bool split_q = (G == 8) && (B * H_kv <= 16);
    dim3 grid(H_kv, B, num_splits);
    dim3 grid8(H_kv * 2, B, num_splits);
    if (packed_meta) {
        if (G == 1) fused_bp4_decode_reg_kernel<1, true, 1><<<grid, 128, 0, stream>>>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_offs, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
        else if (G == 2) fused_bp4_decode_reg_kernel<2, true, 1><<<grid, 128, 0, stream>>>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_offs, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
        else if (G == 4) fused_bp4_decode_reg_kernel<4, true, 1><<<grid, 128, 0, stream>>>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_offs, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
        else if (G == 8) {
            if (split_q) {
                fused_bp4_decode_reg_kernel<4, true, 2><<<grid8, 128, 0, stream>>>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_offs, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
            } else {
                fused_bp4_decode_reg_kernel<8, true, 1><<<grid, 128, 0, stream>>>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_offs, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
            }
        }
    } else {
        if (G == 1) fused_bp4_decode_reg_kernel<1, false, 1><<<grid, 128, 0, stream>>>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_offs, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
        else if (G == 2) fused_bp4_decode_reg_kernel<2, false, 1><<<grid, 128, 0, stream>>>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_offs, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
        else if (G == 4) fused_bp4_decode_reg_kernel<4, false, 1><<<grid, 128, 0, stream>>>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_offs, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
        else if (G == 8) {
            if (split_q) {
                fused_bp4_decode_reg_kernel<4, false, 2><<<grid8, 128, 0, stream>>>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_offs, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
            } else {
                fused_bp4_decode_reg_kernel<8, false, 1><<<grid, 128, 0, stream>>>(q, k_base, k_raw_lo, k_exp4, k_out_exps, k_out_offs, v_base, v_raw_lo, v_exp4, v_out_exps, v_out_offs, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
            }
        }
    }
    launch_splitkv_combine(out_part, lse_part, out, B, H_q, 1, num_splits, stream);
}

void launch_bp3_compress_1pass(
    const __nv_bfloat16* kv,
    int B,
    int H_kv,
    int S_kv,
    uint32_t* base_exp,
    uint32_t* sign_exp4,
    uint32_t* mant7,
    int64_t* outlier_counts,
    uint8_t* scratch_outliers,
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    bp3_compress_1pass_kernel<false><<<grid, 128, 0, stream>>>(
        kv, B, H_kv, S_kv, base_exp, sign_exp4, mant7,
        outlier_counts, scratch_outliers, nullptr, nullptr, nullptr);
}

void launch_bp3_compress_atomic(
    const __nv_bfloat16* kv,
    int B,
    int H_kv,
    int S_kv,
    uint32_t* base_exp,
    uint32_t* sign_exp4,
    uint32_t* mant7,
    uint8_t* outlier_exps,
    int64_t* outlier_meta,
    uint64_t* global_cursor,
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    cudaMemsetAsync(global_cursor, 0, sizeof(uint64_t), stream);
    dim3 grid(num_tiles, B * H_kv);
    bp3_compress_1pass_kernel<true><<<grid, 128, 0, stream>>>(
        kv, B, H_kv, S_kv, base_exp, sign_exp4, mant7,
        nullptr, nullptr, outlier_exps, outlier_meta, global_cursor);
}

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
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    bp3_decompress_kernel<false><<<grid, 128, 0, stream>>>(
        base_exp, sign_exp4, mant7, outlier_exps, outlier_offsets, B, H_kv, S_kv, kv_out);
}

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
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    bp3_decompress_kernel<true><<<grid, 128, 0, stream>>>(
        base_exp, sign_exp4, mant7, outlier_exps, outlier_meta, B, H_kv, S_kv, kv_out);
}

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
    const int32_t* selected_tiles,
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
    cudaStream_t stream) {
    if (B == 0 || H_q == 0 || H_kv == 0) return;
    const float sm_scale_log2e = sm_scale * LOG2_E;
    const int G = H_q / H_kv;
    const bool split_q = (G == 8) && (B * H_kv <= 16);
    dim3 grid(H_kv, B, num_splits);
    dim3 grid8(H_kv * 2, B, num_splits);
    if (packed_meta) {
        if (G == 1) fused_bp3_decode_reg_kernel<1, true, 1><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_mant7, k_out_exps, k_out_offs, v_base, v_se4, v_mant7, v_out_exps, v_out_offs, selected_tiles, num_selected_tiles, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
        else if (G == 2) fused_bp3_decode_reg_kernel<2, true, 1><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_mant7, k_out_exps, k_out_offs, v_base, v_se4, v_mant7, v_out_exps, v_out_offs, selected_tiles, num_selected_tiles, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
        else if (G == 4) fused_bp3_decode_reg_kernel<4, true, 1><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_mant7, k_out_exps, k_out_offs, v_base, v_se4, v_mant7, v_out_exps, v_out_offs, selected_tiles, num_selected_tiles, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
        else if (G == 8) {
            if (split_q) {
                fused_bp3_decode_reg_kernel<4, true, 2><<<grid8, 128, 0, stream>>>(q, k_base, k_se4, k_mant7, k_out_exps, k_out_offs, v_base, v_se4, v_mant7, v_out_exps, v_out_offs, selected_tiles, num_selected_tiles, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
            } else {
                fused_bp3_decode_reg_kernel<8, true, 1><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_mant7, k_out_exps, k_out_offs, v_base, v_se4, v_mant7, v_out_exps, v_out_offs, selected_tiles, num_selected_tiles, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
            }
        }
    } else {
        if (G == 1) fused_bp3_decode_reg_kernel<1, false, 1><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_mant7, k_out_exps, k_out_offs, v_base, v_se4, v_mant7, v_out_exps, v_out_offs, selected_tiles, num_selected_tiles, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
        else if (G == 2) fused_bp3_decode_reg_kernel<2, false, 1><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_mant7, k_out_exps, k_out_offs, v_base, v_se4, v_mant7, v_out_exps, v_out_offs, selected_tiles, num_selected_tiles, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
        else if (G == 4) fused_bp3_decode_reg_kernel<4, false, 1><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_mant7, k_out_exps, k_out_offs, v_base, v_se4, v_mant7, v_out_exps, v_out_offs, selected_tiles, num_selected_tiles, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
        else if (G == 8) {
            if (split_q) {
                fused_bp3_decode_reg_kernel<4, false, 2><<<grid8, 128, 0, stream>>>(q, k_base, k_se4, k_mant7, k_out_exps, k_out_offs, v_base, v_se4, v_mant7, v_out_exps, v_out_offs, selected_tiles, num_selected_tiles, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
            } else {
                fused_bp3_decode_reg_kernel<8, false, 1><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_mant7, k_out_exps, k_out_offs, v_base, v_se4, v_mant7, v_out_exps, v_out_offs, selected_tiles, num_selected_tiles, out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
            }
        }
    }
    launch_splitkv_combine(out_part, lse_part, out, B, H_q, 1, num_splits, stream);
}

void launch_bp3_score_pages(
    const __nv_bfloat16* q,
    const uint32_t* k_base,
    const uint32_t* k_se4,
    const uint8_t* k_out_exps,
    const int64_t* k_out_offs,
    bool packed_meta,
    float* page_scores,
    int B,
    int H_q,
    int H_kv,
    int S_kv,
    float sm_scale,
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B == 0 || H_q == 0 || H_kv == 0 || num_tiles == 0) return;
    const int G = H_q / H_kv;
    dim3 grid(num_tiles, H_kv, B);
    if (packed_meta) {
        if (G == 1) bp3_score_pages_kernel<1, true><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_out_exps, k_out_offs, page_scores, B, H_q, H_kv, S_kv, sm_scale);
        else if (G == 2) bp3_score_pages_kernel<2, true><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_out_exps, k_out_offs, page_scores, B, H_q, H_kv, S_kv, sm_scale);
        else if (G == 4) bp3_score_pages_kernel<4, true><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_out_exps, k_out_offs, page_scores, B, H_q, H_kv, S_kv, sm_scale);
        else if (G == 8) bp3_score_pages_kernel<8, true><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_out_exps, k_out_offs, page_scores, B, H_q, H_kv, S_kv, sm_scale);
    } else {
        if (G == 1) bp3_score_pages_kernel<1, false><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_out_exps, k_out_offs, page_scores, B, H_q, H_kv, S_kv, sm_scale);
        else if (G == 2) bp3_score_pages_kernel<2, false><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_out_exps, k_out_offs, page_scores, B, H_q, H_kv, S_kv, sm_scale);
        else if (G == 4) bp3_score_pages_kernel<4, false><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_out_exps, k_out_offs, page_scores, B, H_q, H_kv, S_kv, sm_scale);
        else if (G == 8) bp3_score_pages_kernel<8, false><<<grid, 128, 0, stream>>>(q, k_base, k_se4, k_out_exps, k_out_offs, page_scores, B, H_q, H_kv, S_kv, sm_scale);
    }
}

}  // namespace zipcake_ans_fa2

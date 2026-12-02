#include "kernels.h"
#include "ans_common.cuh"

#include <type_traits>

namespace zipcake_ans_fa2 {

namespace {

// ---------------------------------------------------------------------------
// Shared Decode-Reg Helpers (D = 128, S_q = 1, 4 warps = 128 threads/CTA)
// ---------------------------------------------------------------------------
template <int G>
struct AsymOobSmem {
    float o[4][G][FA_HD];
    union {
        float scores[4][G][16];
        float lse[4][G];
    } tail;
};

template <int G>
__device__ __forceinline__ void asym_load_q_f32_scaled(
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
        const uint64_t q64 = __ldg(reinterpret_cast<const uint64_t*>(
            q + q_base + static_cast<int64_t>(g) * FA_HD));
        const uint32_t w01 = static_cast<uint32_t>(q64 & 0xFFFFFFFFu);
        const uint32_t w23 = static_cast<uint32_t>(q64 >> 32);
        q_f[g][0] = __uint_as_float(w01 << 16) * scale;
        q_f[g][1] = __uint_as_float(w01 & 0xFFFF0000u) * scale;
        q_f[g][2] = __uint_as_float(w23 << 16) * scale;
        q_f[g][3] = __uint_as_float(w23 & 0xFFFF0000u) * scale;
    }
}

template <int G, int BATCH>
__device__ __forceinline__ void asym_batch_reduce_qk_scores(
    int w,
    int lane,
    int tile_row_base,
    int r_local_base,
    int S_kv,
    float (&d)[BATCH][G],
    float (*smem_scores)[G][16]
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
                smem_scores[w][g][r_local] = valid ? d[rb][g] : -INFINITY;
            }
        }
    }
}

template <int G>
__device__ __forceinline__ void asym_update_softmax_16(
    int w,
    int lane,
    float (*smem_scores)[G][16],
    float (&m_w)[G],
    float (&l_w)[G],
    float (&o_acc)[G][4]
) {
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float s = (lane < 16) ? smem_scores[w][g][lane] : -INFINITY;
        float mt = s;
        mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 8));
        mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 4));
        mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 2));
        mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 1));
        mt = __shfl_sync(0xFFFFFFFFu, mt, 0);

        const float m_new = fmaxf(m_w[g], mt);
        const float alpha = (m_w[g] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2f(m_w[g] - m_new);

        o_acc[g][0] *= alpha;
        o_acc[g][1] *= alpha;
        o_acc[g][2] *= alpha;
        o_acc[g][3] *= alpha;

        float p = 0.0f;
        if (lane < 16) {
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
__device__ __forceinline__ void asym_accum_pv_row_f32(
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
__device__ __forceinline__ void asym_reduce_warps_and_write(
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
    AsymOobSmem<G>& smem,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ out_part,
    float* __restrict__ lse_part
) {
    __syncthreads();
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float inv_l = (l_w[g] > 0.0f) ? (1.0f / l_w[g]) : 0.0f;
        smem.o[w][g][lane * 4 + 0] = o_acc[g][0] * inv_l;
        smem.o[w][g][lane * 4 + 1] = o_acc[g][1] * inv_l;
        smem.o[w][g][lane * 4 + 2] = o_acc[g][2] * inv_l;
        smem.o[w][g][lane * 4 + 3] = o_acc[g][3] * inv_l;
        if (lane == 0) {
            smem.tail.lse[w][g] = (l_w[g] > 0.0f) ? (m_w[g] + log2f(l_w[g])) : -INFINITY;
        }
    }
    __syncthreads();

    const int d = threadIdx.x;
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float lse0 = smem.tail.lse[0][g];
        const float lse1 = smem.tail.lse[1][g];
        const float lse2 = smem.tail.lse[2][g];
        const float lse3 = smem.tail.lse[3][g];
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
                    w0 * smem.o[0][g][d] +
                    w1 * smem.o[1][g][d] +
                    w2 * smem.o[2][g][d] +
                    w3 * smem.o[3][g][d];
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

__device__ __forceinline__ void asym_split_tile_range(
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
// 1-Pass Calibration Kernels (Zero GMEM Scratch, Width-8 / Top-8 OOB)
// ---------------------------------------------------------------------------
// Grid: dim3(8, B * H_kv), Block: 256
__global__ void asym3b_calibrate_headbase_kernel(
    const __nv_bfloat16* __restrict__ kv,  // [B, H_kv, S_kv, 128]
    int B,
    int H_kv,
    int S_kv,
    uint32_t* __restrict__ head_base       // [B, H_kv, 32]
) {
    const int col_grp = blockIdx.x;  // 0..7 (16 channels per CTA)
    const int bh = blockIdx.y;
    if (bh >= B * H_kv || col_grp >= 8) return;

    const int tid = threadIdx.x;
    const int c_loc = tid & 15;
    const int r_grp = tid >> 4;  // 0..15

    __shared__ uint32_t smem_hist[256][17];
    __shared__ uint8_t smem_best[16];

    for (int i = tid; i < 256 * 17; i += 256) {
        reinterpret_cast<uint32_t*>(smem_hist)[i] = 0u;
    }
    __syncthreads();

    const __nv_bfloat16* __restrict__ head_kv = kv + static_cast<int64_t>(bh) * S_kv * FA_HD;
    const int col = col_grp * 16 + c_loc;
    for (int r = r_grp; r < S_kv; r += 16) {
        const uint16_t u = bf16_to_u16(__ldg(&head_kv[static_cast<int64_t>(r) * FA_HD + col]));
        const uint8_t exp_sym = static_cast<uint8_t>((u >> 7) & 0xFFu);
        atomicAdd(&smem_hist[exp_sym][c_loc], 1u);
    }
    __syncthreads();

    if (tid < 16) {
        uint32_t win = 0u;
        uint32_t best_sum = 0u;
        uint8_t best_b = 0u;
        #pragma unroll 1
        for (int e = 0; e < 256; ++e) {
            win += smem_hist[e][tid];
            if (e >= 8) {
                win -= smem_hist[e - 8][tid];
            }
            if (win > best_sum) {
                best_sum = win;
                best_b = static_cast<uint8_t>(e);
            }
        }
        smem_best[tid] = best_b;
    }
    __syncthreads();

    if (tid < 4) {
        const uint32_t b_packed =
            static_cast<uint32_t>(smem_best[tid * 4 + 0]) |
            (static_cast<uint32_t>(smem_best[tid * 4 + 1]) << 8) |
            (static_cast<uint32_t>(smem_best[tid * 4 + 2]) << 16) |
            (static_cast<uint32_t>(smem_best[tid * 4 + 3]) << 24);
        head_base[static_cast<int64_t>(bh) * 32 + col_grp * 4 + tid] = b_packed;
    }
}

// Grid: dim3(B * H_kv), Block: 256 (8 warps)
__global__ void asym3b_calibrate_dict3b_kernel(
    const __nv_bfloat16* __restrict__ kv,  // [B, H_kv, S_kv, 128]
    int B,
    int H_kv,
    int S_kv,
    uint32_t* __restrict__ head_dict,      // [B, H_kv, 2]
    uint8_t* __restrict__ enc_lut          // [B, H_kv, 256]
) {
    const int bh = blockIdx.x;
    if (bh >= B * H_kv) return;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t smem_hist[8][256];
    __shared__ uint64_t red_max[8];
    __shared__ uint8_t smem_dict[8];

    for (int i = tid; i < 8 * 256; i += 256) {
        (&smem_hist[0][0])[i] = 0u;
    }
    __syncthreads();

    const uint64_t* __restrict__ head_u64 =
        reinterpret_cast<const uint64_t*>(kv + static_cast<int64_t>(bh) * S_kv * FA_HD);
    const int64_t total_u64 = static_cast<int64_t>(S_kv) * 32;
    for (int64_t idx = tid; idx < total_u64; idx += 256) {
        const uint64_t u64 = __ldg(&head_u64[idx]);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint16_t u = static_cast<uint16_t>((u64 >> (16 * c)) & 0xFFFFu);
            const uint8_t exp_sym = static_cast<uint8_t>((u >> 7) & 0xFFu);
            atomicAdd(&smem_hist[w][exp_sym], 1u);
        }
    }
    __syncthreads();

    uint32_t my_cnt = 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        my_cnt += smem_hist[k][tid];
    }
    uint8_t* __restrict__ head_lut = enc_lut + static_cast<int64_t>(bh) * 256;
    head_lut[tid] = 8u;

    bool active = true;
    for (int rank = 0; rank < 8; ++rank) {
        uint64_t key = active
            ? (((static_cast<uint64_t>(my_cnt) + 1ULL) << 8) | static_cast<uint64_t>(255 - tid))
            : 0ULL;

        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) {
            const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, key, sh);
            if (other > key) key = other;
        }
        if (lane == 0) {
            red_max[w] = key;
        }
        __syncthreads();

        if (w == 0) {
            uint64_t gkey = (lane < 8) ? red_max[lane] : 0ULL;
            #pragma unroll
            for (int sh = 4; sh >= 1; sh >>= 1) {
                const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, gkey, sh);
                if (other > gkey) gkey = other;
            }
            if (lane == 0) {
                red_max[0] = gkey;
                smem_dict[rank] = static_cast<uint8_t>(255 - static_cast<int>(gkey & 0xFFu));
            }
        }
        __syncthreads();

        const int winner_sym = static_cast<int>(smem_dict[rank]);
        if (tid == winner_sym) {
            active = false;
            head_lut[tid] = static_cast<uint8_t>(rank);
        }
    }
    __syncthreads();

    if (tid == 0) {
        // Place smallest exponent of Top-8 at index 7 as the tiny OOB placeholder
        int min_idx = 0;
        for (int k = 1; k < 8; ++k) {
            if (smem_dict[k] < smem_dict[min_idx]) {
                min_idx = k;
            }
        }
        if (min_idx != 7) {
            const uint8_t sym_min = smem_dict[min_idx];
            const uint8_t sym_7 = smem_dict[7];
            smem_dict[min_idx] = sym_7;
            smem_dict[7] = sym_min;
            head_lut[sym_7] = static_cast<uint8_t>(min_idx);
            head_lut[sym_min] = 7u;
        }

        const uint32_t d_lo =
            static_cast<uint32_t>(smem_dict[0]) |
            (static_cast<uint32_t>(smem_dict[1]) << 8) |
            (static_cast<uint32_t>(smem_dict[2]) << 16) |
            (static_cast<uint32_t>(smem_dict[3]) << 24);
        const uint32_t d_hi =
            static_cast<uint32_t>(smem_dict[4]) |
            (static_cast<uint32_t>(smem_dict[5]) << 8) |
            (static_cast<uint32_t>(smem_dict[6]) << 16) |
            (static_cast<uint32_t>(smem_dict[7]) << 24);
        head_dict[static_cast<int64_t>(bh) * 2 + 0] = d_lo;
        head_dict[static_cast<int64_t>(bh) * 2 + 1] = d_hi;
    }
}

// ---------------------------------------------------------------------------
// Unified Byte-Aligned 3-bit OOB Compressor (IS_DICT=false: Width-8, true: Top-8)
// ---------------------------------------------------------------------------
template <bool IS_DICT>
__global__ void asym3b_compress_atomic_kernel(
    const __nv_bfloat16* __restrict__ kv_data,  // [B, H_kv, S_kv, 128]
    const uint32_t* __restrict__ head_meta,     // [B, H_kv, 32] (!IS_DICT) or [B, H_kv, 2] (IS_DICT)
    const uint8_t* __restrict__ enc_lut,        // [B, H_kv, 256] (IS_DICT) or nullptr
    int B,
    int H_kv,
    int S_kv,
    uint32_t* __restrict__ raw_lo,              // [num_wt, 4, 32, 4]
    uint32_t* __restrict__ exp3_packed,         // [num_wt, 2, 3, 32]
    uint32_t* __restrict__ outlier_oob,         // [<= num_wt * 2048] (col[7] | r_local[4] | true_u16[16])
    int64_t* __restrict__ outlier_meta,         // [num_wt]
    uint64_t* __restrict__ global_cursor        // [1]
) {
    const int tile_idx = blockIdx.x;
    const int bh = blockIdx.y;
    const int num_tiles = gridDim.x;
    if (bh >= B * H_kv || tile_idx >= num_tiles) return;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint8_t smem_lut[256];
    __shared__ uint32_t warp_out[4][2048];

    uint8_t b_arr[4] = {0u, 0u, 0u, 0u};
    if constexpr (IS_DICT) {
        (void)head_meta;
        (void)b_arr;
        const uint8_t* __restrict__ lut_bh = enc_lut + static_cast<int64_t>(bh) * 256;
        for (int i = tid; i < 256; i += 128) {
            smem_lut[i] = __ldg(&lut_bh[i]);
        }
        __syncthreads();
    } else {
        (void)enc_lut;
        const uint32_t b_packed = __ldg(&head_meta[static_cast<int64_t>(bh) * 32 + lane]);
        b_arr[0] = static_cast<uint8_t>(b_packed & 0xFFu);
        b_arr[1] = static_cast<uint8_t>((b_packed >> 8) & 0xFFu);
        b_arr[2] = static_cast<uint8_t>((b_packed >> 16) & 0xFFu);
        b_arr[3] = static_cast<uint8_t>(b_packed >> 24);
    }

    const __nv_bfloat16* __restrict__ head_kv = kv_data + static_cast<int64_t>(bh) * S_kv * FA_HD;
    const int64_t wt = (static_cast<int64_t>(bh) * num_tiles + tile_idx) * 4 + w;
    const uint32_t lanemask_lt = (1u << lane) - 1u;
    int out_pos = 0;

    uint4* __restrict__ dst_raw = reinterpret_cast<uint4*>(raw_lo) + wt * 4 * 32;

    #pragma unroll 1
    for (int g8 = 0; g8 < 2; ++g8) {
        uint32_t w0 = 0u, w1 = 0u, w2 = 0u;

        #pragma unroll
        for (int h4 = 0; h4 < 2; ++h4) {
            uint32_t rlo_words[4];

            #pragma unroll
            for (int r4 = 0; r4 < 4; ++r4) {
                const int r_local8 = h4 * 4 + r4;
                const int r_local = g8 * 8 + r_local8;
                const int tile_row = w * 16 + r_local;
                const int global_row = tile_idx * 64 + tile_row;
                uint64_t u64 = 0ULL;
                const bool valid = (global_row < S_kv);
                if (valid) {
                    u64 = __ldg(reinterpret_cast<const uint64_t*>(
                        head_kv + static_cast<int64_t>(global_row) * FA_HD + lane * 4));
                }

                uint32_t raw4 = 0u;
                uint32_t idx12 = 0u;

                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint16_t u = static_cast<uint16_t>((u64 >> (16 * c)) & 0xFFFFu);
                    uint8_t exp_sym, raw_byte;
                    bf16_split_u16(u, exp_sym, raw_byte);

                    uint32_t idx3 = 0u;
                    bool is_out = false;
                    if (valid) {
                        if constexpr (IS_DICT) {
                            const uint32_t lut_v = static_cast<uint32_t>(smem_lut[exp_sym]);
                            is_out = (lut_v >= 8u);
                            idx3 = is_out ? 7u : lut_v;
                        } else {
                            const uint8_t base = b_arr[c];
                            const bool in_win = (exp_sym <= base) && ((base - exp_sym) < 8u);
                            is_out = !in_win;
                            idx3 = in_win ? static_cast<uint32_t>(base - exp_sym)
                                          : static_cast<uint32_t>((base >= 7u) ? 7u : base);
                        }
                    }

                    // Outliers emit a tiny zero-raw placeholder so the main SWAR loop runs 100% branchless
                    const uint8_t stored_raw = is_out ? 0u : raw_byte;
                    raw4 |= (static_cast<uint32_t>(stored_raw) << (8 * c));
                    idx12 |= (idx3 << (3 * c));

                    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_out);
                    if (mask != 0u) {
                        const int off = __popc(mask & lanemask_lt);
                        if (is_out) {
                            const uint32_t col = static_cast<uint32_t>(lane * 4 + c);
                            const uint32_t oob_entry =
                                col |
                                (static_cast<uint32_t>(r_local) << 7) |
                                (static_cast<uint32_t>(u) << 16);
                            warp_out[w][out_pos + off] = oob_entry;
                        }
                        out_pos += __popc(mask);
                    }
                }
                rlo_words[r4] = raw4;

                if (r_local8 == 0) {
                    w0 |= idx12;
                } else if (r_local8 == 1) {
                    w0 |= (idx12 << 12);
                } else if (r_local8 == 2) {
                    w0 |= (idx12 << 24);
                    w1 |= (idx12 >> 8);
                } else if (r_local8 == 3) {
                    w1 |= (idx12 << 4);
                } else if (r_local8 == 4) {
                    w1 |= (idx12 << 16);
                } else if (r_local8 == 5) {
                    w1 |= (idx12 << 28);
                    w2 |= (idx12 >> 4);
                } else if (r_local8 == 6) {
                    w2 |= (idx12 << 8);
                } else {
                    w2 |= (idx12 << 20);
                }
            }

            dst_raw[(g8 * 2 + h4) * 32 + lane] =
                make_uint4(rlo_words[0], rlo_words[1], rlo_words[2], rlo_words[3]);
        }

        const int64_t e_base = (wt * 2 + g8) * 3 * 32 + lane;
        exp3_packed[e_base] = w0;
        exp3_packed[e_base + 32] = w1;
        exp3_packed[e_base + 64] = w2;
    }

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
        uint32_t* __restrict__ dst = outlier_oob + my_off;
        for (int i = lane; i < out_pos; i += 32) {
            dst[i] = warp_out[w][i];
        }
    }
}

// ---------------------------------------------------------------------------
// 100% Zero-Branch SWAR Row Decoder (V5.3 Asym3b-OOB)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t asym3b_unpack_idx12(uint32_t w0, uint32_t w1, uint32_t w2, int r_local8) {
    switch (r_local8) {
        case 0: return w0 & 0xFFFu;
        case 1: return (w0 >> 12) & 0xFFFu;
        case 2: return __funnelshift_r(w0, w1, 24) & 0xFFFu;
        case 3: return (w1 >> 4) & 0xFFFu;
        case 4: return (w1 >> 16) & 0xFFFu;
        case 5: return __funnelshift_r(w1, w2, 28) & 0xFFFu;
        case 6: return (w2 >> 8) & 0xFFFu;
        default: return (w2 >> 20) & 0xFFFu;
    }
}

template <bool IS_DICT>
__device__ __forceinline__ void asym3b_decode_row_swar_fast(
    int r_local8,
    uint32_t meta0,
    uint32_t meta1,
    uint32_t raw4,
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t& bf01,
    uint32_t& bf23
) {
    const uint32_t idx12 = asym3b_unpack_idx12(w0, w1, w2, r_local8);

    uint32_t exp4;
    if constexpr (IS_DICT) {
        const uint32_t sel =
            (idx12 & 0x007u) |
            ((idx12 & 0x038u) << 1) |
            ((idx12 & 0x1C0u) << 2) |
            ((idx12 & 0xE00u) << 3);
        exp4 = __byte_perm(meta0, meta1, sel);
    } else {
        (void)meta1;
        const uint32_t d_u32 =
            (idx12 & 0x007u) |
            ((idx12 & 0x038u) << 5) |
            ((idx12 & 0x1C0u) << 10) |
            ((idx12 & 0xE00u) << 15);
        exp4 = meta0 - d_u32;
    }

    const uint32_t r01 = __byte_perm(raw4, exp4, 0x5140u);
    const uint32_t r23 = __byte_perm(raw4, exp4, 0x7362u);
    bf01 = ((r01 >> 1) & 0x7FFF7FFFu) | ((r01 & 0x00010001u) << 15);
    bf23 = ((r23 >> 1) & 0x7FFF7FFFu) | ((r23 & 0x00010001u) << 15);
}

template <bool IS_DICT>
__device__ __forceinline__ void asym3b_load_head_meta(
    const uint32_t* __restrict__ head_meta,
    int bh_idx,
    int lane,
    uint32_t& meta0,
    uint32_t& meta1
) {
    if constexpr (IS_DICT) {
        (void)lane;
        const uint2 md = __ldg(reinterpret_cast<const uint2*>(head_meta) + bh_idx);
        meta0 = md.x;
        meta1 = md.y;
    } else {
        meta0 = __ldg(&head_meta[static_cast<int64_t>(bh_idx) * 32 + lane]);
        meta1 = 0u;
    }
}

// ---------------------------------------------------------------------------
// Zero-SMEM Standalone Bit-Exact Decompressor
// ---------------------------------------------------------------------------
template <bool IS_DICT>
__global__ void asym3b_decompress_kernel(
    const uint32_t* __restrict__ head_meta,
    const uint32_t* __restrict__ raw_lo,
    const uint32_t* __restrict__ exp3_packed,
    const uint32_t* __restrict__ outlier_oob,
    const int64_t* __restrict__ outlier_meta,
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

    uint32_t meta0, meta1;
    asym3b_load_head_meta<IS_DICT>(head_meta, bh, lane, meta0, meta1);

    const int64_t wt = (static_cast<int64_t>(bh) * num_tiles + tile_idx) * 4 + w;
    const uint4* __restrict__ src_raw = reinterpret_cast<const uint4*>(raw_lo) + wt * 4 * 32;
    uint16_t* __restrict__ head_out = reinterpret_cast<uint16_t*>(kv_out) + static_cast<int64_t>(bh) * S_kv * FA_HD;

    #pragma unroll 1
    for (int g8 = 0; g8 < 2; ++g8) {
        const int64_t e_base = (wt * 2 + g8) * 3 * 32 + lane;
        const uint32_t w0 = __ldg(&exp3_packed[e_base]);
        const uint32_t w1 = __ldg(&exp3_packed[e_base + 32]);
        const uint32_t w2 = __ldg(&exp3_packed[e_base + 64]);

        #pragma unroll
        for (int h4 = 0; h4 < 2; ++h4) {
            const uint4 rlo = __ldg(&src_raw[(g8 * 2 + h4) * 32 + lane]);
            const uint32_t rlo_w[4] = {rlo.x, rlo.y, rlo.z, rlo.w};

            #pragma unroll
            for (int r4 = 0; r4 < 4; ++r4) {
                uint32_t bf01, bf23;
                asym3b_decode_row_swar_fast<IS_DICT>(
                    h4 * 4 + r4, meta0, meta1, rlo_w[r4], w0, w1, w2, bf01, bf23);
                const int global_row = tile_idx * 64 + w * 16 + g8 * 8 + h4 * 4 + r4;
                if (global_row < S_kv) {
                    const uint64_t packed = static_cast<uint64_t>(bf01) | (static_cast<uint64_t>(bf23) << 32);
                    *reinterpret_cast<uint64_t*>(
                        head_out + static_cast<int64_t>(global_row) * FA_HD + lane * 4) = packed;
                }
            }
        }
    }

    __syncwarp();
    const uint64_t meta = static_cast<uint64_t>(__ldg(&outlier_meta[wt]));
    const int out_cnt = static_cast<int>(meta & 0xFFFFu);
    if (out_cnt > 0) {
        const uint32_t* __restrict__ out_stream = outlier_oob + static_cast<int64_t>(meta >> 16);
        const int warp_row_base = tile_idx * 64 + w * 16;
        for (int i = lane; i < out_cnt; i += 32) {
            const uint32_t entry = __ldg(&out_stream[i]);
            const int col = static_cast<int>(entry & 0x7Fu);
            const int r_local = static_cast<int>((entry >> 7) & 0xFu);
            const uint16_t true_u16 = static_cast<uint16_t>(entry >> 16);
            const int global_row = warp_row_base + r_local;
            if (global_row < S_kv) {
                head_out[static_cast<int64_t>(global_row) * FA_HD + col] = true_u16;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-Branch SWAR Main Loop + Out-of-Band Residual Patch Kernels
// ---------------------------------------------------------------------------
template <int G, bool IS_DICT>
__device__ __forceinline__ void asym3b_qk_warp_tile(
    int w,
    int lane,
    int tile_idx,
    int bh_idx,
    int num_tiles,
    int S_kv,
    const uint32_t* __restrict__ head_meta,
    const uint32_t* __restrict__ raw_lo,
    const uint32_t* __restrict__ exp3_packed,
    const uint32_t* __restrict__ outlier_oob,
    const int64_t* __restrict__ outlier_meta,
    const float (&q_f)[G][4],
    float (*smem_scores)[G][16],
    float (&m_w)[G],
    float (&l_w)[G],
    float (&o_acc)[G][4]
) {
    uint32_t meta0, meta1;
    asym3b_load_head_meta<IS_DICT>(head_meta, bh_idx, lane, meta0, meta1);
    const int64_t wt = (static_cast<int64_t>(bh_idx) * num_tiles + tile_idx) * 4 + w;
    const uint4* __restrict__ src_raw = reinterpret_cast<const uint4*>(raw_lo) + wt * 4 * 32;

    constexpr int BATCH = (G <= 4) ? 4 : 2;
    constexpr int NUM_B = 4 / BATCH;

    #pragma unroll 1
    for (int g8 = 0; g8 < 2; ++g8) {
        const int64_t e_base = (wt * 2 + g8) * 3 * 32 + lane;
        const uint32_t w0 = __ldg(&exp3_packed[e_base]);
        const uint32_t w1 = __ldg(&exp3_packed[e_base + 32]);
        const uint32_t w2 = __ldg(&exp3_packed[e_base + 64]);

        #pragma unroll
        for (int h4 = 0; h4 < 2; ++h4) {
            const uint4 rlo = __ldg(&src_raw[(g8 * 2 + h4) * 32 + lane]);
            const uint32_t rlo_w[4] = {rlo.x, rlo.y, rlo.z, rlo.w};

            #pragma unroll
            for (int b_sub = 0; b_sub < NUM_B; ++b_sub) {
                float d[BATCH][G];
                #pragma unroll
                for (int rb = 0; rb < BATCH; ++rb) {
                    const int r4 = b_sub * BATCH + rb;
                    uint32_t bf01, bf23;
                    asym3b_decode_row_swar_fast<IS_DICT>(
                        h4 * 4 + r4, meta0, meta1, rlo_w[r4], w0, w1, w2, bf01, bf23);
                    const float k0 = __uint_as_float(bf01 << 16);
                    const float k1 = __uint_as_float(bf01 & 0xFFFF0000u);
                    const float k2 = __uint_as_float(bf23 << 16);
                    const float k3 = __uint_as_float(bf23 & 0xFFFF0000u);
                    #pragma unroll
                    for (int g = 0; g < G; ++g) {
                        d[rb][g] = fmaf(q_f[g][0], k0, fmaf(q_f[g][1], k1, fmaf(q_f[g][2], k2, q_f[g][3] * k3)));
                    }
                }
                const int r_local_base = g8 * 8 + h4 * 4 + b_sub * BATCH;
                const int tile_row_base = tile_idx * 64 + w * 16 + r_local_base;
                asym_batch_reduce_qk_scores<G, BATCH>(
                    w, lane, tile_row_base, r_local_base, S_kv, d, smem_scores);
            }
        }
    }

    __syncwarp();
    const uint64_t meta = static_cast<uint64_t>(__ldg(&outlier_meta[wt]));
    const int out_cnt = static_cast<int>(meta & 0xFFFFu);
    if (out_cnt > 0) {
        const uint32_t* __restrict__ out_stream = outlier_oob + static_cast<int64_t>(meta >> 16);
        for (int base_i = 0; base_i < out_cnt; base_i += 32) {
            const int i = base_i + lane;
            const bool active = (i < out_cnt);
            uint32_t entry = 0u;
            int col = 0;
            int r_local = 0;
            uint32_t true_u16 = 0u;
            if (active) {
                entry = __ldg(&out_stream[i]);
                col = static_cast<int>(entry & 0x7Fu);
                r_local = static_cast<int>((entry >> 7) & 0xFu);
                true_u16 = entry >> 16;
            }
            const int src_lane = col >> 2;
            const int c = col & 3;
            uint32_t ph_exp = 0u;
            if constexpr (IS_DICT) {
                (void)src_lane;
                (void)c;
                ph_exp = meta1 >> 24;
            } else {
                const uint32_t meta_col = __shfl_sync(0xFFFFFFFFu, meta0, src_lane);
                const uint32_t base_b = (meta_col >> (8 * c)) & 0xFFu;
                ph_exp = (base_b >= 7u) ? (base_b - 7u) : 0u;
            }
            const float diff_k = active
                ? (__uint_as_float(true_u16 << 16) - __uint_as_float(ph_exp << 23))
                : 0.0f;
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const float q0 = __shfl_sync(0xFFFFFFFFu, q_f[g][0], src_lane);
                const float q1 = __shfl_sync(0xFFFFFFFFu, q_f[g][1], src_lane);
                const float q2 = __shfl_sync(0xFFFFFFFFu, q_f[g][2], src_lane);
                const float q3 = __shfl_sync(0xFFFFFFFFu, q_f[g][3], src_lane);
                const float qv = (c < 2) ? ((c == 0) ? q0 : q1) : ((c == 2) ? q2 : q3);
                if (active) {
                    atomicAdd(&smem_scores[w][g][r_local], qv * diff_k);
                }
            }
        }
        __syncwarp();
    }

    asym_update_softmax_16<G>(w, lane, smem_scores, m_w, l_w, o_acc);
}

template <int G, bool IS_DICT>
__device__ __forceinline__ void asym3b_accum_v_warp_tile(
    int w,
    int lane,
    int tile_idx,
    int bh_idx,
    int num_tiles,
    int S_kv,
    const uint32_t* __restrict__ head_meta,
    const uint32_t* __restrict__ raw_lo,
    const uint32_t* __restrict__ exp3_packed,
    const uint32_t* __restrict__ outlier_oob,
    const int64_t* __restrict__ outlier_meta,
    const float (*smem_scores)[G][16],
    float (*smem_v_patch)[G][FA_HD],
    float (&o_acc)[G][4]
) {
    uint32_t meta0, meta1;
    asym3b_load_head_meta<IS_DICT>(head_meta, bh_idx, lane, meta0, meta1);
    const int64_t wt = (static_cast<int64_t>(bh_idx) * num_tiles + tile_idx) * 4 + w;
    const uint4* __restrict__ src_raw = reinterpret_cast<const uint4*>(raw_lo) + wt * 4 * 32;

    #pragma unroll 1
    for (int g8 = 0; g8 < 2; ++g8) {
        const int64_t e_base = (wt * 2 + g8) * 3 * 32 + lane;
        const uint32_t w0 = __ldg(&exp3_packed[e_base]);
        const uint32_t w1 = __ldg(&exp3_packed[e_base + 32]);
        const uint32_t w2 = __ldg(&exp3_packed[e_base + 64]);

        #pragma unroll
        for (int h4 = 0; h4 < 2; ++h4) {
            const uint4 rlo = __ldg(&src_raw[(g8 * 2 + h4) * 32 + lane]);
            const uint32_t rlo_w[4] = {rlo.x, rlo.y, rlo.z, rlo.w};

            #pragma unroll
            for (int r4 = 0; r4 < 4; ++r4) {
                uint32_t bf01, bf23;
                asym3b_decode_row_swar_fast<IS_DICT>(
                    h4 * 4 + r4, meta0, meta1, rlo_w[r4], w0, w1, w2, bf01, bf23);
                const int r_local = g8 * 8 + h4 * 4 + r4;
                const int global_row = tile_idx * 64 + w * 16 + r_local;
                if (global_row < S_kv) {
                    asym_accum_pv_row_f32<G>(bf01, bf23, w, r_local, smem_scores, o_acc);
                }
            }
        }
    }

    const uint64_t meta = static_cast<uint64_t>(__ldg(&outlier_meta[wt]));
    const int out_cnt = static_cast<int>(meta & 0xFFFFu);
    if (out_cnt > 0) {
        const uint32_t* __restrict__ out_stream = outlier_oob + static_cast<int64_t>(meta >> 16);
        uint32_t dirty_mask = 0u;
        for (int base_i = 0; base_i < out_cnt; base_i += 32) {
            const int i = base_i + lane;
            const bool active = (i < out_cnt);
            uint32_t entry = 0u;
            int col = 0;
            int r_local = 0;
            uint32_t true_u16 = 0u;
            if (active) {
                entry = __ldg(&out_stream[i]);
                col = static_cast<int>(entry & 0x7Fu);
                r_local = static_cast<int>((entry >> 7) & 0xFu);
                true_u16 = entry >> 16;
                dirty_mask |= (1u << (col >> 2));
            }
            const int src_lane = col >> 2;
            const int c = col & 3;
            uint32_t ph_exp = 0u;
            if constexpr (IS_DICT) {
                (void)src_lane;
                (void)c;
                ph_exp = meta1 >> 24;
            } else {
                const uint32_t meta_col = __shfl_sync(0xFFFFFFFFu, meta0, src_lane);
                const uint32_t base_b = (meta_col >> (8 * c)) & 0xFFu;
                ph_exp = (base_b >= 7u) ? (base_b - 7u) : 0u;
            }
            if (active) {
                const float diff_v = __uint_as_float(true_u16 << 16) - __uint_as_float(ph_exp << 23);
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float p = smem_scores[w][g][r_local];
                    atomicAdd(&smem_v_patch[w][g][col], p * diff_v);
                }
            }
        }
#if __CUDA_ARCH__ >= 800
        dirty_mask = __reduce_or_sync(0xFFFFFFFFu, dirty_mask);
#else
        dirty_mask |= __shfl_xor_sync(0xFFFFFFFFu, dirty_mask, 16);
        dirty_mask |= __shfl_xor_sync(0xFFFFFFFFu, dirty_mask, 8);
        dirty_mask |= __shfl_xor_sync(0xFFFFFFFFu, dirty_mask, 4);
        dirty_mask |= __shfl_xor_sync(0xFFFFFFFFu, dirty_mask, 2);
        dirty_mask |= __shfl_xor_sync(0xFFFFFFFFu, dirty_mask, 1);
#endif
        __syncwarp();
        if ((dirty_mask >> lane) & 1u) {
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float4* __restrict__ ptr = reinterpret_cast<float4*>(&smem_v_patch[w][g][lane * 4]);
                const float4 dv = *ptr;
                o_acc[g][0] += dv.x;
                o_acc[g][1] += dv.y;
                o_acc[g][2] += dv.z;
                o_acc[g][3] += dv.w;
                *ptr = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        __syncwarp();
    }
}

template <int G, bool K_IS_DICT, bool V_IS_DICT, int Q_GROUPS = 1>
__global__ __launch_bounds__(128, (G == 8) ? 3 : 5) void fused_asym3b_decode_reg_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint32_t* __restrict__ k_head_meta,
    const uint32_t* __restrict__ k_raw_lo,
    const uint32_t* __restrict__ k_exp3,
    const uint32_t* __restrict__ k_out_oob,
    const int64_t* __restrict__ k_out_meta,
    const uint32_t* __restrict__ v_head_meta,
    const uint32_t* __restrict__ v_raw_lo,
    const uint32_t* __restrict__ v_exp3,
    const uint32_t* __restrict__ v_out_oob,
    const int64_t* __restrict__ v_out_meta,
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
    alignas(16) __shared__ AsymOobSmem<G> smem;

    const int h_kv = (Q_GROUPS == 1) ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.x / Q_GROUPS);
    const int b = blockIdx.y;
    const int split_idx = blockIdx.z;
    if (b >= B || h_kv >= H_kv || split_idx >= num_splits) return;
    const int h_q_base = static_cast<int>(blockIdx.x) * G;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int bh_kv = b * H_kv + h_kv;

    float q_f[G][4];
    asym_load_q_f32_scaled<G>(q, b, h_q_base, H_q, lane, sm_scale_log2e, q_f);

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
        *reinterpret_cast<float4*>(&smem.o[w][g][lane * 4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncwarp();

    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    int tile_start, tile_end;
    asym_split_tile_range(num_tiles, split_idx, num_splits, tile_start, tile_end);

    for (int tile_idx = tile_start; tile_idx < tile_end; ++tile_idx) {
        asym3b_qk_warp_tile<G, K_IS_DICT>(
            w, lane, tile_idx, bh_kv, num_tiles, S_kv,
            k_head_meta, k_raw_lo, k_exp3, k_out_oob, k_out_meta,
            q_f, smem.tail.scores, m_w, l_w, o_acc);

        asym3b_accum_v_warp_tile<G, V_IS_DICT>(
            w, lane, tile_idx, bh_kv, num_tiles, S_kv,
            v_head_meta, v_raw_lo, v_exp3, v_out_oob, v_out_meta,
            smem.tail.scores, smem.o, o_acc);
    }

    asym_reduce_warps_and_write<G>(
        w, lane, b, h_q_base, H_q, split_idx, num_splits, o_acc, m_w, l_w, smem, out, out_part, lse_part);
}

template <bool K_IS_DICT, bool V_IS_DICT>
void dispatch_fused_asym3b_g(
    const __nv_bfloat16* q,
    const uint32_t* k_head_meta,
    const uint32_t* k_raw_lo,
    const uint32_t* k_exp3,
    const uint32_t* k_out_oob,
    const int64_t* k_out_meta,
    const uint32_t* v_head_meta,
    const uint32_t* v_raw_lo,
    const uint32_t* v_exp3,
    const uint32_t* v_out_oob,
    const int64_t* v_out_meta,
    __nv_bfloat16* out,
    float* out_part,
    float* lse_part,
    int B,
    int H_q,
    int H_kv,
    int S_kv,
    float sm_scale_log2e,
    int num_splits,
    cudaStream_t stream
) {
    const int G = H_q / H_kv;
    const bool split_q = (G == 8) && (B * H_kv <= 16);
    dim3 grid(H_kv, B, num_splits);
    dim3 grid8(H_kv * 2, B, num_splits);
    if (G == 1) {
        fused_asym3b_decode_reg_kernel<1, K_IS_DICT, V_IS_DICT, 1><<<grid, 128, 0, stream>>>(
            q, k_head_meta, k_raw_lo, k_exp3, k_out_oob, k_out_meta,
            v_head_meta, v_raw_lo, v_exp3, v_out_oob, v_out_meta,
            out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
    } else if (G == 2) {
        fused_asym3b_decode_reg_kernel<2, K_IS_DICT, V_IS_DICT, 1><<<grid, 128, 0, stream>>>(
            q, k_head_meta, k_raw_lo, k_exp3, k_out_oob, k_out_meta,
            v_head_meta, v_raw_lo, v_exp3, v_out_oob, v_out_meta,
            out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
    } else if (G == 4) {
        fused_asym3b_decode_reg_kernel<4, K_IS_DICT, V_IS_DICT, 1><<<grid, 128, 0, stream>>>(
            q, k_head_meta, k_raw_lo, k_exp3, k_out_oob, k_out_meta,
            v_head_meta, v_raw_lo, v_exp3, v_out_oob, v_out_meta,
            out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
    } else if (G == 8) {
        if (split_q) {
            fused_asym3b_decode_reg_kernel<4, K_IS_DICT, V_IS_DICT, 2><<<grid8, 128, 0, stream>>>(
                q, k_head_meta, k_raw_lo, k_exp3, k_out_oob, k_out_meta,
                v_head_meta, v_raw_lo, v_exp3, v_out_oob, v_out_meta,
                out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
        } else {
            fused_asym3b_decode_reg_kernel<8, K_IS_DICT, V_IS_DICT, 1><<<grid, 128, 0, stream>>>(
                q, k_head_meta, k_raw_lo, k_exp3, k_out_oob, k_out_meta,
                v_head_meta, v_raw_lo, v_exp3, v_out_oob, v_out_meta,
                out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits);
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Host Launch Wrappers
// ---------------------------------------------------------------------------
void launch_asym3b_calibrate_headbase(
    const __nv_bfloat16* kv,
    int B,
    int H_kv,
    int S_kv,
    uint32_t* head_base,
    cudaStream_t stream) {
    if (B * H_kv == 0 || S_kv == 0) return;
    dim3 grid(8, B * H_kv);
    asym3b_calibrate_headbase_kernel<<<grid, 256, 0, stream>>>(kv, B, H_kv, S_kv, head_base);
}

void launch_asym3b_calibrate_dict3b(
    const __nv_bfloat16* kv,
    int B,
    int H_kv,
    int S_kv,
    uint32_t* head_dict,
    uint8_t* enc_lut,
    cudaStream_t stream) {
    if (B * H_kv == 0 || S_kv == 0) return;
    dim3 grid(B * H_kv);
    asym3b_calibrate_dict3b_kernel<<<grid, 256, 0, stream>>>(kv, B, H_kv, S_kv, head_dict, enc_lut);
}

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
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    cudaMemsetAsync(global_cursor, 0, sizeof(uint64_t), stream);
    dim3 grid(num_tiles, B * H_kv);
    if (is_dict) {
        asym3b_compress_atomic_kernel<true><<<grid, 128, 0, stream>>>(
            kv, head_meta, enc_lut, B, H_kv, S_kv,
            raw_lo, exp3_packed, outlier_oob, outlier_meta, global_cursor);
    } else {
        asym3b_compress_atomic_kernel<false><<<grid, 128, 0, stream>>>(
            kv, head_meta, enc_lut, B, H_kv, S_kv,
            raw_lo, exp3_packed, outlier_oob, outlier_meta, global_cursor);
    }
}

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
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    if (is_dict) {
        asym3b_decompress_kernel<true><<<grid, 128, 0, stream>>>(
            head_meta, raw_lo, exp3_packed, outlier_oob, outlier_meta, B, H_kv, S_kv, kv_out);
    } else {
        asym3b_decompress_kernel<false><<<grid, 128, 0, stream>>>(
            head_meta, raw_lo, exp3_packed, outlier_oob, outlier_meta, B, H_kv, S_kv, kv_out);
    }
}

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
    cudaStream_t stream) {
    if (B == 0 || H_q == 0 || H_kv == 0) return;
    const float sm_scale_log2e = sm_scale * LOG2_E;
    if (!k_is_dict && !v_is_dict) {
        dispatch_fused_asym3b_g<false, false>(
            q, k_head_meta, k_raw_lo, k_exp3, k_out_oob, k_out_meta,
            v_head_meta, v_raw_lo, v_exp3, v_out_oob, v_out_meta,
            out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits, stream);
    } else if (!k_is_dict && v_is_dict) {
        dispatch_fused_asym3b_g<false, true>(
            q, k_head_meta, k_raw_lo, k_exp3, k_out_oob, k_out_meta,
            v_head_meta, v_raw_lo, v_exp3, v_out_oob, v_out_meta,
            out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits, stream);
    } else if (k_is_dict && !v_is_dict) {
        dispatch_fused_asym3b_g<true, false>(
            q, k_head_meta, k_raw_lo, k_exp3, k_out_oob, k_out_meta,
            v_head_meta, v_raw_lo, v_exp3, v_out_oob, v_out_meta,
            out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits, stream);
    } else {
        dispatch_fused_asym3b_g<true, true>(
            q, k_head_meta, k_raw_lo, k_exp3, k_out_oob, k_out_meta,
            v_head_meta, v_raw_lo, v_exp3, v_out_oob, v_out_meta,
            out, out_part, lse_part, B, H_q, H_kv, S_kv, sm_scale_log2e, num_splits, stream);
    }
    launch_splitkv_combine(out_part, lse_part, out, B, H_q, 1, num_splits, stream);
}

}  // namespace zipcake_ans_fa2

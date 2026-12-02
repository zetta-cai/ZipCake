#include "kernels.h"
#include "ans_common.cuh"

namespace zipcake_ans_fa2 {

// ---------------------------------------------------------------------------
// Kernel 1: Build per-(batch, head) rANS histogram, normalized PDF/CDF & LUT
// ---------------------------------------------------------------------------
template <int PROB_BITS>
__device__ __forceinline__ void balance_pdf_and_build_lut(
    int tid,
    int bh,
    int S_kv,
    const unsigned int* __restrict__ smem_hist,
    uint32_t* __restrict__ smem_pdf,
    uint32_t* __restrict__ smem_cdf,
    uint32_t* __restrict__ dec_lut,
    uint32_t* __restrict__ enc_pdf,
    uint32_t* __restrict__ enc_cdf
) {
    constexpr int PROB_SCALE = 1 << PROB_BITS;
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int S_pad = num_tiles * FA_BC;

    if (tid == 0) {
        const uint64_t total = static_cast<uint64_t>(S_pad) * FA_HD;
        uint32_t sum_pdf = 0;

        for (int s = 0; s < 256; ++s) {
            const uint64_t h = smem_hist[s];
            if (h > 0) {
                uint32_t p = static_cast<uint32_t>((h * PROB_SCALE) / total);
                if (p == 0) p = 1;
                smem_pdf[s] = p;
                sum_pdf += p;
            } else {
                smem_pdf[s] = 0;
            }
        }

        while (sum_pdf < static_cast<uint32_t>(PROB_SCALE)) {
            int best_s = -1;
            int64_t best_err = -(1LL << 62);
            for (int s = 0; s < 256; ++s) {
                const unsigned int h = smem_hist[s];
                if (h > 0 && smem_pdf[s] < static_cast<uint32_t>(PROB_SCALE)) {
                    const int64_t err = static_cast<int64_t>(h) * PROB_SCALE -
                                        static_cast<int64_t>(smem_pdf[s]) * static_cast<int64_t>(total);
                    if (err > best_err) {
                        best_err = err;
                        best_s = s;
                    }
                }
            }
            if (best_s < 0) break;
            smem_pdf[best_s] += 1;
            sum_pdf += 1;
        }

        while (sum_pdf > static_cast<uint32_t>(PROB_SCALE)) {
            int best_s = -1;
            int64_t best_excess = -(1LL << 62);
            for (int s = 0; s < 256; ++s) {
                if (smem_pdf[s] > 1) {
                    const int64_t excess = static_cast<int64_t>(smem_pdf[s]) * static_cast<int64_t>(total) -
                                           static_cast<int64_t>(smem_hist[s]) * PROB_SCALE;
                    if (excess > best_excess) {
                        best_excess = excess;
                        best_s = s;
                    }
                }
            }
            if (best_s < 0) break;
            smem_pdf[best_s] -= 1;
            sum_pdf -= 1;
        }

        uint32_t running = 0;
        for (int s = 0; s < 256; ++s) {
            smem_cdf[s] = running;
            running += smem_pdf[s];
        }
    }
    __syncthreads();

    enc_pdf[bh * 256 + tid] = smem_pdf[tid];
    enc_cdf[bh * 256 + tid] = smem_cdf[tid];

    uint32_t* __restrict__ head_lut = dec_lut + static_cast<int64_t>(bh) * PROB_SCALE;
    for (int slot = tid; slot < PROB_SCALE; slot += blockDim.x) {
        int lo = 0;
        int hi = 255;
        int sym = 0;
        while (lo <= hi) {
            const int mid = (lo + hi) >> 1;
            const uint32_t c = smem_cdf[mid];
            const uint32_t p = smem_pdf[mid];
            if (static_cast<uint32_t>(slot) < c) {
                hi = mid - 1;
            } else if (static_cast<uint32_t>(slot) >= c + p) {
                lo = mid + 1;
            } else {
                sym = mid;
                break;
            }
        }
        const uint32_t pdf = smem_pdf[sym];
        const uint32_t delta = static_cast<uint32_t>(slot) - smem_cdf[sym];
        head_lut[slot] = static_cast<uint32_t>(sym) | (pdf << 8) | (delta << 20);
    }
}

template <int PROB_BITS>
__global__ void build_ans_tables_kernel(
    const __nv_bfloat16* __restrict__ kv_data,  // [B, H_kv, S_kv, 128]
    int B,
    int H_kv,
    int S_kv,
    uint32_t* __restrict__ dec_lut,             // [B, H_kv, 1 << PROB_BITS]
    uint32_t* __restrict__ enc_pdf,             // [B, H_kv, 256]
    uint32_t* __restrict__ enc_cdf              // [B, H_kv, 256]
) {
    const int bh = blockIdx.x;
    if (bh >= B * H_kv) return;

    __shared__ unsigned int smem_hist[256];
    __shared__ uint32_t smem_pdf[256];
    __shared__ uint32_t smem_cdf[256];

    const int tid = threadIdx.x;
    smem_hist[tid] = 0;
    __syncthreads();

    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int S_pad = num_tiles * FA_BC;
    const int64_t valid_vec4 = static_cast<int64_t>(S_kv) * (FA_HD / 8);  // 16 uint4s per row
    const uint4* __restrict__ head_vec4 =
        reinterpret_cast<const uint4*>(kv_data + static_cast<int64_t>(bh) * S_kv * FA_HD);

    for (int64_t idx = tid; idx < valid_vec4; idx += blockDim.x) {
        const uint4 v = __ldg(&head_vec4[idx]);
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint16_t u0 = static_cast<uint16_t>(words[k] & 0xFFFFu);
            const uint16_t u1 = static_cast<uint16_t>(words[k] >> 16);
            uint8_t exp0, raw0, exp1, raw1;
            bf16_split_u16(u0, exp0, raw0);
            bf16_split_u16(u1, exp1, raw1);
            atomicAdd(&smem_hist[exp0], 1u);
            atomicAdd(&smem_hist[exp1], 1u);
        }
    }

    if (tid == 0 && S_pad > S_kv) {
        const unsigned int pad_elems = static_cast<unsigned int>((S_pad - S_kv) * FA_HD);
        atomicAdd(&smem_hist[0], pad_elems);
    }
    __syncthreads();

    balance_pdf_and_build_lut<PROB_BITS>(
        tid, bh, S_kv, smem_hist, smem_pdf, smem_cdf, dec_lut, enc_pdf, enc_cdf);
}

// Fast Multi-SM 4-Bank Partial Histogram + Exact Barrett Reciprocal Finalizer
template <bool IS_U8>
__global__ void hist_partial_kernel(
    const uint8_t* __restrict__ data_ptr,  // [B, H_kv, S_kv, 128] in BF16 (2B/elem) or U8 (1B/elem)
    int B,
    int H_kv,
    int S_kv,
    uint32_t* __restrict__ gmem_hist       // [B, H_kv, 256] (pre-zeroed)
) {
    const int chunk = blockIdx.x;
    const int chunks = gridDim.x;
    const int bh = blockIdx.y;
    if (bh >= B * H_kv) return;

    __shared__ unsigned int smem_hist[4][256];
    const int tid = threadIdx.x;
    const int bank = (tid >> 5) & 3;
    smem_hist[0][tid] = 0;
    smem_hist[1][tid] = 0;
    smem_hist[2][tid] = 0;
    smem_hist[3][tid] = 0;
    __syncthreads();

    constexpr int ELEMS_PER_VEC4 = IS_U8 ? 16 : 8;
    const int64_t valid_vec4 = static_cast<int64_t>(S_kv) * (FA_HD / ELEMS_PER_VEC4);
    const int64_t chunk_vec4 = (valid_vec4 + chunks - 1) / chunks;
    const int64_t start_idx = static_cast<int64_t>(chunk) * chunk_vec4;
    const int64_t end_idx = (start_idx + chunk_vec4 < valid_vec4) ? (start_idx + chunk_vec4) : valid_vec4;

    const int64_t head_byte_off = static_cast<int64_t>(bh) * valid_vec4 * 16;
    const uint4* __restrict__ head_vec4 = reinterpret_cast<const uint4*>(data_ptr + head_byte_off);

    for (int64_t idx = start_idx + tid; idx < end_idx; idx += blockDim.x) {
        const uint4 v = __ldg(&head_vec4[idx]);
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if constexpr (!IS_U8) {
                const uint16_t u0 = static_cast<uint16_t>(words[k] & 0xFFFFu);
                const uint16_t u1 = static_cast<uint16_t>(words[k] >> 16);
                uint8_t exp0, raw0, exp1, raw1;
                bf16_split_u16(u0, exp0, raw0);
                bf16_split_u16(u1, exp1, raw1);
                atomicAdd(&smem_hist[bank][exp0], 1u);
                atomicAdd(&smem_hist[bank][exp1], 1u);
            } else {
                const uint32_t w32 = words[k];
                atomicAdd(&smem_hist[bank][w32 & 0xFFu], 1u);
                atomicAdd(&smem_hist[bank][(w32 >> 8) & 0xFFu], 1u);
                atomicAdd(&smem_hist[bank][(w32 >> 16) & 0xFFu], 1u);
                atomicAdd(&smem_hist[bank][w32 >> 24], 1u);
            }
        }
    }
    __syncthreads();

    unsigned int cnt = smem_hist[0][tid] + smem_hist[1][tid] + smem_hist[2][tid] + smem_hist[3][tid];
    if (chunk == 0 && tid == 0) {
        const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
        const int S_pad = num_tiles * FA_BC;
        if (S_pad > S_kv) {
            cnt += static_cast<unsigned int>((S_pad - S_kv) * FA_HD);
        }
    }
    if (cnt > 0u) {
        atomicAdd(&gmem_hist[bh * 256 + tid], cnt);
    }
}

template <int PROB_BITS>
__global__ void finalize_ans_tables_fast_kernel(
    const uint32_t* __restrict__ gmem_hist,  // [B, H_kv, 256]
    int B,
    int H_kv,
    int S_kv,
    uint32_t* __restrict__ dec_lut,          // [B, H_kv, 1 << PROB_BITS]
    uint32_t* __restrict__ enc_pdf,          // [B, H_kv, 256]
    uint32_t* __restrict__ enc_cdf,          // [B, H_kv, 256]
    uint32_t* __restrict__ enc_rcp_mul,      // [B, H_kv, 256]
    uint32_t* __restrict__ enc_rcp_shift     // [B, H_kv, 256]
) {
    const int bh = blockIdx.x;
    if (bh >= B * H_kv) return;

    __shared__ unsigned int smem_hist[256];
    __shared__ uint32_t smem_pdf[256];
    __shared__ uint32_t smem_cdf[256];

    const int tid = threadIdx.x;
    smem_hist[tid] = __ldg(&gmem_hist[bh * 256 + tid]);
    __syncthreads();

    balance_pdf_and_build_lut<PROB_BITS>(
        tid, bh, S_kv, smem_hist, smem_pdf, smem_cdf, dec_lut, enc_pdf, enc_cdf);

    // Precompute exact Granlund-Montgomery unsigned 32-bit reciprocal for fast divide
    const uint32_t d = smem_pdf[tid];
    uint32_t mul = 0;
    uint32_t shift = 0;
    if (d >= 2u) {
        if ((d & (d - 1u)) == 0u) {
            const uint32_t k = 31u - static_cast<uint32_t>(__clz(static_cast<int>(d)));
            mul = 0u;
            shift = k - 1u;
        } else {
            const uint32_t l = 32u - static_cast<uint32_t>(__clz(static_cast<int>(d)));
            mul = static_cast<uint32_t>(
                ((1ULL << (32u + l)) / static_cast<uint64_t>(d)) - (1ULL << 32) + 1ULL);
            shift = l - 1u;
        }
    }
    enc_rcp_mul[bh * 256 + tid] = mul;
    enc_rcp_shift[bh * 256 + tid] = shift;
}

// ---------------------------------------------------------------------------
// Kernel 2: 2-Pass Tile-Aligned Warp-Coalesced rANS Encoder (ILP=1 & ILP=2)
// ---------------------------------------------------------------------------
template <int PROB_BITS, bool WRITE_BLOB>
__device__ __forceinline__ void ans_encode_symbol(
    uint8_t sym,
    int lane,
    const uint32_t* __restrict__ smem_pdf,
    const uint32_t* __restrict__ smem_cdf,
    uint32_t& state,
    int& write_pos,
    uint16_t* __restrict__ warp_tmp_w
) {
    const uint32_t pdf = smem_pdf[sym];
    const uint32_t cdf = smem_cdf[sym];

    // CRITICAL: 64-bit shift prevents 32-bit overflow when pdf == PROB_SCALE (0-entropy)
    const uint64_t x_max = (static_cast<uint64_t>(pdf) << (32 - PROB_BITS));
    const bool need = (static_cast<uint64_t>(state) >= x_max);
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, need);
    const int cnt = __popc(mask);
    write_pos -= cnt;

    if (need) {
        if constexpr (WRITE_BLOB) {
            const uint32_t lanemask_lt = (1u << lane) - 1u;
            const int off = __popc(mask & lanemask_lt);
            warp_tmp_w[write_pos + off] = static_cast<uint16_t>(state & 0xFFFFu);
        }
        state >>= 16;
    }
    state = ((state / pdf) << PROB_BITS) + cdf + (state % pdf);
}

template <int PROB_BITS, bool WRITE_BLOB, bool ILP2>
__global__ void ans_compress_kernel(
    const __nv_bfloat16* __restrict__ kv_data,  // [B, H_kv, S_kv, 128]
    const uint32_t* __restrict__ enc_pdf,       // [B, H_kv, 256]
    const uint32_t* __restrict__ enc_cdf,       // [B, H_kv, 256]
    const int64_t* __restrict__ ans_offsets,    // used if WRITE_BLOB
    int B,
    int H_kv,
    int S_kv,
    uint32_t* __restrict__ raw_lo,              // written if !WRITE_BLOB
    int64_t* __restrict__ word_counts,          // written if !WRITE_BLOB
    uint16_t* __restrict__ ans_blob             // written if WRITE_BLOB
) {
    const int tile_idx = blockIdx.x;
    const int bh = blockIdx.y;
    const int num_tiles = gridDim.x;
    if (bh >= B * H_kv || tile_idx >= num_tiles) return;

    const int tid = threadIdx.x;  // 0..127
    const int w = tid >> 5;       // 0..3
    const int lane = tid & 31;    // 0..31

    __shared__ uint32_t smem_pdf[256];
    __shared__ uint32_t smem_cdf[256];
    // 4 warps * 2048 words * 2 bytes = 16 KB (only accessed when WRITE_BLOB)
    __shared__ uint16_t warp_tmp[WRITE_BLOB ? 4 : 1][WRITE_BLOB ? 2048 : 1];

    // Load per-(b, h) PDF and CDF tables (128 threads -> 2 symbols each)
    smem_pdf[tid] = __ldg(&enc_pdf[bh * 256 + tid]);
    smem_pdf[tid + 128] = __ldg(&enc_pdf[bh * 256 + tid + 128]);
    smem_cdf[tid] = __ldg(&enc_cdf[bh * 256 + tid]);
    smem_cdf[tid + 128] = __ldg(&enc_cdf[bh * 256 + tid + 128]);
    __syncthreads();

    const uint16_t* __restrict__ head_u16 =
        reinterpret_cast<const uint16_t*>(kv_data + static_cast<int64_t>(bh) * S_kv * FA_HD);
    const int64_t wt = (static_cast<int64_t>(bh) * num_tiles + tile_idx) * 4 + w;

    uint32_t exps_packed[16];

    // Load 16 rows x 4 cols per lane and pack raw_lo / exps
    #pragma unroll
    for (int r_local = 0; r_local < 16; ++r_local) {
        const int global_row = tile_idx * FA_BC + w * 16 + r_local;
        uint32_t exp4 = 0;
        uint32_t raw4 = 0;

        if (global_row < S_kv) {
            const int col_base = lane * 4;
            const uint64_t packed =
                __ldg(reinterpret_cast<const uint64_t*>(head_u16 + static_cast<int64_t>(global_row) * FA_HD + col_base));
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint16_t u = static_cast<uint16_t>((packed >> (16 * c)) & 0xFFFFu);
                uint8_t exp_sym, raw_byte;
                bf16_split_u16(u, exp_sym, raw_byte);
                exp4 |= (static_cast<uint32_t>(exp_sym) << (8 * c));
                raw4 |= (static_cast<uint32_t>(raw_byte) << (8 * c));
            }
        }
        exps_packed[r_local] = exp4;

        if constexpr (!WRITE_BLOB) {
            raw_lo[(wt * 16 + r_local) * 32 + lane] = raw4;
        }
    }

    // Encode in reverse LIFO order
    uint32_t state0 = RANS_L;
    uint32_t state1 = RANS_L;
    (void)state1;
    int write_pos = 2048;
    uint16_t* warp_tmp_w = WRITE_BLOB ? warp_tmp[w] : nullptr;

    #pragma unroll
    for (int r_local = 15; r_local >= 0; --r_local) {
        const uint32_t exp4 = exps_packed[r_local];
        if constexpr (!ILP2) {
            #pragma unroll
            for (int c = 3; c >= 0; --c) {
                const uint8_t sym = static_cast<uint8_t>((exp4 >> (8 * c)) & 0xFFu);
                ans_encode_symbol<PROB_BITS, WRITE_BLOB>(
                    sym, lane, smem_pdf, smem_cdf, state0, write_pos, warp_tmp_w);
            }
        } else {
            #pragma unroll
            for (int pair = 1; pair >= 0; --pair) {
                // Push sym1 into state1 first so sym0's renorm words precede sym1's in FIFO decode
                const uint8_t sym1 = static_cast<uint8_t>((exp4 >> (8 * (pair * 2 + 1))) & 0xFFu);
                const uint8_t sym0 = static_cast<uint8_t>((exp4 >> (8 * (pair * 2))) & 0xFFu);
                ans_encode_symbol<PROB_BITS, WRITE_BLOB>(
                    sym1, lane, smem_pdf, smem_cdf, state1, write_pos, warp_tmp_w);
                ans_encode_symbol<PROB_BITS, WRITE_BLOB>(
                    sym0, lane, smem_pdf, smem_cdf, state0, write_pos, warp_tmp_w);
            }
        }
    }

    const int W = 2048 - write_pos;
    constexpr int HDR_WORDS = ILP2 ? 128 : 64;

    if constexpr (!WRITE_BLOB) {
        if (lane == 0) {
            const int W_pad = (W + 1) & ~1;
            word_counts[wt] = static_cast<int64_t>(HDR_WORDS + W_pad);
        }
    } else {
        const int64_t off = ans_offsets[wt];
        reinterpret_cast<uint32_t*>(ans_blob + off)[lane] = state0;
        if constexpr (ILP2) {
            reinterpret_cast<uint32_t*>(ans_blob + off)[32 + lane] = state1;
        }
        for (int i = lane; i < W; i += 32) {
            ans_blob[off + HDR_WORDS + i] = warp_tmp[w][write_pos + i];
        }
        if ((W & 1) && lane == 0) {
            ans_blob[off + HDR_WORDS + W] = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Standalone Tile-Aligned rANS Decompressors (ILP=1 & v3 ILP=2)
// ---------------------------------------------------------------------------
template <int PROB_BITS>
__global__ void ans_decompress_tile_kernel(
    const uint32_t* __restrict__ raw_lo,
    const uint16_t* __restrict__ ans_blob,
    const int64_t* __restrict__ ans_offsets,
    const uint32_t* __restrict__ dec_lut,
    int B,
    int H_kv,
    int S_kv,
    __nv_bfloat16* __restrict__ kv_out
) {
    constexpr int PROB_SCALE = 1 << PROB_BITS;
    const int tile_idx = blockIdx.x;
    const int bh = blockIdx.y;
    const int num_tiles = gridDim.x;
    if (bh >= B * H_kv || tile_idx >= num_tiles) return;

    __shared__ uint32_t smem_lut[PROB_SCALE];
    const int tid = threadIdx.x;  // 128 threads
    const uint32_t* __restrict__ head_lut = dec_lut + static_cast<int64_t>(bh) * PROB_SCALE;
    for (int i = tid; i < PROB_SCALE; i += blockDim.x) {
        smem_lut[i] = __ldg(&head_lut[i]);
    }
    __syncthreads();

    const int w = tid >> 5;
    const int lane = tid & 31;
    decode_warp_tile_to_gmem<PROB_BITS>(
        w,
        lane,
        tile_idx,
        bh,
        num_tiles,
        S_kv,
        raw_lo,
        ans_blob,
        ans_offsets,
        smem_lut,
        reinterpret_cast<uint16_t*>(kv_out));
}

template <int PROB_BITS>
__global__ void ans_decompress_tile_ilp2_kernel(
    const uint32_t* __restrict__ raw_lo,
    const uint16_t* __restrict__ ans_blob,
    const int64_t* __restrict__ ans_offsets,
    const uint32_t* __restrict__ dec_lut,
    int B,
    int H_kv,
    int S_kv,
    __nv_bfloat16* __restrict__ kv_out
) {
    constexpr int PROB_SCALE = 1 << PROB_BITS;
    const int tile_idx = blockIdx.x;
    const int bh = blockIdx.y;
    const int num_tiles = gridDim.x;
    if (bh >= B * H_kv || tile_idx >= num_tiles) return;

    __shared__ uint32_t smem_lut[PROB_SCALE];
    __shared__ uint16_t warp_stream_smem[4][V3_SMEM_STAGE_WORDS];

    const int tid = threadIdx.x;  // 128 threads
    const uint32_t* __restrict__ head_lut = dec_lut + static_cast<int64_t>(bh) * PROB_SCALE;
    for (int i = tid; i < PROB_SCALE; i += blockDim.x) {
        smem_lut[i] = __ldg(&head_lut[i]);
    }
    __syncthreads();

    const int w = tid >> 5;
    const int lane = tid & 31;
    decode_warp_tile_ilp2_to_gmem<PROB_BITS>(
        w,
        lane,
        tile_idx,
        bh,
        num_tiles,
        S_kv,
        raw_lo,
        ans_blob,
        ans_offsets,
        smem_lut,
        warp_stream_smem[w],
        reinterpret_cast<uint16_t*>(kv_out));
}

// ---------------------------------------------------------------------------
// Kernel 4: Fast 1-Pass ILP=2 rANS Encoder (Barrett __umulhi + Compact + U8/BF16)
// ---------------------------------------------------------------------------
template <int PROB_BITS>
__device__ __forceinline__ void ans_encode_symbol_fast(
    uint8_t sym,
    int lane,
    const uint32_t* __restrict__ smem_meta,
    const uint32_t* __restrict__ smem_mul,
    uint32_t& state,
    int& write_pos,
    uint16_t* __restrict__ warp_tmp_w
) {
    const uint32_t meta = smem_meta[sym];
    const uint32_t pdf = meta & 0xFFFu;
    const uint32_t cdf = (meta >> 12) & 0xFFFu;
    const uint32_t shift = meta >> 24;
    const uint32_t mul = smem_mul[sym];

    const uint64_t x_max = (static_cast<uint64_t>(pdf) << (32 - PROB_BITS));
    const bool need = (static_cast<uint64_t>(state) >= x_max);
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, need);
    const int cnt = __popc(mask);
    write_pos -= cnt;

    if (need) {
        const uint32_t lanemask_lt = (1u << lane) - 1u;
        const int off = __popc(mask & lanemask_lt);
        warp_tmp_w[write_pos + off] = static_cast<uint16_t>(state & 0xFFFFu);
        state >>= 16;
    }

    const uint32_t t = __umulhi(state, mul);
    const uint32_t q = (pdf == 1u) ? state : ((t + ((state - t) >> 1)) >> shift);
    const uint32_t rem = state - q * pdf;
    state = (q << PROB_BITS) + cdf + rem;
}

template <int PROB_BITS, bool IS_U8>
__global__ void ans_compress_1pass_kernel(
    const uint8_t* __restrict__ data_ptr,       // [B, H_kv, S_kv, 128] (BF16 or U8)
    const uint32_t* __restrict__ enc_pdf,       // [B, H_kv, 256]
    const uint32_t* __restrict__ enc_cdf,       // [B, H_kv, 256]
    const uint32_t* __restrict__ enc_rcp_mul,   // [B, H_kv, 256]
    const uint32_t* __restrict__ enc_rcp_shift, // [B, H_kv, 256]
    int B,
    int H_kv,
    int S_kv,
    uint32_t* __restrict__ raw_lo,              // written when !IS_U8
    int64_t* __restrict__ word_counts,          // [num_wt]
    uint16_t* __restrict__ scratch_blob         // [num_wt, FAST_SCRATCH_STRIDE_WORDS]
) {
    const int tile_idx = blockIdx.x;
    const int bh = blockIdx.y;
    const int num_tiles = gridDim.x;
    if (bh >= B * H_kv || tile_idx >= num_tiles) return;

    const int tid = threadIdx.x;  // 0..127
    const int w = tid >> 5;       // 0..3
    const int lane = tid & 31;    // 0..31

    __shared__ uint32_t smem_meta[256];
    __shared__ uint32_t smem_mul[256];
    __shared__ uint16_t warp_tmp[4][2048];

    for (int i = tid; i < 256; i += 128) {
        const uint32_t p = __ldg(&enc_pdf[bh * 256 + i]);
        const uint32_t c = __ldg(&enc_cdf[bh * 256 + i]);
        const uint32_t s = __ldg(&enc_rcp_shift[bh * 256 + i]);
        smem_meta[i] = (p & 0xFFFu) | ((c & 0xFFFu) << 12) | (s << 24);
        smem_mul[i] = __ldg(&enc_rcp_mul[bh * 256 + i]);
    }
    __syncthreads();

    const int64_t wt = (static_cast<int64_t>(bh) * num_tiles + tile_idx) * 4 + w;
    uint32_t exps_packed[16];

    if constexpr (!IS_U8) {
        const uint16_t* __restrict__ head_u16 =
            reinterpret_cast<const uint16_t*>(data_ptr) + static_cast<int64_t>(bh) * S_kv * FA_HD;
        #pragma unroll
        for (int r_local = 0; r_local < 16; ++r_local) {
            const int global_row = tile_idx * FA_BC + w * 16 + r_local;
            uint32_t exp4 = 0;
            uint32_t raw4 = 0;
            if (global_row < S_kv) {
                const uint64_t packed = __ldg(reinterpret_cast<const uint64_t*>(
                    head_u16 + static_cast<int64_t>(global_row) * FA_HD + lane * 4));
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint16_t u = static_cast<uint16_t>((packed >> (16 * c)) & 0xFFFFu);
                    uint8_t exp_sym, raw_byte;
                    bf16_split_u16(u, exp_sym, raw_byte);
                    exp4 |= (static_cast<uint32_t>(exp_sym) << (8 * c));
                    raw4 |= (static_cast<uint32_t>(raw_byte) << (8 * c));
                }
            }
            exps_packed[r_local] = exp4;
            raw_lo[(wt * 16 + r_local) * 32 + lane] = raw4;
        }
    } else {
        const uint8_t* __restrict__ head_u8 = data_ptr + static_cast<int64_t>(bh) * S_kv * FA_HD;
        #pragma unroll
        for (int r_local = 0; r_local < 16; ++r_local) {
            const int global_row = tile_idx * FA_BC + w * 16 + r_local;
            uint32_t sym4 = 0;
            if (global_row < S_kv) {
                sym4 = __ldg(reinterpret_cast<const uint32_t*>(
                    head_u8 + static_cast<int64_t>(global_row) * FA_HD + lane * 4));
            }
            exps_packed[r_local] = sym4;
        }
    }

    uint32_t state0 = RANS_L;
    uint32_t state1 = RANS_L;
    int write_pos = 2048;
    uint16_t* warp_tmp_w = warp_tmp[w];

    #pragma unroll
    for (int r_local = 15; r_local >= 0; --r_local) {
        const uint32_t exp4 = exps_packed[r_local];
        #pragma unroll
        for (int pair = 1; pair >= 0; --pair) {
            const uint8_t sym1 = static_cast<uint8_t>((exp4 >> (8 * (pair * 2 + 1))) & 0xFFu);
            const uint8_t sym0 = static_cast<uint8_t>((exp4 >> (8 * (pair * 2))) & 0xFFu);
            ans_encode_symbol_fast<PROB_BITS>(
                sym1, lane, smem_meta, smem_mul, state1, write_pos, warp_tmp_w);
            ans_encode_symbol_fast<PROB_BITS>(
                sym0, lane, smem_meta, smem_mul, state0, write_pos, warp_tmp_w);
        }
    }

    const int W = 2048 - write_pos;
    const int W_pad = (W + 1) & ~1;
    if (lane == 0) {
        word_counts[wt] = static_cast<int64_t>(128 + W_pad);
    }

    uint16_t* __restrict__ scratch_wt =
        scratch_blob + wt * static_cast<int64_t>(FAST_SCRATCH_STRIDE_WORDS);
    uint32_t* __restrict__ scratch_u32 = reinterpret_cast<uint32_t*>(scratch_wt);
    scratch_u32[lane] = state0;
    scratch_u32[32 + lane] = state1;

    const int n_u32 = W_pad >> 1;
    for (int j = lane; j < n_u32; j += 32) {
        const int i0 = 2 * j;
        const uint16_t w0 = warp_tmp_w[write_pos + i0];
        const uint16_t w1 = (i0 + 1 < W) ? warp_tmp_w[write_pos + i0 + 1] : 0;
        scratch_u32[64 + j] = static_cast<uint32_t>(w0) | (static_cast<uint32_t>(w1) << 16);
    }
}

__global__ void ans_compact_blob_kernel(
    const uint16_t* __restrict__ scratch_blob,
    const int64_t* __restrict__ ans_offsets,
    int B,
    int H_kv,
    int num_tiles,
    uint16_t* __restrict__ ans_blob
) {
    const int tile_idx = blockIdx.x;
    const int bh = blockIdx.y;
    if (bh >= B * H_kv || tile_idx >= num_tiles) return;

    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t wt = (static_cast<int64_t>(bh) * num_tiles + tile_idx) * 4 + w;
    const int64_t off = ans_offsets[wt];
    const int n_u32 = static_cast<int>((ans_offsets[wt + 1] - off) >> 1);

    const uint32_t* __restrict__ src = reinterpret_cast<const uint32_t*>(
        scratch_blob + wt * static_cast<int64_t>(FAST_SCRATCH_STRIDE_WORDS));
    uint32_t* __restrict__ dst = reinterpret_cast<uint32_t*>(ans_blob + off);

    for (int j = lane; j < n_u32; j += 32) {
        dst[j] = __ldg(&src[j]);
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: Fused Decompress-to-PagedKV + Uncompressed PagedKV Scatter
// paged_kv layout: [num_blocks, 16, H_kv, 128], block_table: [B, num_pages]
// ---------------------------------------------------------------------------
template <int PROB_BITS>
__global__ void ans_decompress_to_paged_kv_kernel(
    const uint32_t* __restrict__ raw_lo,
    const uint16_t* __restrict__ ans_blob,
    const int64_t* __restrict__ ans_offsets,
    const uint32_t* __restrict__ dec_lut,
    const int32_t* __restrict__ block_table,
    int B,
    int H_kv,
    int S_kv,
    int num_pages,
    __nv_bfloat16* __restrict__ paged_kv
) {
    constexpr int PROB_SCALE = 1 << PROB_BITS;
    const int tile_idx = blockIdx.x;
    const int bh = blockIdx.y;
    const int num_tiles = gridDim.x;
    if (bh >= B * H_kv || tile_idx >= num_tiles) return;

    __shared__ uint32_t smem_lut[PROB_SCALE];
    __shared__ uint16_t warp_stream_smem[4][V3_SMEM_STAGE_WORDS];

    const int tid = threadIdx.x;
    const uint32_t* __restrict__ head_lut = dec_lut + static_cast<int64_t>(bh) * PROB_SCALE;
    for (int i = tid; i < PROB_SCALE; i += blockDim.x) {
        smem_lut[i] = __ldg(&head_lut[i]);
    }
    __syncthreads();

    const int w = tid >> 5;
    const int lane = tid & 31;
    const int page_idx = tile_idx * 4 + w;
    if (page_idx >= num_pages) return;

    const int b = bh / H_kv;
    const int h_kv = bh - b * H_kv;
    const int32_t phys_block = __ldg(&block_table[static_cast<int64_t>(b) * num_pages + page_idx]);
    uint16_t* __restrict__ paged_block_head_u16 =
        reinterpret_cast<uint16_t*>(paged_kv) +
        (static_cast<int64_t>(phys_block) * 16 * H_kv + h_kv) * FA_HD;

    decode_warp_tile_ilp2_to_paged_kv<PROB_BITS>(
        w,
        lane,
        tile_idx,
        bh,
        num_tiles,
        S_kv,
        H_kv,
        raw_lo,
        ans_blob,
        ans_offsets,
        smem_lut,
        warp_stream_smem[w],
        paged_block_head_u16);
}

__global__ void scatter_to_paged_kv_kernel(
    const __nv_bfloat16* __restrict__ kv_in,   // [B, H_kv, S_kv, 128]
    const int32_t* __restrict__ block_table,   // [B, num_pages]
    int B,
    int H_kv,
    int S_kv,
    int num_pages,
    __nv_bfloat16* __restrict__ paged_kv       // [num_blocks, 16, H_kv, 128]
) {
    const int tile_idx = blockIdx.x;
    const int bh = blockIdx.y;
    if (bh >= B * H_kv) return;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int page_idx = tile_idx * 4 + w;
    if (page_idx >= num_pages) return;

    const int b = bh / H_kv;
    const int h_kv = bh - b * H_kv;
    const int32_t phys_block = __ldg(&block_table[static_cast<int64_t>(b) * num_pages + page_idx]);

    const uint16_t* __restrict__ src_head =
        reinterpret_cast<const uint16_t*>(kv_in) + static_cast<int64_t>(bh) * S_kv * FA_HD;
    uint16_t* __restrict__ dst_head =
        reinterpret_cast<uint16_t*>(paged_kv) +
        (static_cast<int64_t>(phys_block) * 16 * H_kv + h_kv) * FA_HD;

    #pragma unroll
    for (int r_local = 0; r_local < 16; ++r_local) {
        const int global_row = page_idx * 16 + r_local;
        if (global_row < S_kv) {
            const uint64_t v = __ldg(reinterpret_cast<const uint64_t*>(
                src_head + static_cast<int64_t>(global_row) * FA_HD + lane * 4));
            *reinterpret_cast<uint64_t*>(
                dst_head + static_cast<int64_t>(r_local) * H_kv * FA_HD + lane * 4) = v;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: Standalone ILP=2 SMEM Decoder for 8-bit FP8 Byte Streams
// ---------------------------------------------------------------------------
template <int PROB_BITS>
__global__ void ans_decompress_u8_ilp2_kernel(
    const uint16_t* __restrict__ ans_blob,
    const int64_t* __restrict__ ans_offsets,
    const uint32_t* __restrict__ dec_lut,
    int B,
    int H_kv,
    int S_kv,
    uint8_t* __restrict__ out_data
) {
    constexpr int PROB_SCALE = 1 << PROB_BITS;
    const int tile_idx = blockIdx.x;
    const int bh = blockIdx.y;
    const int num_tiles = gridDim.x;
    if (bh >= B * H_kv || tile_idx >= num_tiles) return;

    __shared__ uint32_t smem_lut[PROB_SCALE];
    __shared__ uint16_t warp_stream_smem[4][V3_SMEM_STAGE_WORDS];

    const int tid = threadIdx.x;
    const uint32_t* __restrict__ head_lut = dec_lut + static_cast<int64_t>(bh) * PROB_SCALE;
    for (int i = tid; i < PROB_SCALE; i += blockDim.x) {
        smem_lut[i] = __ldg(&head_lut[i]);
    }
    __syncthreads();

    const int w = tid >> 5;
    const int lane = tid & 31;
    decode_warp_tile_ilp2_u8_to_gmem<PROB_BITS>(
        w,
        lane,
        tile_idx,
        bh,
        num_tiles,
        S_kv,
        ans_blob,
        ans_offsets,
        smem_lut,
        warp_stream_smem[w],
        out_data);
}

// ---------------------------------------------------------------------------
// rANS v4: Shared Per-Layer Table + 64-Row Super-Tile ILP=4 + 1-Pass Atomic
// ---------------------------------------------------------------------------
template <int PROB_BITS>
__device__ __forceinline__ void balance_pdf_u64_and_build_lut(
    int tid,
    uint64_t total_elems,
    const uint64_t* __restrict__ smem_hist,
    uint32_t* __restrict__ smem_pdf,
    uint32_t* __restrict__ smem_cdf,
    uint32_t* __restrict__ dec_lut,
    uint32_t* __restrict__ enc_pdf,
    uint32_t* __restrict__ enc_cdf
) {
    constexpr int PROB_SCALE = 1 << PROB_BITS;

    if (tid == 0) {
        uint32_t sum_pdf = 0;
        for (int s = 0; s < 256; ++s) {
            const uint64_t h = smem_hist[s];
            if (h > 0ULL) {
                uint32_t p = static_cast<uint32_t>((h * PROB_SCALE) / total_elems);
                if (p == 0) p = 1;
                smem_pdf[s] = p;
                sum_pdf += p;
            } else {
                smem_pdf[s] = 0;
            }
        }

        while (sum_pdf < static_cast<uint32_t>(PROB_SCALE)) {
            int best_s = -1;
            int64_t best_err = -(1LL << 62);
            for (int s = 0; s < 256; ++s) {
                const uint64_t h = smem_hist[s];
                if (h > 0ULL && smem_pdf[s] < static_cast<uint32_t>(PROB_SCALE)) {
                    const int64_t err = static_cast<int64_t>(h * PROB_SCALE) -
                                        static_cast<int64_t>(smem_pdf[s]) * static_cast<int64_t>(total_elems);
                    if (err > best_err) {
                        best_err = err;
                        best_s = s;
                    }
                }
            }
            if (best_s < 0) break;
            smem_pdf[best_s] += 1;
            sum_pdf += 1;
        }

        while (sum_pdf > static_cast<uint32_t>(PROB_SCALE)) {
            int best_s = -1;
            int64_t best_excess = -(1LL << 62);
            for (int s = 0; s < 256; ++s) {
                if (smem_pdf[s] > 1u) {
                    const int64_t excess = static_cast<int64_t>(smem_pdf[s]) * static_cast<int64_t>(total_elems) -
                                           static_cast<int64_t>(smem_hist[s] * PROB_SCALE);
                    if (excess > best_excess) {
                        best_excess = excess;
                        best_s = s;
                    }
                }
            }
            if (best_s < 0) break;
            smem_pdf[best_s] -= 1;
            sum_pdf -= 1;
        }

        uint32_t running = 0;
        for (int s = 0; s < 256; ++s) {
            smem_cdf[s] = running;
            running += smem_pdf[s];
        }
    }
    __syncthreads();

    enc_pdf[tid] = smem_pdf[tid];
    enc_cdf[tid] = smem_cdf[tid];

    for (int slot = tid; slot < PROB_SCALE; slot += blockDim.x) {
        int lo = 0;
        int hi = 255;
        int sym = 0;
        while (lo <= hi) {
            const int mid = (lo + hi) >> 1;
            const uint32_t c = smem_cdf[mid];
            const uint32_t p = smem_pdf[mid];
            if (static_cast<uint32_t>(slot) < c) {
                hi = mid - 1;
            } else if (static_cast<uint32_t>(slot) >= c + p) {
                lo = mid + 1;
            } else {
                sym = mid;
                break;
            }
        }
        const uint32_t pdf = smem_pdf[sym];
        const uint32_t delta = static_cast<uint32_t>(slot) - smem_cdf[sym];
        dec_lut[slot] = static_cast<uint32_t>(sym) | (pdf << 8) | (delta << 20);
    }
}

__global__ void hist_partial_layer_kernel(
    const __nv_bfloat16* __restrict__ kv_data,
    int B,
    int H_kv,
    int S_kv,
    uint64_t* __restrict__ gmem_hist_u64
) {
    const int chunk = blockIdx.x;
    const int chunks = gridDim.x;
    const int bh = blockIdx.y;
    if (bh >= B * H_kv) return;

    __shared__ unsigned int smem_hist[4][256];
    const int tid = threadIdx.x;
    const int bank = (tid >> 5) & 3;
    smem_hist[0][tid] = 0;
    smem_hist[1][tid] = 0;
    smem_hist[2][tid] = 0;
    smem_hist[3][tid] = 0;
    __syncthreads();

    const int64_t valid_vec4 = static_cast<int64_t>(S_kv) * 16;
    const int64_t chunk_vec4 = (valid_vec4 + chunks - 1) / chunks;
    const int64_t start_idx = static_cast<int64_t>(chunk) * chunk_vec4;
    const int64_t end_idx = (start_idx + chunk_vec4 < valid_vec4) ? (start_idx + chunk_vec4) : valid_vec4;

    const __nv_bfloat16* __restrict__ head_bf16 = kv_data + static_cast<int64_t>(bh) * S_kv * FA_HD;
    const uint4* __restrict__ head_vec4 = reinterpret_cast<const uint4*>(head_bf16);

    for (int64_t idx = start_idx + tid; idx < end_idx; idx += blockDim.x) {
        const uint4 v = __ldg(&head_vec4[idx]);
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint16_t u0 = static_cast<uint16_t>(words[k] & 0xFFFFu);
            const uint16_t u1 = static_cast<uint16_t>(words[k] >> 16);
            uint8_t exp0, raw0, exp1, raw1;
            bf16_split_u16(u0, exp0, raw0);
            bf16_split_u16(u1, exp1, raw1);
            atomicAdd(&smem_hist[bank][exp0], 1u);
            atomicAdd(&smem_hist[bank][exp1], 1u);
        }
    }
    __syncthreads();

    unsigned long long cnt = static_cast<unsigned long long>(
        smem_hist[0][tid] + smem_hist[1][tid] + smem_hist[2][tid] + smem_hist[3][tid]);
    if (chunk == 0 && bh == 0 && tid == 0) {
        const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
        const int S_pad = num_tiles * FA_BC;
        if (S_pad > S_kv) {
            cnt += static_cast<unsigned long long>(S_pad - S_kv) * FA_HD * static_cast<unsigned long long>(B * H_kv);
        }
    }
    if (cnt > 0ULL) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&gmem_hist_u64[tid]), cnt);
    }
}

template <int PROB_BITS>
__global__ void finalize_ans_tables_layer_kernel(
    const uint64_t* __restrict__ gmem_hist_u64,
    int B,
    int H_kv,
    int S_kv,
    uint32_t* __restrict__ dec_lut,
    uint32_t* __restrict__ enc_pdf,
    uint32_t* __restrict__ enc_cdf,
    uint32_t* __restrict__ enc_rcp_mul,
    uint32_t* __restrict__ enc_rcp_shift
) {
    __shared__ uint64_t smem_hist[256];
    __shared__ uint32_t smem_pdf[256];
    __shared__ uint32_t smem_cdf[256];

    const int tid = threadIdx.x;
    smem_hist[tid] = __ldg(&gmem_hist_u64[tid]);
    __syncthreads();

    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const uint64_t total_elems = static_cast<uint64_t>(B) * H_kv * num_tiles * FA_BC * FA_HD;
    balance_pdf_u64_and_build_lut<PROB_BITS>(
        tid, total_elems, smem_hist, smem_pdf, smem_cdf, dec_lut, enc_pdf, enc_cdf);

    const uint32_t d = smem_pdf[tid];
    uint32_t mul = 0;
    uint32_t shift = 0;
    if (d >= 2u) {
        if ((d & (d - 1u)) == 0u) {
            const uint32_t k = 31u - static_cast<uint32_t>(__clz(static_cast<int>(d)));
            mul = 0u;
            shift = k - 1u;
        } else {
            const uint32_t l = 32u - static_cast<uint32_t>(__clz(static_cast<int>(d)));
            mul = static_cast<uint32_t>(
                ((1ULL << (32u + l)) / static_cast<uint64_t>(d)) - (1ULL << 32) + 1ULL);
            shift = l - 1u;
        }
    }
    enc_rcp_mul[tid] = mul;
    enc_rcp_shift[tid] = shift;
}

template <int PROB_BITS>
__global__ void ans_v4_64r_compress_atomic_kernel(
    const __nv_bfloat16* __restrict__ kv_data,
    const uint32_t* __restrict__ enc_pdf,
    const uint32_t* __restrict__ enc_cdf,
    const uint32_t* __restrict__ enc_rcp_mul,
    const uint32_t* __restrict__ enc_rcp_shift,
    int B,
    int H_kv,
    int S_kv,
    int num_tiles,
    uint32_t* __restrict__ raw_lo,
    uint16_t* __restrict__ ans_blob,
    int64_t* __restrict__ ans_meta,
    uint64_t* __restrict__ global_cursor
) {
    const int bh = blockIdx.y;
    if (bh >= B * H_kv) return;

    const int tid = threadIdx.x;  // 0..63 (2 warps/CTA)
    const int w = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t smem_meta[256];
    __shared__ uint32_t smem_mul[256];
    alignas(16) __shared__ uint16_t warp_tmp[2][8192];

    for (int i = tid; i < 256; i += 64) {
        const uint32_t p = __ldg(&enc_pdf[i]);
        const uint32_t c = __ldg(&enc_cdf[i]);
        const uint32_t s = __ldg(&enc_rcp_shift[i]);
        smem_meta[i] = (p & 0xFFFu) | ((c & 0xFFFu) << 12) | (s << 24);
        smem_mul[i] = __ldg(&enc_rcp_mul[i]);
    }
    __syncthreads();

    const int tile_idx = blockIdx.x * 2 + w;
    if (tile_idx >= num_tiles) return;

    const int64_t tile_global = static_cast<int64_t>(bh) * num_tiles + tile_idx;
    const uint16_t* __restrict__ head_u16 =
        reinterpret_cast<const uint16_t*>(kv_data) + static_cast<int64_t>(bh) * S_kv * FA_HD;
    uint32_t* __restrict__ dst_raw = raw_lo + tile_global * 64 * 32;

    uint32_t s0 = RANS_L;
    uint32_t s1 = RANS_L;
    uint32_t s2 = RANS_L;
    uint32_t s3 = RANS_L;
    int write_pos = 8192;
    uint16_t* warp_tmp_w = warp_tmp[w];

    #pragma unroll 1
    for (int r_local = 63; r_local >= 0; --r_local) {
        const int global_row = tile_idx * 64 + r_local;
        uint64_t packed = 0ULL;
        if (global_row < S_kv) {
            packed = __ldg(reinterpret_cast<const uint64_t*>(
                head_u16 + static_cast<int64_t>(global_row) * FA_HD + lane * 4));
        }

        uint8_t exp0, raw0, exp1, raw1, exp2, raw2, exp3, raw3;
        bf16_split_u16(static_cast<uint16_t>(packed & 0xFFFFu), exp0, raw0);
        bf16_split_u16(static_cast<uint16_t>((packed >> 16) & 0xFFFFu), exp1, raw1);
        bf16_split_u16(static_cast<uint16_t>((packed >> 32) & 0xFFFFu), exp2, raw2);
        bf16_split_u16(static_cast<uint16_t>(packed >> 48), exp3, raw3);

        const uint32_t raw4 =
            static_cast<uint32_t>(raw0) |
            (static_cast<uint32_t>(raw1) << 8) |
            (static_cast<uint32_t>(raw2) << 16) |
            (static_cast<uint32_t>(raw3) << 24);
        dst_raw[r_local * 32 + lane] = raw4;

        ans_encode_symbol_fast<PROB_BITS>(exp3, lane, smem_meta, smem_mul, s3, write_pos, warp_tmp_w);
        ans_encode_symbol_fast<PROB_BITS>(exp2, lane, smem_meta, smem_mul, s2, write_pos, warp_tmp_w);
        ans_encode_symbol_fast<PROB_BITS>(exp1, lane, smem_meta, smem_mul, s1, write_pos, warp_tmp_w);
        ans_encode_symbol_fast<PROB_BITS>(exp0, lane, smem_meta, smem_mul, s0, write_pos, warp_tmp_w);
    }

    const int W = 8192 - write_pos;
    const int W_pad = (W + 1) & ~1;
    const int total_words = 256 + W_pad;

    unsigned long long my_off = 0ULL;
    if (lane == 0) {
        my_off = atomicAdd(
            reinterpret_cast<unsigned long long*>(global_cursor),
            static_cast<unsigned long long>(total_words));
        ans_meta[tile_global] = static_cast<int64_t>(
            (my_off << 16) | static_cast<unsigned long long>(total_words));
    }
    my_off = __shfl_sync(0xFFFFFFFFu, my_off, 0);

    uint32_t* __restrict__ dst_u32 = reinterpret_cast<uint32_t*>(ans_blob + my_off);
    dst_u32[lane] = s0;
    dst_u32[32 + lane] = s1;
    dst_u32[64 + lane] = s2;
    dst_u32[96 + lane] = s3;

    const int n_u32 = W_pad >> 1;
    for (int j = lane; j < n_u32; j += 32) {
        const int i0 = 2 * j;
        const uint16_t w0 = warp_tmp_w[write_pos + i0];
        const uint16_t w1 = (i0 + 1 < W) ? warp_tmp_w[write_pos + i0 + 1] : 0;
        dst_u32[128 + j] = static_cast<uint32_t>(w0) | (static_cast<uint32_t>(w1) << 16);
    }
}

template <int PROB_BITS>
__device__ __forceinline__ void decode_v4_64r_ilp4_ring_loop(
    int lane,
    int tile_idx,
    int S_kv,
    int w_words,
    uint32_t s0,
    uint32_t s1,
    uint32_t s2,
    uint32_t s3,
    const uint32_t* __restrict__ raw_lo_tile,
    const uint16_t* __restrict__ gmem_stream,
    uint16_t* __restrict__ warp_stream_smem,
    const uint32_t* __restrict__ smem_lut,
    uint16_t* __restrict__ head_out
) {
    constexpr uint32_t PROB_MASK = (1u << PROB_BITS) - 1u;
    const uint32_t lanemask_lt = (1u << lane) - 1u;

    const uint32_t* __restrict__ g_u32 = reinterpret_cast<const uint32_t*>(gmem_stream);
    uint32_t* __restrict__ s_u32 = reinterpret_cast<uint32_t*>(warp_stream_smem);
    const int total_u32 = (w_words + 1) >> 1;

    int g_u32_pos = 0;
    int loaded_words = 0;
    int read_pos = 0;
    {
        const int init_u32 = (total_u32 < 256) ? total_u32 : 256;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = j * 32 + lane;
            if (idx < init_u32) {
                s_u32[idx] = __ldg(&g_u32[idx]);
            }
        }
        g_u32_pos = init_u32;
        loaded_words = init_u32 * 2;
        __syncwarp();
    }

    auto renorm_one = [&](uint32_t& st) __attribute__((always_inline)) {
        const bool need = (st < RANS_L);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, need);
        const int off = __popc(mask & lanemask_lt);
        const uint32_t w = static_cast<uint32_t>(warp_stream_smem[(read_pos + off) & 511]);
        st = need ? ((st << 16) | w) : st;
        read_pos += __popc(mask);
    };

    #pragma unroll 2
    for (int r_local = 0; r_local < 64; ++r_local) {
        if ((loaded_words - read_pos) < 128 && g_u32_pos < total_u32) {
            const int rem = total_u32 - g_u32_pos;
            const int chunk_u32 = (rem < 128) ? rem : 128;
            const int ring_u32_base = loaded_words >> 1;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = j * 32 + lane;
                if (idx < chunk_u32) {
                    s_u32[(ring_u32_base + idx) & 255] = __ldg(&g_u32[g_u32_pos + idx]);
                }
            }
            g_u32_pos += chunk_u32;
            loaded_words += chunk_u32 * 2;
            __syncwarp();
        }

        const uint32_t e0 = smem_lut[s0 & PROB_MASK];
        const uint32_t e1 = smem_lut[s1 & PROB_MASK];
        const uint32_t e2 = smem_lut[s2 & PROB_MASK];
        const uint32_t e3 = smem_lut[s3 & PROB_MASK];

        const uint32_t raw4 = __ldg(&raw_lo_tile[r_local * 32 + lane]);

        const uint8_t sym0 = static_cast<uint8_t>(e0 & 0xFFu);
        const uint8_t sym1 = static_cast<uint8_t>(e1 & 0xFFu);
        const uint8_t sym2 = static_cast<uint8_t>(e2 & 0xFFu);
        const uint8_t sym3 = static_cast<uint8_t>(e3 & 0xFFu);

        s0 = ((e0 >> 8) & 0xFFFu) * (s0 >> PROB_BITS) + (e0 >> 20);
        s1 = ((e1 >> 8) & 0xFFFu) * (s1 >> PROB_BITS) + (e1 >> 20);
        s2 = ((e2 >> 8) & 0xFFFu) * (s2 >> PROB_BITS) + (e2 >> 20);
        s3 = ((e3 >> 8) & 0xFFFu) * (s3 >> PROB_BITS) + (e3 >> 20);

        renorm_one(s0);
        renorm_one(s1);
        renorm_one(s2);
        renorm_one(s3);

        const int global_row = tile_idx * 64 + r_local;
        if (global_row < S_kv) {
            const uint16_t bf0 = bf16_combine_u16(sym0, static_cast<uint8_t>(raw4 & 0xFFu));
            const uint16_t bf1 = bf16_combine_u16(sym1, static_cast<uint8_t>((raw4 >> 8) & 0xFFu));
            const uint16_t bf2 = bf16_combine_u16(sym2, static_cast<uint8_t>((raw4 >> 16) & 0xFFu));
            const uint16_t bf3 = bf16_combine_u16(sym3, static_cast<uint8_t>(raw4 >> 24));
            const uint64_t packed =
                static_cast<uint64_t>(bf0) |
                (static_cast<uint64_t>(bf1) << 16) |
                (static_cast<uint64_t>(bf2) << 32) |
                (static_cast<uint64_t>(bf3) << 48);
            *reinterpret_cast<uint64_t*>(
                head_out + static_cast<int64_t>(global_row) * FA_HD + lane * 4) = packed;
        }
    }
}

template <int PROB_BITS>
__global__ void ans_v4_64r_decompress_kernel(
    const uint32_t* __restrict__ raw_lo,
    const uint16_t* __restrict__ ans_blob,
    const int64_t* __restrict__ ans_meta,
    const uint32_t* __restrict__ dec_lut,
    int B,
    int H_kv,
    int S_kv,
    int num_tiles,
    __nv_bfloat16* __restrict__ kv_out
) {
    constexpr int PROB_SCALE = 1 << PROB_BITS;
    const int bh = blockIdx.y;
    if (bh >= B * H_kv) return;

    __shared__ uint32_t smem_lut[PROB_SCALE];
    alignas(16) __shared__ uint16_t warp_stream_smem[4][512];

    const int tid = threadIdx.x;  // 128 threads (4 warps/CTA, ~8 KB SMEM total)
    for (int i = tid; i < PROB_SCALE; i += 128) {
        smem_lut[i] = __ldg(&dec_lut[i]);
    }
    __syncthreads();

    const int w = tid >> 5;
    const int lane = tid & 31;
    const int tile_idx = blockIdx.x * 4 + w;
    if (tile_idx >= num_tiles) return;

    const int64_t tile_global = static_cast<int64_t>(bh) * num_tiles + tile_idx;
    const uint64_t meta = static_cast<uint64_t>(__ldg(&ans_meta[tile_global]));
    const uint64_t off = meta >> 16;
    const int w_words = static_cast<int>(meta & 0xFFFFu) - 256;

    const uint32_t* __restrict__ init_ptr = reinterpret_cast<const uint32_t*>(ans_blob + off);
    const uint32_t s0 = __ldg(&init_ptr[lane]);
    const uint32_t s1 = __ldg(&init_ptr[32 + lane]);
    const uint32_t s2 = __ldg(&init_ptr[64 + lane]);
    const uint32_t s3 = __ldg(&init_ptr[96 + lane]);

    const uint16_t* __restrict__ gmem_stream = ans_blob + off + 256;
    const uint32_t* __restrict__ raw_lo_tile = raw_lo + tile_global * 64 * 32;
    uint16_t* __restrict__ head_out =
        reinterpret_cast<uint16_t*>(kv_out) + static_cast<int64_t>(bh) * S_kv * FA_HD;

    decode_v4_64r_ilp4_ring_loop<PROB_BITS>(
        lane, tile_idx, S_kv, w_words, s0, s1, s2, s3,
        raw_lo_tile, gmem_stream, warp_stream_smem[w], smem_lut, head_out);
}

// ---------------------------------------------------------------------------
// Host Dispatch Wrappers
// ---------------------------------------------------------------------------
void launch_build_ans_tables(
    const __nv_bfloat16* kv_data,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    uint32_t* dec_lut,
    uint32_t* enc_pdf,
    uint32_t* enc_cdf,
    cudaStream_t stream) {
    const int num_heads_total = B * H_kv;
    if (num_heads_total == 0) return;
    if (prob_bits == 9) {
        build_ans_tables_kernel<9><<<num_heads_total, 256, 0, stream>>>(
            kv_data, B, H_kv, S_kv, dec_lut, enc_pdf, enc_cdf);
    } else {
        build_ans_tables_kernel<10><<<num_heads_total, 256, 0, stream>>>(
            kv_data, B, H_kv, S_kv, dec_lut, enc_pdf, enc_cdf);
    }
}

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
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    if (prob_bits == 9) {
        ans_compress_kernel<9, false, false><<<grid, 128, 0, stream>>>(
            kv_data, enc_pdf, enc_cdf, nullptr, B, H_kv, S_kv, raw_lo, word_counts, nullptr);
    } else {
        ans_compress_kernel<10, false, false><<<grid, 128, 0, stream>>>(
            kv_data, enc_pdf, enc_cdf, nullptr, B, H_kv, S_kv, raw_lo, word_counts, nullptr);
    }
}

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
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    if (prob_bits == 9) {
        ans_compress_kernel<9, true, false><<<grid, 128, 0, stream>>>(
            kv_data, enc_pdf, enc_cdf, ans_offsets, B, H_kv, S_kv, nullptr, nullptr, ans_blob);
    } else {
        ans_compress_kernel<10, true, false><<<grid, 128, 0, stream>>>(
            kv_data, enc_pdf, enc_cdf, ans_offsets, B, H_kv, S_kv, nullptr, nullptr, ans_blob);
    }
}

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
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    if (prob_bits == 9) {
        ans_decompress_tile_kernel<9><<<grid, 128, 0, stream>>>(
            raw_lo, ans_blob, ans_offsets, dec_lut, B, H_kv, S_kv, kv_out);
    } else {
        ans_decompress_tile_kernel<10><<<grid, 128, 0, stream>>>(
            raw_lo, ans_blob, ans_offsets, dec_lut, B, H_kv, S_kv, kv_out);
    }
}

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
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    if (prob_bits == 9) {
        ans_compress_kernel<9, false, true><<<grid, 128, 0, stream>>>(
            kv_data, enc_pdf, enc_cdf, nullptr, B, H_kv, S_kv, raw_lo, word_counts, nullptr);
    } else {
        ans_compress_kernel<10, false, true><<<grid, 128, 0, stream>>>(
            kv_data, enc_pdf, enc_cdf, nullptr, B, H_kv, S_kv, raw_lo, word_counts, nullptr);
    }
}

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
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    if (prob_bits == 9) {
        ans_compress_kernel<9, true, true><<<grid, 128, 0, stream>>>(
            kv_data, enc_pdf, enc_cdf, ans_offsets, B, H_kv, S_kv, nullptr, nullptr, ans_blob);
    } else {
        ans_compress_kernel<10, true, true><<<grid, 128, 0, stream>>>(
            kv_data, enc_pdf, enc_cdf, ans_offsets, B, H_kv, S_kv, nullptr, nullptr, ans_blob);
    }
}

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
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    if (prob_bits == 9) {
        ans_decompress_tile_ilp2_kernel<9><<<grid, 128, 0, stream>>>(
            raw_lo, ans_blob, ans_offsets, dec_lut, B, H_kv, S_kv, kv_out);
    } else {
        ans_decompress_tile_ilp2_kernel<10><<<grid, 128, 0, stream>>>(
            raw_lo, ans_blob, ans_offsets, dec_lut, B, H_kv, S_kv, kv_out);
    }
}

namespace {

template <bool IS_U8>
void launch_build_tables_fast_impl(
    const uint8_t* data,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    uint32_t* gmem_hist,
    uint32_t* dec_lut,
    uint32_t* enc_pdf,
    uint32_t* enc_cdf,
    uint32_t* enc_rcp_mul,
    uint32_t* enc_rcp_shift,
    cudaStream_t stream) {
    const int num_heads_total = B * H_kv;
    if (num_heads_total == 0) return;

    cudaMemsetAsync(gmem_hist, 0, static_cast<size_t>(num_heads_total) * 256 * sizeof(uint32_t), stream);

    const int chunks_per_head = min(64, max(1, (S_kv + 127) / 128));
    dim3 hist_grid(chunks_per_head, num_heads_total);
    hist_partial_kernel<IS_U8><<<hist_grid, 256, 0, stream>>>(
        data, B, H_kv, S_kv, gmem_hist);

    if (prob_bits == 9) {
        finalize_ans_tables_fast_kernel<9><<<num_heads_total, 256, 0, stream>>>(
            gmem_hist, B, H_kv, S_kv, dec_lut, enc_pdf, enc_cdf, enc_rcp_mul, enc_rcp_shift);
    } else {
        finalize_ans_tables_fast_kernel<10><<<num_heads_total, 256, 0, stream>>>(
            gmem_hist, B, H_kv, S_kv, dec_lut, enc_pdf, enc_cdf, enc_rcp_mul, enc_rcp_shift);
    }
}

template <bool IS_U8>
void launch_ans_compress_1pass_impl(
    const uint8_t* data,
    const uint32_t* enc_pdf,
    const uint32_t* enc_cdf,
    const uint32_t* enc_rcp_mul,
    const uint32_t* enc_rcp_shift,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    uint32_t* raw_lo,
    int64_t* word_counts,
    uint16_t* scratch_blob,
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    if (prob_bits == 9) {
        ans_compress_1pass_kernel<9, IS_U8><<<grid, 128, 0, stream>>>(
            data, enc_pdf, enc_cdf, enc_rcp_mul, enc_rcp_shift,
            B, H_kv, S_kv, raw_lo, word_counts, scratch_blob);
    } else {
        ans_compress_1pass_kernel<10, IS_U8><<<grid, 128, 0, stream>>>(
            data, enc_pdf, enc_cdf, enc_rcp_mul, enc_rcp_shift,
            B, H_kv, S_kv, raw_lo, word_counts, scratch_blob);
    }
}

}  // namespace

void launch_build_ans_tables_fast(
    const __nv_bfloat16* kv_data,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    uint32_t* gmem_hist,
    uint32_t* dec_lut,
    uint32_t* enc_pdf,
    uint32_t* enc_cdf,
    uint32_t* enc_rcp_mul,
    uint32_t* enc_rcp_shift,
    cudaStream_t stream) {
    launch_build_tables_fast_impl<false>(
        reinterpret_cast<const uint8_t*>(kv_data),
        B, H_kv, S_kv, prob_bits,
        gmem_hist, dec_lut, enc_pdf, enc_cdf, enc_rcp_mul, enc_rcp_shift, stream);
}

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
    int64_t* word_counts,
    uint16_t* scratch_blob,
    cudaStream_t stream) {
    launch_ans_compress_1pass_impl<false>(
        reinterpret_cast<const uint8_t*>(kv_data),
        enc_pdf, enc_cdf, enc_rcp_mul, enc_rcp_shift,
        B, H_kv, S_kv, prob_bits, raw_lo, word_counts, scratch_blob, stream);
}

void launch_ans_compact_blob(
    const uint16_t* scratch_blob,
    const int64_t* ans_offsets,
    int B,
    int H_kv,
    int num_tiles,
    uint16_t* ans_blob,
    cudaStream_t stream) {
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    ans_compact_blob_kernel<<<grid, 128, 0, stream>>>(
        scratch_blob, ans_offsets, B, H_kv, num_tiles, ans_blob);
}

void launch_ans_decompress_to_paged_kv(
    const uint32_t* raw_lo,
    const uint16_t* ans_blob,
    const int64_t* ans_offsets,
    const uint32_t* dec_lut,
    const int32_t* block_table,
    int B,
    int H_kv,
    int S_kv,
    int num_pages,
    int prob_bits,
    __nv_bfloat16* paged_kv,
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    if (prob_bits == 9) {
        ans_decompress_to_paged_kv_kernel<9><<<grid, 128, 0, stream>>>(
            raw_lo, ans_blob, ans_offsets, dec_lut, block_table,
            B, H_kv, S_kv, num_pages, paged_kv);
    } else {
        ans_decompress_to_paged_kv_kernel<10><<<grid, 128, 0, stream>>>(
            raw_lo, ans_blob, ans_offsets, dec_lut, block_table,
            B, H_kv, S_kv, num_pages, paged_kv);
    }
}

void launch_scatter_to_paged_kv(
    const __nv_bfloat16* kv_in,
    const int32_t* block_table,
    int B,
    int H_kv,
    int S_kv,
    int num_pages,
    __nv_bfloat16* paged_kv,
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    scatter_to_paged_kv_kernel<<<grid, 128, 0, stream>>>(
        kv_in, block_table, B, H_kv, S_kv, num_pages, paged_kv);
}

void launch_build_ans_tables_u8(
    const uint8_t* data,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    uint32_t* gmem_hist,
    uint32_t* dec_lut,
    uint32_t* enc_pdf,
    uint32_t* enc_cdf,
    uint32_t* enc_rcp_mul,
    uint32_t* enc_rcp_shift,
    cudaStream_t stream) {
    launch_build_tables_fast_impl<true>(
        data, B, H_kv, S_kv, prob_bits,
        gmem_hist, dec_lut, enc_pdf, enc_cdf, enc_rcp_mul, enc_rcp_shift, stream);
}

void launch_ans_compress_u8_1pass(
    const uint8_t* data,
    const uint32_t* enc_pdf,
    const uint32_t* enc_cdf,
    const uint32_t* enc_rcp_mul,
    const uint32_t* enc_rcp_shift,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    int64_t* word_counts,
    uint16_t* scratch_blob,
    cudaStream_t stream) {
    launch_ans_compress_1pass_impl<true>(
        data, enc_pdf, enc_cdf, enc_rcp_mul, enc_rcp_shift,
        B, H_kv, S_kv, prob_bits, nullptr, word_counts, scratch_blob, stream);
}

void launch_ans_decompress_u8_ilp2(
    const uint16_t* ans_blob,
    const int64_t* ans_offsets,
    const uint32_t* dec_lut,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    uint8_t* out_data,
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid(num_tiles, B * H_kv);
    if (prob_bits == 9) {
        ans_decompress_u8_ilp2_kernel<9><<<grid, 128, 0, stream>>>(
            ans_blob, ans_offsets, dec_lut, B, H_kv, S_kv, out_data);
    } else {
        ans_decompress_u8_ilp2_kernel<10><<<grid, 128, 0, stream>>>(
            ans_blob, ans_offsets, dec_lut, B, H_kv, S_kv, out_data);
    }
}

void launch_build_ans_tables_layer(
    const __nv_bfloat16* kv_data,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    uint64_t* gmem_hist_u64,
    uint32_t* dec_lut,
    uint32_t* enc_pdf,
    uint32_t* enc_cdf,
    uint32_t* enc_rcp_mul,
    uint32_t* enc_rcp_shift,
    cudaStream_t stream) {
    const int num_heads_total = B * H_kv;
    if (num_heads_total == 0) return;
    cudaMemsetAsync(gmem_hist_u64, 0, 256 * sizeof(uint64_t), stream);

    const int max_chunks_by_seq = max(1, (S_kv + 127) / 128);
    const int target_chunks = max(1, (2048 + num_heads_total - 1) / num_heads_total);
    const int chunks_per_head = min(64, min(max_chunks_by_seq, target_chunks));
    dim3 hist_grid(chunks_per_head, num_heads_total);
    hist_partial_layer_kernel<<<hist_grid, 256, 0, stream>>>(
        kv_data, B, H_kv, S_kv, gmem_hist_u64);

    if (prob_bits == 9) {
        finalize_ans_tables_layer_kernel<9><<<1, 256, 0, stream>>>(
            gmem_hist_u64, B, H_kv, S_kv, dec_lut, enc_pdf, enc_cdf, enc_rcp_mul, enc_rcp_shift);
    } else {
        finalize_ans_tables_layer_kernel<10><<<1, 256, 0, stream>>>(
            gmem_hist_u64, B, H_kv, S_kv, dec_lut, enc_pdf, enc_cdf, enc_rcp_mul, enc_rcp_shift);
    }
}

void launch_ans_v4_64r_compress_atomic(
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
    uint16_t* ans_blob,
    int64_t* ans_meta,
    uint64_t* global_cursor,
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    cudaMemsetAsync(global_cursor, 0, sizeof(uint64_t), stream);
    dim3 grid((num_tiles + 1) / 2, B * H_kv);
    if (prob_bits == 9) {
        ans_v4_64r_compress_atomic_kernel<9><<<grid, 64, 0, stream>>>(
            kv_data, enc_pdf, enc_cdf, enc_rcp_mul, enc_rcp_shift,
            B, H_kv, S_kv, num_tiles, raw_lo, ans_blob, ans_meta, global_cursor);
    } else {
        ans_v4_64r_compress_atomic_kernel<10><<<grid, 64, 0, stream>>>(
            kv_data, enc_pdf, enc_cdf, enc_rcp_mul, enc_rcp_shift,
            B, H_kv, S_kv, num_tiles, raw_lo, ans_blob, ans_meta, global_cursor);
    }
}

void launch_ans_v4_64r_decompress(
    const uint32_t* raw_lo,
    const uint16_t* ans_blob,
    const int64_t* ans_meta,
    const uint32_t* dec_lut,
    int B,
    int H_kv,
    int S_kv,
    int prob_bits,
    __nv_bfloat16* kv_out,
    cudaStream_t stream) {
    const int num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    if (B * H_kv == 0 || num_tiles == 0) return;
    dim3 grid((num_tiles + 3) / 4, B * H_kv);
    if (prob_bits == 9) {
        ans_v4_64r_decompress_kernel<9><<<grid, 128, 0, stream>>>(
            raw_lo, ans_blob, ans_meta, dec_lut, B, H_kv, S_kv, num_tiles, kv_out);
    } else {
        ans_v4_64r_decompress_kernel<10><<<grid, 128, 0, stream>>>(
            raw_lo, ans_blob, ans_meta, dec_lut, B, H_kv, S_kv, num_tiles, kv_out);
    }
}

}  // namespace zipcake_ans_fa2

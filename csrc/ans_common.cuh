#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "kernels.h"

namespace zipcake_ans_fa2 {

// rANS lower bound for 16-bit renormalization
constexpr uint32_t RANS_L = 1u << 16;

// Log2(e) for exp2f conversion in online softmax
constexpr float LOG2_E = 1.4426950408889634f;

// ---------------------------------------------------------------------------
// BF16 <-> (exp_sym, raw_lo) bit split matching ZipCake / DietGPU
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint16_t bf16_to_u16(__nv_bfloat16 v) {
    return *reinterpret_cast<const uint16_t*>(&v);
}

__device__ __forceinline__ __nv_bfloat16 u16_to_bf16(uint16_t u) {
    return *reinterpret_cast<const __nv_bfloat16*>(&u);
}

__device__ __forceinline__ void bf16_split_u16(
    uint16_t u,
    uint8_t& exp_sym,
    uint8_t& raw_lo) {
    uint16_t r = static_cast<uint16_t>((u << 1) | (u >> 15));
    exp_sym = static_cast<uint8_t>(r >> 8);
    raw_lo = static_cast<uint8_t>(r & 0xFFu);
}

__device__ __forceinline__ uint16_t bf16_combine_u16(
    uint8_t exp_sym,
    uint8_t raw_lo) {
    uint16_t r = (static_cast<uint16_t>(exp_sym) << 8) | static_cast<uint16_t>(raw_lo);
    return static_cast<uint16_t>((r >> 1) | (r << 15));
}

// ---------------------------------------------------------------------------
// SMEM XOR Swizzle for [64, 128] BF16 tiles (row in [0..63], col in [0..127])
// ---------------------------------------------------------------------------
__device__ __forceinline__ int swizzle_col8(int row, int col8) {
    return col8 ^ (row & 7);
}

__device__ __forceinline__ int swizzle_elem_offset(int row, int col) {
    int col8 = col >> 3;
    int sw_col8 = swizzle_col8(row, col8);
    return (row << 7) + (sw_col8 << 3) + (col & 7);
}

// ---------------------------------------------------------------------------
// PTX Helpers for Ampere / Hopper (sm_80+)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t cvta_to_shared_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = cvta_to_shared_u32(smem_ptr);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr)
        : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

template <int BAR_ID, int THREADS>
__device__ __forceinline__ void bar_sync() {
    asm volatile("bar.sync %0, %1;\n" :: "n"(BAR_ID), "n"(THREADS) : "memory");
}

template <int BAR_ID, int THREADS>
__device__ __forceinline__ void bar_arrive() {
    asm volatile("bar.arrive %0, %1;\n" :: "n"(BAR_ID), "n"(THREADS) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    const void* smem_ptr) {
    uint32_t addr = cvta_to_shared_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    const void* smem_ptr) {
    uint32_t addr = cvta_to_shared_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1,
    float c0,
    float c1,
    float c2,
    float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float v0, float v1) {
    __nv_bfloat162 bf2 = __float22bfloat162_rn(make_float2(v0, v1));
    return *reinterpret_cast<const uint32_t*>(&bf2);
}

// ---------------------------------------------------------------------------
// v1/v2 Warp-Coalesced ILP=1 rANS Decode
// ---------------------------------------------------------------------------
template <int PROB_BITS>
__device__ __forceinline__ void decode_warp_tile_to_swizzled_smem(
    int warp_in_group,
    int lane,
    int tile_idx,
    int bh_idx,
    int num_tiles,
    const uint32_t* __restrict__ raw_lo,
    const uint16_t* __restrict__ ans_blob,
    const int64_t* __restrict__ ans_offsets,
    const uint32_t* __restrict__ smem_lut,
    uint16_t* __restrict__ dst_smem_u16
) {
    constexpr uint32_t PROB_MASK = (1u << PROB_BITS) - 1u;
    const uint32_t lanemask_lt = (1u << lane) - 1u;

    const int64_t wt = (static_cast<int64_t>(bh_idx) * num_tiles + tile_idx) * 4 + warp_in_group;
    const int64_t off = ans_offsets[wt];

    uint32_t state = reinterpret_cast<const uint32_t*>(ans_blob + off)[lane];
    const uint16_t* __restrict__ stream = ans_blob + off + 64;
    const uint32_t* __restrict__ raw_lo_warp = raw_lo + (wt * 16) * 32;

    int read_pos = 0;

    #pragma unroll 1
    for (int r_local = 0; r_local < 16; ++r_local) {
        const uint32_t raw4 = __ldg(&raw_lo_warp[r_local * 32 + lane]);
        uint16_t bf[4];

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t entry = smem_lut[state & PROB_MASK];
            const uint8_t sym = static_cast<uint8_t>(entry & 0xFFu);
            const uint32_t pdf = (entry >> 8) & 0xFFFu;
            const uint32_t delta = entry >> 20;

            state = pdf * (state >> PROB_BITS) + delta;

            const bool need = (state < RANS_L);
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, need);
            if (need) {
                const int r_off = __popc(mask & lanemask_lt);
                const uint16_t word = __ldg(&stream[read_pos + r_off]);
                state = (state << 16) | static_cast<uint32_t>(word);
            }
            read_pos += __popc(mask);

            const uint8_t raw_byte = static_cast<uint8_t>((raw4 >> (8 * c)) & 0xFFu);
            bf[c] = bf16_combine_u16(sym, raw_byte);
        }

        const int row = warp_in_group * 16 + r_local;
        const int col8 = lane >> 1;
        const int sw_col8 = swizzle_col8(row, col8);
        const int half_offset = (lane & 1) * 4;
        const int smem_idx = (row << 7) + (sw_col8 << 3) + half_offset;

        uint64_t packed =
            static_cast<uint64_t>(bf[0]) |
            (static_cast<uint64_t>(bf[1]) << 16) |
            (static_cast<uint64_t>(bf[2]) << 32) |
            (static_cast<uint64_t>(bf[3]) << 48);
        *reinterpret_cast<uint64_t*>(dst_smem_u16 + smem_idx) = packed;
    }
}

template <int PROB_BITS>
__device__ __forceinline__ void decode_warp_tile_to_gmem(
    int warp_in_group,
    int lane,
    int tile_idx,
    int bh_idx,
    int num_tiles,
    int S_kv,
    const uint32_t* __restrict__ raw_lo,
    const uint16_t* __restrict__ ans_blob,
    const int64_t* __restrict__ ans_offsets,
    const uint32_t* __restrict__ smem_lut,
    uint16_t* __restrict__ kv_out_u16
) {
    constexpr uint32_t PROB_MASK = (1u << PROB_BITS) - 1u;
    const uint32_t lanemask_lt = (1u << lane) - 1u;

    const int64_t wt = (static_cast<int64_t>(bh_idx) * num_tiles + tile_idx) * 4 + warp_in_group;
    const int64_t off = ans_offsets[wt];

    uint32_t state = reinterpret_cast<const uint32_t*>(ans_blob + off)[lane];
    const uint16_t* __restrict__ stream = ans_blob + off + 64;
    const uint32_t* __restrict__ raw_lo_warp = raw_lo + (wt * 16) * 32;

    uint16_t* __restrict__ head_out = kv_out_u16 + static_cast<int64_t>(bh_idx) * S_kv * FA_HD;

    int read_pos = 0;

    #pragma unroll 1
    for (int r_local = 0; r_local < 16; ++r_local) {
        const uint32_t raw4 = __ldg(&raw_lo_warp[r_local * 32 + lane]);
        uint16_t bf[4];

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t entry = smem_lut[state & PROB_MASK];
            const uint8_t sym = static_cast<uint8_t>(entry & 0xFFu);
            const uint32_t pdf = (entry >> 8) & 0xFFFu;
            const uint32_t delta = entry >> 20;

            state = pdf * (state >> PROB_BITS) + delta;

            const bool need = (state < RANS_L);
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, need);
            if (need) {
                const int r_off = __popc(mask & lanemask_lt);
                const uint16_t word = __ldg(&stream[read_pos + r_off]);
                state = (state << 16) | static_cast<uint32_t>(word);
            }
            read_pos += __popc(mask);

            const uint8_t raw_byte = static_cast<uint8_t>((raw4 >> (8 * c)) & 0xFFu);
            bf[c] = bf16_combine_u16(sym, raw_byte);
        }

        const int global_row = tile_idx * 64 + warp_in_group * 16 + r_local;
        if (global_row < S_kv) {
            const int col_base = lane * 4;
            uint64_t packed =
                static_cast<uint64_t>(bf[0]) |
                (static_cast<uint64_t>(bf[1]) << 16) |
                (static_cast<uint64_t>(bf[2]) << 32) |
                (static_cast<uint64_t>(bf[3]) << 48);
            *reinterpret_cast<uint64_t*>(head_out + static_cast<int64_t>(global_row) * FA_HD + col_base) = packed;
        }
    }
}

// ---------------------------------------------------------------------------
// v3 ILP=2 SMEM-Staged Branchless rANS Decode (Unified across SMEM, Linear GMEM, PagedKV, and U8)
// DST_MODE:
//   0 = swizzled BF16 SMEM [64, 128]
//   1 = linear BF16 GMEM [B, H_kv, S_kv, 128]
//   2 = paged BF16 GMEM [num_blocks, 16, H_kv, 128] (dst_ptr pre-offset to [phys_block, 0, h_kv, 0])
//   3 = linear U8 GMEM   [B, H_kv, S_kv, 128] (no raw_lo; dst_ptr is raw byte pointer cast to uint16_t*)
// Header per warp-tile: 64 uint16 init_states0 + 64 uint16 init_states1 = 128 words
// ---------------------------------------------------------------------------
template <int PROB_BITS, int DST_MODE, bool USE_SMEM>
__device__ __forceinline__ void decode_warp_tile_ilp2_loop(
    int warp_in_group,
    int lane,
    int tile_idx,
    int bh_idx,
    int S_kv,
    int H_kv,
    uint32_t s0,
    uint32_t s1,
    const uint32_t* __restrict__ raw_lo_warp,
    const uint16_t* __restrict__ gmem_stream,
    const uint16_t* __restrict__ warp_stream_smem,
    const uint32_t* __restrict__ smem_lut,
    uint16_t* __restrict__ dst_ptr
) {
    constexpr uint32_t PROB_MASK = (1u << PROB_BITS) - 1u;
    constexpr bool HAS_RAW_LO = (DST_MODE != 3);
    const uint32_t lanemask_lt = (1u << lane) - 1u;
    int read_pos = 0;

    #pragma unroll 1
    for (int r_local = 0; r_local < 16; ++r_local) {
        const uint32_t raw4 = HAS_RAW_LO ? __ldg(&raw_lo_warp[r_local * 32 + lane]) : 0u;
        (void)raw4;
        uint16_t bf[4] = {0, 0, 0, 0};
        (void)bf;
        uint32_t out_u8_packed = 0;
        (void)out_u8_packed;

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

            // Renormalize state 0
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

            // Renormalize state 1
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
            if constexpr (HAS_RAW_LO) {
                const uint8_t rb0 = static_cast<uint8_t>((raw4 >> (8 * c0)) & 0xFFu);
                const uint8_t rb1 = static_cast<uint8_t>((raw4 >> (8 * c1)) & 0xFFu);
                bf[c0] = bf16_combine_u16(sym0, rb0);
                bf[c1] = bf16_combine_u16(sym1, rb1);
            } else {
                out_u8_packed |= (static_cast<uint32_t>(sym0) << (8 * c0)) |
                                 (static_cast<uint32_t>(sym1) << (8 * c1));
            }
        }

        if constexpr (DST_MODE == 0) {
            const uint64_t packed =
                static_cast<uint64_t>(bf[0]) |
                (static_cast<uint64_t>(bf[1]) << 16) |
                (static_cast<uint64_t>(bf[2]) << 32) |
                (static_cast<uint64_t>(bf[3]) << 48);
            const int row = warp_in_group * 16 + r_local;
            const int col8 = lane >> 1;
            const int sw_col8 = swizzle_col8(row, col8);
            const int half_offset = (lane & 1) * 4;
            const int smem_idx = (row << 7) + (sw_col8 << 3) + half_offset;
            *reinterpret_cast<uint64_t*>(dst_ptr + smem_idx) = packed;
        } else {
            const int global_row = tile_idx * 64 + warp_in_group * 16 + r_local;
            if (global_row < S_kv) {
                if constexpr (DST_MODE == 1) {
                    const uint64_t packed =
                        static_cast<uint64_t>(bf[0]) |
                        (static_cast<uint64_t>(bf[1]) << 16) |
                        (static_cast<uint64_t>(bf[2]) << 32) |
                        (static_cast<uint64_t>(bf[3]) << 48);
                    uint16_t* head_out = dst_ptr + static_cast<int64_t>(bh_idx) * S_kv * FA_HD;
                    *reinterpret_cast<uint64_t*>(
                        head_out + static_cast<int64_t>(global_row) * FA_HD + lane * 4) = packed;
                } else if constexpr (DST_MODE == 2) {
                    const uint64_t packed =
                        static_cast<uint64_t>(bf[0]) |
                        (static_cast<uint64_t>(bf[1]) << 16) |
                        (static_cast<uint64_t>(bf[2]) << 32) |
                        (static_cast<uint64_t>(bf[3]) << 48);
                    *reinterpret_cast<uint64_t*>(
                        dst_ptr + static_cast<int64_t>(r_local) * H_kv * FA_HD + lane * 4) = packed;
                } else {
                    uint8_t* head_u8 = reinterpret_cast<uint8_t*>(dst_ptr) +
                                       static_cast<int64_t>(bh_idx) * S_kv * FA_HD;
                    *reinterpret_cast<uint32_t*>(
                        head_u8 + static_cast<int64_t>(global_row) * FA_HD + lane * 4) = out_u8_packed;
                }
            }
        }
    }
}

template <int PROB_BITS, int DST_MODE>
__device__ __forceinline__ void decode_warp_tile_ilp2_impl(
    int warp_in_group,
    int lane,
    int tile_idx,
    int bh_idx,
    int num_tiles,
    int S_kv,
    int H_kv,
    const uint32_t* __restrict__ raw_lo,
    const uint16_t* __restrict__ ans_blob,
    const int64_t* __restrict__ ans_offsets,
    const uint32_t* __restrict__ smem_lut,
    uint16_t* __restrict__ warp_stream_smem,  // V3_SMEM_STAGE_WORDS uint16s for this warp
    uint16_t* __restrict__ dst_ptr
) {
    const int64_t wt = (static_cast<int64_t>(bh_idx) * num_tiles + tile_idx) * 4 + warp_in_group;
    const int64_t off = ans_offsets[wt];
    const int64_t next_off = ans_offsets[wt + 1];
    const int w_words = static_cast<int>(next_off - off) - 128;

    const uint32_t* __restrict__ init_ptr = reinterpret_cast<const uint32_t*>(ans_blob + off);
    const uint32_t s0 = __ldg(&init_ptr[lane]);
    const uint32_t s1 = __ldg(&init_ptr[32 + lane]);
    const uint16_t* __restrict__ gmem_stream = ans_blob + off + 128;
    const uint32_t* __restrict__ raw_lo_warp = (DST_MODE != 3) ? (raw_lo + (wt * 16) * 32) : nullptr;

    if (w_words <= V3_FAST_MAX_WORDS) {
        const uint32_t* __restrict__ g_u32 = reinterpret_cast<const uint32_t*>(gmem_stream);
        uint32_t* __restrict__ s_u32 = reinterpret_cast<uint32_t*>(warp_stream_smem);
        const int w_u32 = (w_words + 1) >> 1;
        for (int i = lane; i < w_u32; i += 32) {
            s_u32[i] = __ldg(&g_u32[i]);
        }
        __syncwarp();
        decode_warp_tile_ilp2_loop<PROB_BITS, DST_MODE, true>(
            warp_in_group, lane, tile_idx, bh_idx, S_kv, H_kv,
            s0, s1, raw_lo_warp, gmem_stream, warp_stream_smem, smem_lut, dst_ptr);
    } else {
        decode_warp_tile_ilp2_loop<PROB_BITS, DST_MODE, false>(
            warp_in_group, lane, tile_idx, bh_idx, S_kv, H_kv,
            s0, s1, raw_lo_warp, gmem_stream, warp_stream_smem, smem_lut, dst_ptr);
    }
}

template <int PROB_BITS>
__device__ __forceinline__ void decode_warp_tile_ilp2_to_swizzled_smem(
    int warp_in_group,
    int lane,
    int tile_idx,
    int bh_idx,
    int num_tiles,
    const uint32_t* __restrict__ raw_lo,
    const uint16_t* __restrict__ ans_blob,
    const int64_t* __restrict__ ans_offsets,
    const uint32_t* __restrict__ smem_lut,
    uint16_t* __restrict__ warp_stream_smem,
    uint16_t* __restrict__ dst_smem_u16
) {
    decode_warp_tile_ilp2_impl<PROB_BITS, 0>(
        warp_in_group, lane, tile_idx, bh_idx, num_tiles, 0, 1,
        raw_lo, ans_blob, ans_offsets, smem_lut, warp_stream_smem, dst_smem_u16);
}

template <int PROB_BITS>
__device__ __forceinline__ void decode_warp_tile_ilp2_to_gmem(
    int warp_in_group,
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
    uint16_t* __restrict__ kv_out_u16
) {
    decode_warp_tile_ilp2_impl<PROB_BITS, 1>(
        warp_in_group, lane, tile_idx, bh_idx, num_tiles, S_kv, 1,
        raw_lo, ans_blob, ans_offsets, smem_lut, warp_stream_smem, kv_out_u16);
}

template <int PROB_BITS>
__device__ __forceinline__ void decode_warp_tile_ilp2_to_paged_kv(
    int warp_in_group,
    int lane,
    int tile_idx,
    int bh_idx,
    int num_tiles,
    int S_kv,
    int H_kv,
    const uint32_t* __restrict__ raw_lo,
    const uint16_t* __restrict__ ans_blob,
    const int64_t* __restrict__ ans_offsets,
    const uint32_t* __restrict__ smem_lut,
    uint16_t* __restrict__ warp_stream_smem,
    uint16_t* __restrict__ paged_block_head_u16
) {
    decode_warp_tile_ilp2_impl<PROB_BITS, 2>(
        warp_in_group, lane, tile_idx, bh_idx, num_tiles, S_kv, H_kv,
        raw_lo, ans_blob, ans_offsets, smem_lut, warp_stream_smem, paged_block_head_u16);
}

template <int PROB_BITS>
__device__ __forceinline__ void decode_warp_tile_ilp2_u8_to_gmem(
    int warp_in_group,
    int lane,
    int tile_idx,
    int bh_idx,
    int num_tiles,
    int S_kv,
    const uint16_t* __restrict__ ans_blob,
    const int64_t* __restrict__ ans_offsets,
    const uint32_t* __restrict__ smem_lut,
    uint16_t* __restrict__ warp_stream_smem,
    uint8_t* __restrict__ out_u8
) {
    decode_warp_tile_ilp2_impl<PROB_BITS, 3>(
        warp_in_group, lane, tile_idx, bh_idx, num_tiles, S_kv, 1,
        nullptr, ans_blob, ans_offsets, smem_lut, warp_stream_smem,
        reinterpret_cast<uint16_t*>(out_u8));
}

}  // namespace zipcake_ans_fa2

import argparse
import json
from typing import Callable, Dict, List

import torch

import ans_fa2
from bench_mega_kernel import L2Flusher, bf16_exponent_entropy, make_zipcake_like_kv, measure_ms


def measure_stream_ms(fn: Callable[[], object], warmup: int = 4, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    lo = max(1, len(times) // 5)
    hi = max(lo + 1, len(times) - lo)
    return sum(times[lo:hi]) / (hi - lo)


def make_heavy_outlier_kv(B: int, H_kv: int, S_kv: int, D: int = 128, seed: int = 77) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((B, H_kv, S_kv, D), device="cuda", dtype=torch.float32, generator=gen) * 0.25
    scale = torch.ones((1, H_kv, 1, D), device="cuda", dtype=torch.float32)
    scale[..., ::8] = 8.0
    return (x * scale).to(torch.bfloat16)


def make_paged_chunks_kv(kv: torch.Tensor, chunk_tokens: int, prob_bits: int = 10):
    B, H_kv, S_kv, D = kv.shape
    raw_chunks = []
    comp_chunks = []
    total_comp_bytes = 0
    for pos in range(0, S_kv, chunk_tokens):
        end = min(S_kv, pos + chunk_tokens)
        sub = kv[:, :, pos:end, :].contiguous()
        ckv = ans_fa2.compress_kv_v3_fast(sub, prob_bits=prob_bits)
        total_comp_bytes += ckv.compressed_bytes
        raw_chunks.append(
            {
                "tensor": sub.cpu().pin_memory(),
                "chunk_len": end - pos,
                "chunk_end": end,
                "H_kv": H_kv,
            }
        )
        comp_chunks.append(
            {
                "raw_lo": ckv.raw_lo.cpu().pin_memory(),
                "ans_blob": ckv.ans_blob.cpu().pin_memory(),
                "ans_offsets": ckv.ans_offsets.cpu().pin_memory(),
                "dec_lut": ckv.dec_lut.cpu().pin_memory(),
                "chunk_len": end - pos,
                "chunk_end": end,
                "num_tiles": (end - pos + 63) // 64,
                "H_kv": H_kv,
                "prob_bits": prob_bits,
            }
        )
    return raw_chunks, comp_chunks, total_comp_bytes


def run_exp1_fast_encoder(flusher: L2Flusher) -> List[Dict]:
    print("\n" + "=" * 95)
    print("EXP 1: Fast 1-Pass BF16 rANS Encoder (Multi-SM Hist + Barrett __umulhi + Pool)")
    print("=" * 95)
    rows = []
    pool = ans_fa2.CompressScratchPool(1, 8, 32768, prob_bits=10)

    for S_kv in (4096, 16384, 32768):
        kv = make_zipcake_like_kv(1, 8, S_kv, 128, seed=100 + S_kv)
        raw_bytes = kv.numel() * 2
        for prob_bits in (9, 10):
            t_old = measure_ms(lambda: ans_fa2.compress_kv_v3(kv, prob_bits=prob_bits), flusher, warmup=4, iters=12)
            t_fast = measure_ms(
                lambda: ans_fa2.compress_kv_v3_fast(kv, prob_bits=prob_bits), flusher, warmup=5, iters=15
            )
            t_pool = measure_ms(
                lambda: ans_fa2.compress_kv_v3_fast_pool(kv, pool, prob_bits=prob_bits),
                flusher,
                warmup=5,
                iters=20,
            )
            ckv = ans_fa2.compress_kv_v3_fast(kv, prob_bits=prob_bits)
            decomp_out = torch.empty_like(kv)
            t_dec = measure_ms(
                lambda: ans_fa2.decompress_kv_v3(ckv, out=decomp_out), flusher, warmup=5, iters=20
            )

            row = {
                "S_kv": S_kv,
                "prob_bits": prob_bits,
                "raw_mb": round(raw_bytes / 1024**2, 2),
                "comp_mb": round(ckv.compressed_bytes / 1024**2, 2),
                "ratio": round(ckv.compression_ratio, 4),
                "old_2pass_ms": round(t_old, 3),
                "fast_exact_ms": round(t_fast, 3),
                "fast_pool_ms": round(t_pool, 3),
                "decomp_ms": round(t_dec, 3),
                "old_gbps": round((raw_bytes / 1e9) / (t_old / 1e3), 1),
                "fast_exact_gbps": round((raw_bytes / 1e9) / (t_fast / 1e3), 1),
                "fast_pool_gbps": round((raw_bytes / 1e9) / (t_pool / 1e3), 1),
                "decomp_gbps": round((raw_bytes / 1e9) / (t_dec / 1e3), 1),
                "speedup_pool_vs_old": round(t_old / t_pool, 2),
            }
            rows.append(row)
            print(
                f"S_kv={S_kv:5d} p={prob_bits:2d} | Old={t_old:6.3f}ms ({row['old_gbps']:5.1f} GB/s) | "
                f"FastAlloc={t_fast:6.3f}ms ({row['fast_exact_gbps']:5.1f} GB/s) | "
                f"FastPool={t_pool:6.3f}ms ({row['fast_pool_gbps']:5.1f} GB/s, {row['speedup_pool_vs_old']:4.2f}x) | "
                f"Decomp={t_dec:5.3f}ms ({row['decomp_gbps']:6.1f} GB/s)"
            )
    return rows


def run_exp2_pcie_to_paged_kv() -> Dict:
    print("\n" + "=" * 95)
    print("EXP 2: PCIe-to-PagedKV Load Throughput (Closing ZipCake 80 -> 46 GB/s Gap)")
    print("=" * 95)
    B, H_kv, D, chunk_tokens, prob_bits = 1, 8, 128, 4096, 10

    # Measure raw Pinned H2D ceiling first
    host_64m = torch.randint(0, 127, (64 * 1024 * 1024,), dtype=torch.uint8).pin_memory()
    gpu_64m = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    t_raw_h2d = measure_stream_ms(lambda: gpu_64m.copy_(host_64m, non_blocking=True), warmup=4, iters=15)
    pcie_ceiling_gbps = (host_64m.numel() / 1e9) / (t_raw_h2d / 1e3)
    print(f"Raw Pinned H2D (64 MiB): {t_raw_h2d:.3f} ms ({pcie_ceiling_gbps:.1f} GB/s)")
    del host_64m, gpu_64m

    rows = []
    for S_kv in (16384, 32768, 65536):
        k = make_zipcake_like_kv(B, H_kv, S_kv, D, seed=10 + S_kv)
        v = make_zipcake_like_kv(B, H_kv, S_kv, D, seed=20 + S_kv)
        k_raw, k_comp, k_cbytes = make_paged_chunks_kv(k, chunk_tokens, prob_bits)
        v_raw, v_comp, v_cbytes = make_paged_chunks_kv(v, chunk_tokens, prob_bits)
        raw_kv_bytes = (k.numel() + v.numel()) * 2
        comp_kv_bytes = k_cbytes + v_cbytes

        num_pages = (S_kv + 15) // 16
        gen = torch.Generator(device="cuda").manual_seed(900 + S_kv)
        perm = torch.randperm(B * num_pages, generator=gen, device="cuda", dtype=torch.int32)
        block_table = perm.view(B, num_pages).contiguous()

        paged_k = torch.empty((num_pages, 16, H_kv, D), device="cuda", dtype=torch.bfloat16)
        paged_v = torch.empty((num_pages, 16, H_kv, D), device="cuda", dtype=torch.bfloat16)

        max_tiles = (chunk_tokens + 63) // 64
        max_wt = B * H_kv * max_tiles * 4
        max_words = max_wt * 2176
        prob_scale = 1 << prob_bits

        raw_ring = [
            (
                torch.empty((B, H_kv, chunk_tokens, D), device="cuda", dtype=torch.bfloat16),
                torch.empty((B, H_kv, chunk_tokens, D), device="cuda", dtype=torch.bfloat16),
            )
            for _ in range(2)
        ]
        comp_ring = [
            {
                "k_raw_lo": torch.empty((B, H_kv, max_tiles, 4, 16, 32), device="cuda", dtype=torch.int32),
                "k_ans_blob": torch.empty(max_words, device="cuda", dtype=torch.int16),
                "k_ans_offsets": torch.empty(max_wt + 1, device="cuda", dtype=torch.int64),
                "k_dec_lut": torch.empty((B, H_kv, prob_scale), device="cuda", dtype=torch.int32),
                "v_raw_lo": torch.empty((B, H_kv, max_tiles, 4, 16, 32), device="cuda", dtype=torch.int32),
                "v_ans_blob": torch.empty(max_words, device="cuda", dtype=torch.int16),
                "v_ans_offsets": torch.empty(max_wt + 1, device="cuda", dtype=torch.int64),
                "v_dec_lut": torch.empty((B, H_kv, prob_scale), device="cuda", dtype=torch.int32),
            }
            for _ in range(2)
        ]
        decomp_tmp_k = torch.empty((B, H_kv, chunk_tokens, D), device="cuda", dtype=torch.bfloat16)
        decomp_tmp_v = torch.empty((B, H_kv, chunk_tokens, D), device="cuda", dtype=torch.bfloat16)

        h2d_stream = torch.cuda.Stream()
        comp_stream = torch.cuda.current_stream()
        h2d_done = [torch.cuda.Event(), torch.cuda.Event()]
        comp_done = [torch.cuda.Event(), torch.cuda.Event()]
        num_chunks = len(k_raw)
        pages_per_chunk = chunk_tokens // 16
        bt_slices = [
            block_table[:, ci * pages_per_chunk : (ci + 1) * pages_per_chunk].contiguous()
            for ci in range(num_chunks)
        ]

        def run_uncomp_h2d_scatter():
            comp_done[0].record(comp_stream)
            comp_done[1].record(comp_stream)
            for cidx in range(num_chunks):
                slot = cidx & 1
                if cidx == 0:
                    with torch.cuda.stream(h2d_stream):
                        h2d_stream.wait_event(comp_done[0])
                        raw_ring[0][0].copy_(k_raw[0]["tensor"], non_blocking=True)
                        raw_ring[0][1].copy_(v_raw[0]["tensor"], non_blocking=True)
                        h2d_done[0].record(h2d_stream)
                if cidx + 1 < num_chunks:
                    ns = slot ^ 1
                    with torch.cuda.stream(h2d_stream):
                        h2d_stream.wait_event(comp_done[ns])
                        raw_ring[ns][0].copy_(k_raw[cidx + 1]["tensor"], non_blocking=True)
                        raw_ring[ns][1].copy_(v_raw[cidx + 1]["tensor"], non_blocking=True)
                        h2d_done[ns].record(h2d_stream)

                comp_stream.wait_event(h2d_done[slot])
                ans_fa2.scatter_to_paged_kv(raw_ring[slot][0], bt_slices[cidx], paged_k)
                ans_fa2.scatter_to_paged_kv(raw_ring[slot][1], bt_slices[cidx], paged_v)
                comp_done[slot].record(comp_stream)

        def run_comp_load(mode: str):
            comp_done[0].record(comp_stream)
            comp_done[1].record(comp_stream)

            def copy_chunk(ci: int, sl: int):
                kc, vc = k_comp[ci], v_comp[ci]
                cb = comp_ring[sl]
                with torch.cuda.stream(h2d_stream):
                    h2d_stream.wait_event(comp_done[sl])
                    cb["k_raw_lo"].copy_(kc["raw_lo"], non_blocking=True)
                    cb["k_ans_blob"][: kc["ans_blob"].numel()].copy_(kc["ans_blob"], non_blocking=True)
                    cb["k_ans_offsets"].copy_(kc["ans_offsets"], non_blocking=True)
                    cb["k_dec_lut"].copy_(kc["dec_lut"], non_blocking=True)
                    cb["v_raw_lo"].copy_(vc["raw_lo"], non_blocking=True)
                    cb["v_ans_blob"][: vc["ans_blob"].numel()].copy_(vc["ans_blob"], non_blocking=True)
                    cb["v_ans_offsets"].copy_(vc["ans_offsets"], non_blocking=True)
                    cb["v_dec_lut"].copy_(vc["dec_lut"], non_blocking=True)
                    h2d_done[sl].record(h2d_stream)

            copy_chunk(0, 0)
            for cidx in range(num_chunks):
                slot = cidx & 1
                if cidx + 1 < num_chunks:
                    copy_chunk(cidx + 1, slot ^ 1)

                comp_stream.wait_event(h2d_done[slot])
                cb = comp_ring[slot]
                ck = ans_fa2.CompressedKV(
                    cb["k_raw_lo"], cb["k_ans_blob"], cb["k_ans_offsets"], cb["k_dec_lut"],
                    B, H_kv, chunk_tokens, D, prob_bits, version=3,
                )
                cv = ans_fa2.CompressedKV(
                    cb["v_raw_lo"], cb["v_ans_blob"], cb["v_ans_offsets"], cb["v_dec_lut"],
                    B, H_kv, chunk_tokens, D, prob_bits, version=3,
                )
                if mode == "fused":
                    ans_fa2.decompress_to_paged_kv(ck, bt_slices[cidx], paged_k)
                    ans_fa2.decompress_to_paged_kv(cv, bt_slices[cidx], paged_v)
                elif mode == "twopass_pool":
                    ans_fa2.decompress_kv_v3(ck, out=decomp_tmp_k)
                    ans_fa2.decompress_kv_v3(cv, out=decomp_tmp_v)
                    ans_fa2.scatter_to_paged_kv(decomp_tmp_k, bt_slices[cidx], paged_k)
                    ans_fa2.scatter_to_paged_kv(decomp_tmp_v, bt_slices[cidx], paged_v)
                else:  # twopass_alloc (per-chunk torch.empty allocation like naive LMCache)
                    tk = ans_fa2.decompress_kv_v3(ck)
                    tv = ans_fa2.decompress_kv_v3(cv)
                    ans_fa2.scatter_to_paged_kv(tk, bt_slices[cidx], paged_k)
                    ans_fa2.scatter_to_paged_kv(tv, bt_slices[cidx], paged_v)
                comp_done[slot].record(comp_stream)

        t_u = measure_stream_ms(run_uncomp_h2d_scatter)
        t_tp_alloc = measure_stream_ms(lambda: run_comp_load("twopass_alloc"))
        t_tp_pool = measure_stream_ms(lambda: run_comp_load("twopass_pool"))
        t_fused = measure_stream_ms(lambda: run_comp_load("fused"))

        # Check temporary scratch footprint (excluding target paged_kv)
        tmp_uncomp_mb = 2 * 2 * chunk_tokens * H_kv * D * 2 / 1024**2
        tmp_fused_mb = 2 * 2 * (max_wt * 16 * 32 * 4 + max_words * 2) / 1024**2
        tmp_tp_mb = tmp_fused_mb + 2 * chunk_tokens * H_kv * D * 2 / 1024**2

        row = {
            "S_kv": S_kv,
            "raw_kv_mb": round(raw_kv_bytes / 1024**2, 2),
            "comp_kv_mb": round(comp_kv_bytes / 1024**2, 2),
            "ratio": round(raw_kv_bytes / comp_kv_bytes, 4),
            "uncomp_scatter_ms": round(t_u, 3),
            "twopass_alloc_ms": round(t_tp_alloc, 3),
            "twopass_pool_ms": round(t_tp_pool, 3),
            "fused_paged_ms": round(t_fused, 3),
            "uncomp_gbps": round((raw_kv_bytes / 1e9) / (t_u / 1e3), 1),
            "twopass_alloc_gbps": round((raw_kv_bytes / 1e9) / (t_tp_alloc / 1e3), 1),
            "twopass_pool_gbps": round((raw_kv_bytes / 1e9) / (t_tp_pool / 1e3), 1),
            "fused_paged_gbps": round((raw_kv_bytes / 1e9) / (t_fused / 1e3), 1),
            "fused_vs_uncomp": round(t_u / t_fused, 3),
            "fused_vs_twopass_alloc": round(t_tp_alloc / t_fused, 3),
            "tmp_uncomp_mb": round(tmp_uncomp_mb, 2),
            "tmp_tp_mb": round(tmp_tp_mb, 2),
            "tmp_fused_mb": round(tmp_fused_mb, 2),
        }
        rows.append(row)
        print(
            f"S_kv={S_kv:5d} (R={row['ratio']:.2f}x) | Uncomp={t_u:5.2f}ms ({row['uncomp_gbps']:5.1f}GB/s) | "
            f"2P_Alloc={t_tp_alloc:5.2f}ms ({row['twopass_alloc_gbps']:5.1f}) | "
            f"2P_Pool={t_tp_pool:5.2f}ms ({row['twopass_pool_gbps']:5.1f}) | "
            f"FusedPaged={t_fused:5.2f}ms ({row['fused_paged_gbps']:5.1f}GB/s, {row['fused_vs_uncomp']:.2f}x vs Uncomp)"
        )
    return {"pcie_raw_64m_gbps": round(pcie_ceiling_gbps, 2), "rows": rows}


def run_exp3_pcie_offload_decode() -> List[Dict]:
    print("\n" + "=" * 95)
    print("EXP 3: PCIe-Streamed Offload Decode (Where Mega-Kernel Fusion Beats Uncompressed FA2)")
    print("=" * 95)
    B, H_q, H_kv, D, prob_bits = 1, 32, 8, 128, 10
    rows = []

    configs = [
        (1, 32768, 4096),
        (16, 32768, 4096),
        (16, 65536, 4096),
        (16, 65536, 8192),
    ]
    for S_q, S_kv, chunk_tokens in configs:
        q = torch.randn((B, H_q, S_q, D), device="cuda", dtype=torch.bfloat16)
        k = make_zipcake_like_kv(B, H_kv, S_kv, D, seed=300 + S_kv)
        v = make_zipcake_like_kv(B, H_kv, S_kv, D, seed=400 + S_kv)
        k_raw, k_comp, k_cb = make_paged_chunks_kv(k, chunk_tokens, prob_bits)
        v_raw, v_comp, v_cb = make_paged_chunks_kv(v, chunk_tokens, prob_bits)
        raw_bytes = (k.numel() + v.numel()) * 2
        comp_bytes = k_cb + v_cb

        splits = max(2, ans_fa2.auto_num_splits_gqa(B, H_kv, S_q, chunk_tokens, H_q // H_kv))
        max_tiles = (chunk_tokens + 63) // 64
        max_wt = B * H_kv * max_tiles * 4
        max_words = max_wt * 2176
        prob_scale = 1 << prob_bits

        raw_ring = [
            (
                torch.empty((B, H_kv, chunk_tokens, D), device="cuda", dtype=torch.bfloat16),
                torch.empty((B, H_kv, chunk_tokens, D), device="cuda", dtype=torch.bfloat16),
            )
            for _ in range(2)
        ]
        comp_ring = [
            {
                "k_raw_lo": torch.empty((B, H_kv, max_tiles, 4, 16, 32), device="cuda", dtype=torch.int32),
                "k_ans_blob": torch.empty(max_words, device="cuda", dtype=torch.int16),
                "k_ans_offsets": torch.empty(max_wt + 1, device="cuda", dtype=torch.int64),
                "k_dec_lut": torch.empty((B, H_kv, prob_scale), device="cuda", dtype=torch.int32),
                "v_raw_lo": torch.empty((B, H_kv, max_tiles, 4, 16, 32), device="cuda", dtype=torch.int32),
                "v_ans_blob": torch.empty(max_words, device="cuda", dtype=torch.int16),
                "v_ans_offsets": torch.empty(max_wt + 1, device="cuda", dtype=torch.int64),
                "v_dec_lut": torch.empty((B, H_kv, prob_scale), device="cuda", dtype=torch.int32),
            }
            for _ in range(2)
        ]
        decomp_k = torch.empty((B, H_kv, chunk_tokens, D), device="cuda", dtype=torch.bfloat16)
        decomp_v = torch.empty((B, H_kv, chunk_tokens, D), device="cuda", dtype=torch.bfloat16)
        out_part = torch.empty((B, H_q, splits, S_q, D), device="cuda", dtype=torch.float32)
        lse_part = torch.empty((B, H_q, splits, S_q), device="cuda", dtype=torch.float32)
        out_acc = torch.empty((B, H_q, S_q, D), device="cuda", dtype=torch.float32)
        lse_acc = torch.empty((B, H_q, S_q), device="cuda", dtype=torch.float32)

        h2d_stream = torch.cuda.Stream()
        comp_stream = torch.cuda.current_stream()
        h2d_done = [torch.cuda.Event(), torch.cuda.Event()]
        comp_done = [torch.cuda.Event(), torch.cuda.Event()]
        num_chunks = len(k_raw)

        def run_uncomp_stream():
            out_acc.zero_()
            lse_acc.fill_(float("-inf"))
            comp_done[0].record(comp_stream)
            comp_done[1].record(comp_stream)

            def copy_raw(ci: int, sl: int):
                with torch.cuda.stream(h2d_stream):
                    h2d_stream.wait_event(comp_done[sl])
                    raw_ring[sl][0].copy_(k_raw[ci]["tensor"], non_blocking=True)
                    raw_ring[sl][1].copy_(v_raw[ci]["tensor"], non_blocking=True)
                    h2d_done[sl].record(h2d_stream)

            copy_raw(0, 0)
            for cidx in range(num_chunks):
                slot = cidx & 1
                if cidx + 1 < num_chunks:
                    copy_raw(cidx + 1, slot ^ 1)
                comp_stream.wait_event(h2d_done[slot])
                is_last = (cidx == num_chunks - 1)
                ans_fa2.uncompressed_fa2_gqa_v3_partial(
                    q, raw_ring[slot][0], raw_ring[slot][1], out_part, lse_part, causal=is_last, num_splits=splits
                )
                ans_fa2.online_softmax_merge(out_part, lse_part, out_acc, lse_acc)
                comp_done[slot].record(comp_stream)
            return out_acc.to(torch.bfloat16)

        def run_comp_stream(fused: bool):
            out_acc.zero_()
            lse_acc.fill_(float("-inf"))
            comp_done[0].record(comp_stream)
            comp_done[1].record(comp_stream)

            def copy_comp(ci: int, sl: int):
                kc, vc = k_comp[ci], v_comp[ci]
                cb = comp_ring[sl]
                with torch.cuda.stream(h2d_stream):
                    h2d_stream.wait_event(comp_done[sl])
                    cb["k_raw_lo"].copy_(kc["raw_lo"], non_blocking=True)
                    cb["k_ans_blob"][: kc["ans_blob"].numel()].copy_(kc["ans_blob"], non_blocking=True)
                    cb["k_ans_offsets"].copy_(kc["ans_offsets"], non_blocking=True)
                    cb["k_dec_lut"].copy_(kc["dec_lut"], non_blocking=True)
                    cb["v_raw_lo"].copy_(vc["raw_lo"], non_blocking=True)
                    cb["v_ans_blob"][: vc["ans_blob"].numel()].copy_(vc["ans_blob"], non_blocking=True)
                    cb["v_ans_offsets"].copy_(vc["ans_offsets"], non_blocking=True)
                    cb["v_dec_lut"].copy_(vc["dec_lut"], non_blocking=True)
                    h2d_done[sl].record(h2d_stream)

            copy_comp(0, 0)
            for cidx in range(num_chunks):
                slot = cidx & 1
                if cidx + 1 < num_chunks:
                    copy_comp(cidx + 1, slot ^ 1)
                comp_stream.wait_event(h2d_done[slot])
                cb = comp_ring[slot]
                ck = ans_fa2.CompressedKV(
                    cb["k_raw_lo"], cb["k_ans_blob"], cb["k_ans_offsets"], cb["k_dec_lut"],
                    B, H_kv, chunk_tokens, D, prob_bits, version=3,
                )
                cv = ans_fa2.CompressedKV(
                    cb["v_raw_lo"], cb["v_ans_blob"], cb["v_ans_offsets"], cb["v_dec_lut"],
                    B, H_kv, chunk_tokens, D, prob_bits, version=3,
                )
                is_last = (cidx == num_chunks - 1)
                if fused:
                    ans_fa2.fused_ans_fa2_v3_ws_partial(
                        q, ck, cv, out_part, lse_part, causal=is_last, num_splits=splits
                    )
                else:
                    ans_fa2.decompress_kv_v3(ck, out=decomp_k)
                    ans_fa2.decompress_kv_v3(cv, out=decomp_v)
                    ans_fa2.uncompressed_fa2_gqa_v3_partial(
                        q, decomp_k, decomp_v, out_part, lse_part, causal=is_last, num_splits=splits
                    )
                ans_fa2.online_softmax_merge(out_part, lse_part, out_acc, lse_acc)
                comp_done[slot].record(comp_stream)
            return out_acc.to(torch.bfloat16)

        t_u = measure_stream_ms(run_uncomp_stream)
        t_tp = measure_stream_ms(lambda: run_comp_stream(False))
        t_f = measure_stream_ms(lambda: run_comp_stream(True))

        # Exact ring buffer + scratch GPU working set (excluding Q/static model)
        hbm_ring_uncomp_mb = 2 * 2 * chunk_tokens * H_kv * D * 2 / 1024**2
        hbm_ring_fused_mb = 2 * 2 * (max_wt * 16 * 32 * 4 + max_words * 2) / 1024**2
        hbm_ring_tp_mb = hbm_ring_fused_mb + 2 * chunk_tokens * H_kv * D * 2 / 1024**2

        row = {
            "S_q": S_q,
            "S_kv": S_kv,
            "chunk_tokens": chunk_tokens,
            "splits": splits,
            "raw_kv_mb": round(raw_bytes / 1024**2, 2),
            "comp_kv_mb": round(comp_bytes / 1024**2, 2),
            "ratio": round(raw_bytes / comp_bytes, 4),
            "pcie_uncomp_ms": round(t_u, 3),
            "pcie_twopass_ms": round(t_tp, 3),
            "pcie_fused_ms": round(t_f, 3),
            "fused_vs_uncomp": round(t_u / t_f, 3),
            "fused_vs_twopass": round(t_tp / t_f, 3),
            "eff_bw_uncomp_gbps": round((raw_bytes / 1e9) / (t_u / 1e3), 1),
            "eff_bw_fused_gbps": round((raw_bytes / 1e9) / (t_f / 1e3), 1),
            "hbm_uncomp_ring_mb": round(hbm_ring_uncomp_mb, 2),
            "hbm_tp_ring_mb": round(hbm_ring_tp_mb, 2),
            "hbm_fused_ring_mb": round(hbm_ring_fused_mb, 2),
        }
        rows.append(row)
        print(
            f"S_q={S_q:2d}, S_kv={S_kv:5d}, chunk={chunk_tokens:4d} | "
            f"Uncomp={t_u:6.3f}ms ({row['eff_bw_uncomp_gbps']:5.1f}GB/s) | "
            f"2Pass={t_tp:6.3f}ms | "
            f"FusedV3={t_f:6.3f}ms ({row['eff_bw_fused_gbps']:5.1f}GB/s, "
            f"{row['fused_vs_uncomp']:.2f}x vs Uncomp, HBM={row['hbm_fused_ring_mb']:.1f}MiB)"
        )
    return rows


def byte_entropy(t_u8: torch.Tensor) -> float:
    counts = torch.bincount(t_u8.contiguous().view(-1).to(torch.int64), minlength=256).float()
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(-(probs * torch.log2(probs)).sum().item())


def run_exp4a_fp8_codec(flusher: L2Flusher) -> List[Dict]:
    print("\n" + "=" * 95)
    print("EXP 4a: Lossless rANS on FP8 (E4M3 & E5M2) vs BF16 (ZipCake Standard & Heavy Outlier)")
    print("=" * 95)
    rows = []
    B, H_kv, S_kv, D, prob_bits = 1, 8, 32768, 128, 10
    pool = ans_fa2.CompressScratchPool(B, H_kv, S_kv, prob_bits=prob_bits)

    for dist_name, make_fn in [
        ("zipcake_4x", lambda: make_zipcake_like_kv(B, H_kv, S_kv, D, seed=111)),
        ("llama_8x_outlier", lambda: make_heavy_outlier_kv(B, H_kv, S_kv, D, seed=222)),
    ]:
        kv_bf16 = make_fn()
        bf_ent = bf16_exponent_entropy(kv_bf16)
        ckv_bf16 = ans_fa2.compress_kv_v3_fast(kv_bf16, prob_bits=prob_bits)
        t_c = measure_ms(lambda: ans_fa2.compress_kv_v3_fast_pool(kv_bf16, pool, prob_bits=prob_bits), flusher, 4, 15)
        tmp_bf = torch.empty_like(kv_bf16)
        t_d = measure_ms(lambda: ans_fa2.decompress_kv_v3(ckv_bf16, out=tmp_bf), flusher, 5, 20)
        raw_bf_bytes = kv_bf16.numel() * 2
        rows.append(
            {
                "dist": dist_name,
                "format": "bf16_exp_rans",
                "symbol_entropy_bits": round(bf_ent, 3),
                "ratio_vs_self": round(ckv_bf16.compression_ratio, 4),
                "ratio_vs_bf16": round(ckv_bf16.compression_ratio, 4),
                "comp_gbps": round((raw_bf_bytes / 1e9) / (t_c / 1e3), 1),
                "decomp_gbps": round((raw_bf_bytes / 1e9) / (t_d / 1e3), 1),
            }
        )
        print(
            f"{dist_name:16s} | BF16     | H={bf_ent:.2f}b | vsSelf={rows[-1]['ratio_vs_self']:.3f}x | "
            f"vsBF16={rows[-1]['ratio_vs_bf16']:.3f}x | Comp={rows[-1]['comp_gbps']:5.1f}GB/s | Dec={rows[-1]['decomp_gbps']:6.1f}GB/s"
        )

        for fname, dt in [("fp8_e4m3fn", torch.float8_e4m3fn), ("fp8_e5m2", torch.float8_e5m2)]:
            kv_fp8 = kv_bf16.float().clamp(-240.0, 240.0).to(dt)
            ent8 = byte_entropy(kv_fp8.view(torch.uint8))
            cu8 = ans_fa2.compress_u8_fast(kv_fp8, prob_bits=prob_bits)
            t_c8 = measure_ms(lambda: ans_fa2.compress_u8_fast_pool(kv_fp8, pool, prob_bits=prob_bits), flusher, 4, 15)
            tmp8 = torch.empty_like(kv_fp8)
            t_d8 = measure_ms(lambda: ans_fa2.decompress_u8_ilp2(cu8, out=tmp8), flusher, 5, 20)
            raw_u8_bytes = kv_fp8.numel()
            ratio_self = cu8.compression_ratio
            ratio_vs_bf16 = raw_bf_bytes / cu8.compressed_bytes
            rows.append(
                {
                    "dist": dist_name,
                    "format": fname,
                    "symbol_entropy_bits": round(ent8, 3),
                    "ratio_vs_self": round(ratio_self, 4),
                    "ratio_vs_bf16": round(ratio_vs_bf16, 4),
                    "comp_gbps": round((raw_u8_bytes / 1e9) / (t_c8 / 1e3), 1),
                    "decomp_gbps": round((raw_u8_bytes / 1e9) / (t_d8 / 1e3), 1),
                }
            )
            print(
                f"{dist_name:16s} | {fname:8s} | H={ent8:.2f}b | vsSelf={ratio_self:.3f}x | "
                f"vsBF16={ratio_vs_bf16:.3f}x | Comp={rows[-1]['comp_gbps']:5.1f}GB/s | Dec={rows[-1]['decomp_gbps']:6.1f}GB/s"
            )
    return rows


def run_exp4b_fixed_capacity_decode(flusher: L2Flusher) -> List[Dict]:
    print("\n" + "=" * 95)
    print("EXP 4b: Fixed-Capacity End-to-End Decode Model (Real L20X GEMMs + Real L20X Attention)")
    print("=" * 95)
    rows = []

    models = [
        # (name, layers, H_q, H_kv, hidden, inter, S_kv, kv_budget_gb)
        ("Llama3-8B", 32, 32, 8, 4096, 14336, 8192, 16.0),
        ("Llama3-8B", 32, 32, 8, 4096, 14336, 32768, 32.0),
        ("Llama3-70B", 80, 64, 8, 8192, 28672, 8192, 30.0),
    ]

    for mname, n_layers, H_q, H_kv, hidden, inter, S_kv, kv_budget_gb in models:
        # 1 layer weight projections
        qkv_dim = (H_q + 2 * H_kv) * 128
        w_qkv = torch.randn((hidden, qkv_dim), device="cuda", dtype=torch.bfloat16)
        w_o = torch.randn((H_q * 128, hidden), device="cuda", dtype=torch.bfloat16)
        w_gate_up = torch.randn((hidden, 2 * inter), device="cuda", dtype=torch.bfloat16)
        w_down = torch.randn((inter, hidden), device="cuda", dtype=torch.bfloat16)

        # Bytes per sequence for 1 layer (K+V BF16) and all layers
        kv_seq_bytes_all_layers = n_layers * 2 * H_kv * S_kv * 128 * 2
        b_uncomp_max = max(1, int((kv_budget_gb * (1024**3)) // kv_seq_bytes_all_layers))

        # Measure real compression ratio on sample KV
        k_sample = make_zipcake_like_kv(1, H_kv, S_kv, 128, seed=500 + S_kv)
        v_sample = make_zipcake_like_kv(1, H_kv, S_kv, 128, seed=600 + S_kv)
        ck_s = ans_fa2.compress_kv_v3_fast(k_sample, prob_bits=10)
        cv_s = ans_fa2.compress_kv_v3_fast(v_sample, prob_bits=10)
        ratio = (ck_s.raw_bytes + cv_s.raw_bytes) / (ck_s.compressed_bytes + cv_s.compressed_bytes)

        b_comp_max = max(b_uncomp_max, int((kv_budget_gb * (1024**3)) // (kv_seq_bytes_all_layers / ratio)))

        def measure_gemm_1layer(B: int) -> float:
            x = torch.randn((B, hidden), device="cuda", dtype=torch.bfloat16)
            o_in = torch.randn((B, H_q * 128), device="cuda", dtype=torch.bfloat16)
            m_in = torch.randn((B, inter), device="cuda", dtype=torch.bfloat16)

            def gemms():
                _ = torch.matmul(x, w_qkv)
                _ = torch.matmul(o_in, w_o)
                _ = torch.matmul(x, w_gate_up)
                _ = torch.matmul(m_in, w_down)

            return measure_ms(gemms, flusher, warmup=4, iters=12)

        def measure_attn_modes(B: int) -> Dict[str, float]:
            q = torch.randn((B, H_q, 1, 128), device="cuda", dtype=torch.bfloat16)
            k = k_sample.expand(B, -1, -1, -1).contiguous()
            v = v_sample.expand(B, -1, -1, -1).contiguous()
            ck = ans_fa2.compress_kv_v3_fast(k, prob_bits=10)
            cv = ans_fa2.compress_kv_v3_fast(v, prob_bits=10)
            k_tmp = torch.empty_like(k)
            v_tmp = torch.empty_like(v)
            splits = ans_fa2.auto_num_splits_gqa(B, H_kv, 1, S_kv, H_q // H_kv)

            t_u = measure_ms(lambda: ans_fa2.uncompressed_fa2_gqa_v3(q, k, v, True, splits), flusher, 4, 12)
            def tp_fn():
                ans_fa2.decompress_kv_v3(ck, out=k_tmp)
                ans_fa2.decompress_kv_v3(cv, out=v_tmp)
                return ans_fa2.uncompressed_fa2_gqa_v3(q, k_tmp, v_tmp, True, splits)
            t_tp = measure_ms(tp_fn, flusher, 4, 12)
            t_f = measure_ms(lambda: ans_fa2.fused_ans_fa2_v3_ws(q, ck, cv, True, splits), flusher, 4, 12)
            return {"uncomp": t_u, "twopass": t_tp, "fused_ws": t_f}

        g_u = measure_gemm_1layer(b_uncomp_max)
        a_u = measure_attn_modes(b_uncomp_max)
        g_c = measure_gemm_1layer(b_comp_max)
        a_c = measure_attn_modes(b_comp_max)

        # Whole-model step latency (ms) & tok/s
        t_step_uncomp = n_layers * (g_u + a_u["uncomp"])
        t_step_comp_tp = n_layers * (g_c + a_c["twopass"])
        t_step_comp_fused = n_layers * (g_c + a_c["fused_ws"])

        toks_uncomp = b_uncomp_max / (t_step_uncomp / 1e3)
        toks_comp_tp = b_comp_max / (t_step_comp_tp / 1e3)
        toks_comp_fused = b_comp_max / (t_step_comp_fused / 1e3)

        # Also measure PCIe overflow scenario at B = b_comp_max (when uncomp overflows b_spill = b_comp_max - b_uncomp_max over PCIe @ 16 GB/s..measured PCIe)
        # Measure actual 1-layer PCIe chunked spill for b_spill sequences:
        b_spill = max(1, b_comp_max - b_uncomp_max)
        q_sp = torch.randn((b_spill, H_q, 1, 128), device="cuda", dtype=torch.bfloat16)
        k_sp_host = k_sample.expand(b_spill, -1, -1, -1).contiguous().cpu().pin_memory()
        v_sp_host = v_sample.expand(b_spill, -1, -1, -1).contiguous().cpu().pin_memory()
        ck_sp = ans_fa2.compress_kv_v3_fast(k_sample.expand(b_spill, -1, -1, -1).contiguous(), prob_bits=10)
        cv_sp = ans_fa2.compress_kv_v3_fast(v_sample.expand(b_spill, -1, -1, -1).contiguous(), prob_bits=10)
        ck_host_rawlo = ck_sp.raw_lo.cpu().pin_memory()
        ck_host_blob = ck_sp.ans_blob.cpu().pin_memory()
        ck_host_off = ck_sp.ans_offsets.cpu().pin_memory()
        ck_host_lut = ck_sp.dec_lut.cpu().pin_memory()
        cv_host_rawlo = cv_sp.raw_lo.cpu().pin_memory()
        cv_host_blob = cv_sp.ans_blob.cpu().pin_memory()
        cv_host_off = cv_sp.ans_offsets.cpu().pin_memory()
        cv_host_lut = cv_sp.dec_lut.cpu().pin_memory()

        k_sp_gpu = torch.empty_like(k_sp_host, device="cuda")
        v_sp_gpu = torch.empty_like(v_sp_host, device="cuda")
        ck_sp_gpu = ans_fa2.CompressedKV(
            torch.empty_like(ck_sp.raw_lo), torch.empty_like(ck_sp.ans_blob),
            torch.empty_like(ck_sp.ans_offsets), torch.empty_like(ck_sp.dec_lut),
            b_spill, H_kv, S_kv, 128, 10, version=3,
        )
        cv_sp_gpu = ans_fa2.CompressedKV(
            torch.empty_like(cv_sp.raw_lo), torch.empty_like(cv_sp.ans_blob),
            torch.empty_like(cv_sp.ans_offsets), torch.empty_like(cv_sp.dec_lut),
            b_spill, H_kv, S_kv, 128, 10, version=3,
        )
        sp_splits = ans_fa2.auto_num_splits_gqa(b_spill, H_kv, 1, S_kv, H_q // H_kv)

        def uncomp_spill_step():
            k_sp_gpu.copy_(k_sp_host, non_blocking=True)
            v_sp_gpu.copy_(v_sp_host, non_blocking=True)
            return ans_fa2.uncompressed_fa2_gqa_v3(q_sp, k_sp_gpu, v_sp_gpu, True, sp_splits)

        def fused_spill_step():
            ck_sp_gpu.raw_lo.copy_(ck_host_rawlo, non_blocking=True)
            ck_sp_gpu.ans_blob.copy_(ck_host_blob, non_blocking=True)
            ck_sp_gpu.ans_offsets.copy_(ck_host_off, non_blocking=True)
            ck_sp_gpu.dec_lut.copy_(ck_host_lut, non_blocking=True)
            cv_sp_gpu.raw_lo.copy_(cv_host_rawlo, non_blocking=True)
            cv_sp_gpu.ans_blob.copy_(cv_host_blob, non_blocking=True)
            cv_sp_gpu.ans_offsets.copy_(cv_host_off, non_blocking=True)
            cv_sp_gpu.dec_lut.copy_(cv_host_lut, non_blocking=True)
            return ans_fa2.fused_ans_fa2_v3_ws(q_sp, ck_sp_gpu, cv_sp_gpu, True, sp_splits)

        t_sp_uncomp_1l = measure_stream_ms(uncomp_spill_step, warmup=3, iters=8)
        t_sp_fused_1l = measure_stream_ms(fused_spill_step, warmup=3, iters=8)
        t_step_uncomp_overflow = n_layers * (g_c + a_u["uncomp"] + t_sp_uncomp_1l)
        t_step_fused_overflow = n_layers * (g_c + a_u["uncomp"] + t_sp_fused_1l)
        toks_uncomp_overflow = b_comp_max / (t_step_uncomp_overflow / 1e3)
        toks_fused_overflow = b_comp_max / (t_step_fused_overflow / 1e3)

        row = {
            "model": mname,
            "S_kv": S_kv,
            "kv_budget_gb": kv_budget_gb,
            "ratio": round(ratio, 4),
            "b_uncomp_max": b_uncomp_max,
            "b_comp_max": b_comp_max,
            "gemm_uncomp_1l_ms": round(g_u, 3),
            "attn_uncomp_1l_ms": round(a_u["uncomp"], 3),
            "gemm_comp_1l_ms": round(g_c, 3),
            "attn_comp_tp_1l_ms": round(a_c["twopass"], 3),
            "attn_comp_fused_1l_ms": round(a_c["fused_ws"], 3),
            "toks_uncomp_hbm": round(toks_uncomp, 1),
            "toks_comp_twopass_hbm": round(toks_comp_tp, 1),
            "toks_comp_fused_hbm": round(toks_comp_fused, 1),
            "toks_uncomp_pcie_overflow": round(toks_uncomp_overflow, 1),
            "toks_fused_pcie_overflow": round(toks_fused_overflow, 1),
            "gain_tp_vs_uncomp_hbm": round(toks_comp_tp / toks_uncomp, 3),
            "gain_fused_vs_uncomp_hbm": round(toks_comp_fused / toks_uncomp, 3),
            "gain_fused_overflow_vs_uncomp_overflow": round(toks_fused_overflow / toks_uncomp_overflow, 3),
        }
        rows.append(row)
        print(
            f"{mname:10s} S={S_kv:5d} Bud={kv_budget_gb:4.0f}G (B: {b_uncomp_max}->{b_comp_max}) | "
            f"1L(G={g_u:.2f},A_u={a_u['uncomp']:.2f},A_tp={a_c['twopass']:.2f},A_f={a_c['fused_ws']:.2f}) | "
            f"tok/s Uncomp={toks_uncomp:6.1f} | Comp2P={toks_comp_tp:6.1f} ({row['gain_tp_vs_uncomp_hbm']:.2f}x) | "
            f"CompFused={toks_comp_fused:6.1f} ({row['gain_fused_vs_uncomp_hbm']:.2f}x) | "
            f"Spill Uncomp={toks_uncomp_overflow:5.1f} vs Fused={toks_fused_overflow:5.1f} ({row['gain_fused_overflow_vs_uncomp_overflow']:.2f}x)"
        )
        del w_qkv, w_o, w_gate_up, w_down
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=str, default="/tmp/zipcake_fast27_m1_results.json")
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    print(
        f"Device: {props.name} (CC {props.major}.{props.minor}, SMs={props.multi_processor_count}, "
        f"VRAM={props.total_memory / (1024**3):.2f} GiB), torch={torch.__version__}, cuda={torch.version.cuda}"
    )
    flusher = L2Flusher(128)

    results = {
        "device_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "exp1_fast_encoder": run_exp1_fast_encoder(flusher),
        "exp2_pcie_to_paged_kv": run_exp2_pcie_to_paged_kv(),
        "exp3_pcie_offload_decode": run_exp3_pcie_offload_decode(),
        "exp4a_fp8_lossless": run_exp4a_fp8_codec(flusher),
        "exp4b_fixed_capacity_decode": run_exp4b_fixed_capacity_decode(flusher),
    }

    with open(args.json_out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved FAST27 M1 benchmark JSON to {args.json_out}")
    print("=== FAST27_JSON_START ===")
    print(json.dumps(results, indent=2))
    print("=== FAST27_JSON_END ===")


if __name__ == "__main__":
    main()

import argparse
import gc
import json
import math
from typing import Callable, Dict, List

import torch
import torch.nn.functional as F

import ans_fa2
from bench_mega_kernel import (
    L2Flusher,
    bf16_exponent_entropy,
    make_zipcake_like_kv,
    measure_ms,
    sdpa_fn_builder,
)


def make_heavy_outlier_kv(B: int, H_kv: int, S_kv: int, D: int = 128, seed: int = 77) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((B, H_kv, S_kv, D), device="cuda", dtype=torch.float32, generator=gen) * 0.25
    scale = torch.ones((1, H_kv, 1, D), device="cuda", dtype=torch.float32)
    scale[..., ::8] = 8.0
    return (x * scale).to(torch.bfloat16)


def make_real_layer_1p44x_kv(B: int, H_kv: int, S_kv: int, D: int = 128, seed: int = 314) -> torch.Tensor:
    """Synthetic LLM layer KV calibrated to ~2.42-bit exponent entropy (~1.47x per-layer rANS v4)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((B, H_kv, S_kv, D), device="cuda", dtype=torch.float32, generator=gen) * 0.18
    bias = torch.where(
        (torch.arange(D, device="cuda") % 2) == 0,
        torch.tensor(0.25, device="cuda", dtype=torch.float32),
        torch.tensor(-0.25, device="cuda", dtype=torch.float32),
    ).view(1, 1, 1, D)
    scale = torch.ones((1, H_kv, 1, D), device="cuda", dtype=torch.float32)
    scale[..., ::16] = 4.0
    return ((x + bias) * scale).to(torch.bfloat16)


def measure_raw_hbm_bw(flusher: L2Flusher) -> float:
    """Empirically measure raw device-to-device HBM copy bandwidth (GB/s) with 2x bytes (R+W)."""
    buf_src = torch.empty((256 * 1024 * 1024 // 2,), device="cuda", dtype=torch.bfloat16)
    buf_src.fill_(1.0)
    buf_dst = torch.empty_like(buf_src)
    ms = measure_ms(lambda: buf_dst.copy_(buf_src), flusher, warmup=5, iters=20)
    gbps = ((buf_src.numel() * 2 * 2) / 1e9) / (ms / 1e3)
    del buf_src, buf_dst
    torch.cuda.empty_cache()
    return round(gbps, 1)


def run_bench1_codecs(flusher: L2Flusher) -> List[Dict]:
    print("\n" + "=" * 100)
    print("BENCH 1: Standalone Codec Speed & Ratio (S_kv=32768, B=1, H_kv=8, D=128, 64 MiB)")
    print("=" * 100)
    rows = []
    B, H_kv, S_kv, D = 1, 8, 32768, 128
    pool_v3 = ans_fa2.CompressScratchPool(B, H_kv, S_kv, prob_bits=10)
    pool_v4 = ans_fa2.ANSV4ScratchPool(B, H_kv, S_kv, prob_bits=10)
    pool_bp4 = ans_fa2.BPScratchPool(B, H_kv, S_kv, mode="bp4")
    pool_bp3 = ans_fa2.BPScratchPool(B, H_kv, S_kv, mode="bp3")
    pool_hb = ans_fa2.Asym3bScratchPool(B, H_kv, S_kv, is_dict=False)
    pool_dc = ans_fa2.Asym3bScratchPool(B, H_kv, S_kv, is_dict=True)

    for dist_name, make_fn in [
        ("zipcake_4x", lambda: make_zipcake_like_kv(B, H_kv, S_kv, D, seed=100 + S_kv)),
        ("llama_8x_outlier", lambda: make_heavy_outlier_kv(B, H_kv, S_kv, D, seed=200 + S_kv)),
        ("real_layer_sim_2p4b", lambda: make_real_layer_1p44x_kv(B, H_kv, S_kv, D, seed=300 + S_kv)),
    ]:
        kv = make_fn()
        ent = bf16_exponent_entropy(kv)
        raw_bytes = kv.numel() * 2
        out_tmp = torch.empty_like(kv)

        # 1. rANS v3 (16r ILP=2 per-head)
        t_c_v3 = measure_ms(lambda: ans_fa2.compress_kv_v3_fast_pool(kv, pool_v3, prob_bits=10), flusher, 5, 15)
        ck_v3 = ans_fa2.compress_kv_v3_fast_pool(kv, pool_v3, prob_bits=10)
        r_v3 = ck_v3.compression_ratio
        b_v3 = ck_v3.compressed_bytes
        t_d_v3 = measure_ms(lambda: ans_fa2.decompress_kv_v3(ck_v3, out=out_tmp), flusher, 5, 20)

        # 2. rANS v4 Dynamic (64r ILP=4 per-layer + atomic)
        t_c_v4d = measure_ms(lambda: ans_fa2.compress_kv_v4_layer_pool(kv, pool_v4, prob_bits=10), flusher, 5, 15)
        ck_v4d = ans_fa2.compress_kv_v4_layer_pool(kv, pool_v4, prob_bits=10)
        r_v4d = ck_v4d.compression_ratio
        b_v4d = ck_v4d.compressed_bytes
        t_d_v4d = measure_ms(lambda: ans_fa2.decompress_kv_v4_layer(ck_v4d, out=out_tmp), flusher, 5, 20)

        # 3. rANS v4 Static pre-calibrated (64r ILP=4 per-layer, zero hist pass)
        tables = ans_fa2.calibrate_ans_v4_layer(kv, prob_bits=10)
        t_c_v4s = measure_ms(
            lambda: ans_fa2.compress_kv_v4_layer_pool(kv, pool_v4, prob_bits=10, tables=tables), flusher, 5, 15
        )

        # 4. BP4 Old vs BP4 FastAtomic
        t_c_bp4_old = measure_ms(lambda: ans_fa2.compress_bp4(kv), flusher, 5, 15)
        t_c_bp4_fst = measure_ms(lambda: ans_fa2.compress_bp4_fast_pool(kv, pool_bp4), flusher, 5, 15)
        ck_bp4 = ans_fa2.compress_bp4_fast_pool(kv, pool_bp4)
        r_bp4 = ck_bp4.compression_ratio
        b_bp4 = ck_bp4.compressed_bytes
        o_bp4 = ck_bp4.outlier_rate
        t_d_bp4_fst = measure_ms(lambda: ans_fa2.decompress_bp4_fast(ck_bp4, out=out_tmp), flusher, 5, 20)

        # 5. BP3 Old vs BP3 FastAtomic
        t_c_bp3_old = measure_ms(lambda: ans_fa2.compress_bp3(kv), flusher, 5, 15)
        t_c_bp3_fst = measure_ms(lambda: ans_fa2.compress_bp3_fast_pool(kv, pool_bp3), flusher, 5, 15)
        ck_bp3 = ans_fa2.compress_bp3_fast_pool(kv, pool_bp3)
        r_bp3 = ck_bp3.compression_ratio
        b_bp3 = ck_bp3.compressed_bytes
        o_bp3 = ck_bp3.outlier_rate
        t_d_bp3_fst = measure_ms(lambda: ans_fa2.decompress_bp3_fast(ck_bp3, out=out_tmp), flusher, 5, 20)

        # 6. V5 BP3_HeadBase_SWAR (Dyn + Static)
        t_c_hb_dyn = measure_ms(lambda: ans_fa2.compress_bp3_headbase_pool(kv, pool_hb), flusher, 5, 15)
        ck_hb = ans_fa2.compress_bp3_headbase_pool(kv, pool_hb)
        hb_meta = ans_fa2.calibrate_bp3_headbase(kv)
        t_c_hb_stat = measure_ms(
            lambda: ans_fa2.compress_bp3_headbase_pool(kv, pool_hb, head_meta=hb_meta), flusher, 5, 15
        )
        r_hb = ck_hb.compression_ratio
        b_hb = ck_hb.compressed_bytes
        o_hb = ck_hb.outlier_rate
        t_d_hb = measure_ms(lambda: ans_fa2.decompress_asym3b(ck_hb, out=out_tmp), flusher, 5, 20)

        # 7. V5 PRMT_Dict3b_Head (Dyn + Static)
        t_c_dc_dyn = measure_ms(lambda: ans_fa2.compress_prmt_dict3b_pool(kv, pool_dc), flusher, 5, 15)
        ck_dc = ans_fa2.compress_prmt_dict3b_pool(kv, pool_dc)
        dc_meta, dc_lut = ans_fa2.calibrate_prmt_dict3b(kv)
        t_c_dc_stat = measure_ms(
            lambda: ans_fa2.compress_prmt_dict3b_pool(kv, pool_dc, head_meta=dc_meta, enc_lut=dc_lut), flusher, 5, 15
        )
        r_dc = ck_dc.compression_ratio
        b_dc = ck_dc.compressed_bytes
        o_dc = ck_dc.outlier_rate
        t_d_dc = measure_ms(lambda: ans_fa2.decompress_asym3b(ck_dc, out=out_tmp), flusher, 5, 20)

        entries = [
            ("rANS_v3_FastPool", b_v3, r_v3, None, t_c_v3, t_d_v3),
            ("rANS_v4_64r_Dyn", b_v4d, r_v4d, None, t_c_v4d, t_d_v4d),
            ("rANS_v4_64r_Static", b_v4d, r_v4d, None, t_c_v4s, t_d_v4d),
            ("BitPack_4b_Old", b_bp4, r_bp4, o_bp4, t_c_bp4_old, t_d_bp4_fst),
            ("BitPack_4b_FastAtomic", b_bp4, r_bp4, o_bp4, t_c_bp4_fst, t_d_bp4_fst),
            ("BitPack_3b_Old", b_bp3, r_bp3, o_bp3, t_c_bp3_old, t_d_bp3_fst),
            ("BitPack_3b_FastAtomic", b_bp3, r_bp3, o_bp3, t_c_bp3_fst, t_d_bp3_fst),
            ("BP3_HeadBase_Dyn", b_hb, r_hb, o_hb, t_c_hb_dyn, t_d_hb),
            ("BP3_HeadBase_Static", b_hb, r_hb, o_hb, t_c_hb_stat, t_d_hb),
            ("PRMT_Dict3b_Dyn", b_dc, r_dc, o_dc, t_c_dc_dyn, t_d_dc),
            ("PRMT_Dict3b_Static", b_dc, r_dc, o_dc, t_c_dc_stat, t_d_dc),
        ]
        for cname, cbytes, ratio, orate, tc, td in entries:
            row = {
                "dist": dist_name,
                "codec": cname,
                "exp_entropy": round(ent, 3),
                "raw_mb": round(raw_bytes / 1024**2, 2),
                "comp_mb": round(cbytes / 1024**2, 2),
                "ratio": round(ratio, 4),
                "outlier_pct": None if orate is None else round(orate * 100.0, 4),
                "comp_ms": round(tc, 3),
                "decomp_ms": round(td, 3),
                "comp_gbps": round((raw_bytes / 1e9) / (tc / 1e3), 1),
                "decomp_gbps": round((raw_bytes / 1e9) / (td / 1e3), 1),
            }
            rows.append(row)
            o_str = "   n/a" if orate is None else f"{orate*100:5.2f}%"
            print(
                f"{dist_name:20s} | {cname:21s} | R={ratio:.3f}x ({row['comp_mb']:5.2f}M) | "
                f"Out={o_str} | Comp={tc:5.3f}ms ({row['comp_gbps']:6.1f}GB/s) | "
                f"Decomp={td:5.3f}ms ({row['decomp_gbps']:6.1f}GB/s)"
            )
    del pool_v3, pool_v4, pool_bp4, pool_bp3, pool_hb, pool_dc, out_tmp, kv
    torch.cuda.empty_cache()
    return rows


def run_bench2_hbm_decode(flusher: L2Flusher) -> List[Dict]:
    print("\n" + "=" * 100)
    print("BENCH 2: HBM In-Memory Decode Attention (S_q=1, D=128) — Tensor Core MMA Fused vs Scalar vs SDPA")
    print("=" * 100)
    rows = []
    configs = [
        (1, 32, 8, 32768),
        (1, 32, 8, 65536),
        (16, 32, 8, 8192),
        (32, 32, 8, 16384),
        (1, 32, 4, 65536),
    ]

    for B, H_q, H_kv, S_kv in configs:
        G = H_q // H_kv
        gen = torch.Generator(device="cuda").manual_seed(500 + B + S_kv + H_kv)
        q = (torch.randn((B, H_q, 1, 128), device="cuda", dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
        k = make_real_layer_1p44x_kv(B, H_kv, S_kv, 128, seed=600 + B + S_kv)
        v = make_real_layer_1p44x_kv(B, H_kv, S_kv, 128, seed=700 + B + S_kv)
        raw_bytes = (k.numel() + v.numel()) * 2

        splits_v3 = ans_fa2.auto_num_splits_gqa(B, H_kv, 1, S_kv, G)
        splits_reg_bp4 = ans_fa2.auto_num_splits_decode_reg(B, H_kv, S_kv, G=G, is_bp3=False)
        splits_reg_bp3 = ans_fa2.auto_num_splits_decode_reg(B, H_kv, S_kv, G=G, is_bp3=True)
        splits_reg_rans = ans_fa2.auto_num_splits_decode_reg(B, H_kv, S_kv, G=G, is_bp3=True)
        splits_reg = splits_reg_bp4

        sdpa_call = sdpa_fn_builder(q, k, v, causal=True, prefix_cache=True)
        t_sdpa = measure_ms(sdpa_call, flusher, 8, 25)
        t_fa2_v3 = measure_ms(lambda: ans_fa2.uncompressed_fa2_gqa_v3(q, k, v, True, splits_v3), flusher, 8, 25)

        # Compress K/V one codec family at a time after baseline to minimize peak VRAM
        # 1. Legacy v3 rANS
        pool_v3k = ans_fa2.CompressScratchPool(B, H_kv, S_kv, 10)
        pool_v3v = ans_fa2.CompressScratchPool(B, H_kv, S_kv, 10)
        ck_v3 = ans_fa2.compress_kv_v3_fast_pool(k, pool_v3k, 10)
        cv_v3 = ans_fa2.compress_kv_v3_fast_pool(v, pool_v3v, 10)
        t_old_ws = measure_ms(lambda: ans_fa2.fused_ans_fa2_v3_ws(q, ck_v3, cv_v3, True, splits_v3), flusher, 6, 15)
        t_mod1 = measure_ms(lambda: ans_fa2.fused_rans_decode_reg(q, ck_v3, cv_v3, splits_reg_rans), flusher, 6, 15)
        del ck_v3, cv_v3, pool_v3k, pool_v3v
        torch.cuda.empty_cache()

        # 2. BP4 FastAtomic -> Mod2A Reg v2, Tensor Core Seq MMA, Tensor Core WS MMA, TwoPass SDPA
        pool4k = ans_fa2.BPScratchPool(B, H_kv, S_kv, mode="bp4")
        ck4 = ans_fa2.compress_bp4_fast_pool(k, pool4k).trimmed_clone()
        del pool4k
        pool4v = ans_fa2.BPScratchPool(B, H_kv, S_kv, mode="bp4")
        cv4 = ans_fa2.compress_bp4_fast_pool(v, pool4v).trimmed_clone()
        del pool4v
        torch.cuda.empty_cache()

        r_bp4 = (ck4.raw_bytes + cv4.raw_bytes) / (ck4.compressed_bytes + cv4.compressed_bytes)
        t_mod2a_reg = measure_ms(lambda: ans_fa2.fused_bp4_decode_reg(q, ck4, cv4, splits_reg_bp4), flusher, 8, 25)
        t_bp4_mma_seq = measure_ms(lambda: ans_fa2.fused_bp4_fa2_v3_seq(q, ck4, cv4, True, splits_v3), flusher, 8, 25)
        t_bp4_mma_ws = measure_ms(lambda: ans_fa2.fused_bp4_fa2_v3_ws(q, ck4, cv4, True, splits_v3), flusher, 8, 25)
        k_tmp = torch.empty_like(k)
        v_tmp = torch.empty_like(v)
        sdpa_tmp = sdpa_fn_builder(q, k_tmp, v_tmp, causal=True, prefix_cache=True)

        def twopass_bp4_sdpa():
            ans_fa2.decompress_bp4_fast(ck4, out=k_tmp)
            ans_fa2.decompress_bp4_fast(cv4, out=v_tmp)
            return sdpa_tmp()

        t_tp_bp4 = measure_ms(twopass_bp4_sdpa, flusher, 8, 20)
        del ck4, cv4
        torch.cuda.empty_cache()

        # 3. BP3 FastAtomic -> Reg v2 & Tensor Core WS MMA
        pool3k = ans_fa2.BPScratchPool(B, H_kv, S_kv, mode="bp3")
        ck3 = ans_fa2.compress_bp3_fast_pool(k, pool3k).trimmed_clone()
        del pool3k
        pool3v = ans_fa2.BPScratchPool(B, H_kv, S_kv, mode="bp3")
        cv3 = ans_fa2.compress_bp3_fast_pool(v, pool3v).trimmed_clone()
        del pool3v
        torch.cuda.empty_cache()

        r_bp3 = (ck3.raw_bytes + cv3.raw_bytes) / (ck3.compressed_bytes + cv3.compressed_bytes)
        t_mod2b_reg = measure_ms(lambda: ans_fa2.fused_bp3_decode_reg(q, ck3, cv3, None, splits_reg_bp3), flusher, 8, 25)
        t_bp3_mma_ws = measure_ms(lambda: ans_fa2.fused_bp3_fa2_v3_ws(q, ck3, cv3, True, splits_v3), flusher, 8, 25)
        del ck3, cv3
        torch.cuda.empty_cache()

        # 4. V5 Fused_Asym3b_Reg (K=BP3_HeadBase, V=PRMT_Dict3b) & Fused_BP3Head_Reg (K=V=BP3_HeadBase)
        phb_k = ans_fa2.Asym3bScratchPool(B, H_kv, S_kv, is_dict=False)
        ck_hb = ans_fa2.compress_bp3_headbase_pool(k, phb_k).trimmed_clone()
        del phb_k
        pdc_v = ans_fa2.Asym3bScratchPool(B, H_kv, S_kv, is_dict=True)
        cv_dc = ans_fa2.compress_prmt_dict3b_pool(v, pdc_v).trimmed_clone()
        del pdc_v
        phb_v = ans_fa2.Asym3bScratchPool(B, H_kv, S_kv, is_dict=False)
        cv_hb = ans_fa2.compress_bp3_headbase_pool(v, phb_v).trimmed_clone()
        del phb_v
        torch.cuda.empty_cache()

        r_asym3b = (ck_hb.raw_bytes + cv_dc.raw_bytes) / (ck_hb.compressed_bytes + cv_dc.compressed_bytes)
        r_bp3hb = (ck_hb.raw_bytes + cv_hb.raw_bytes) / (ck_hb.compressed_bytes + cv_hb.compressed_bytes)
        splits_reg_asym = ans_fa2.auto_num_splits_decode_reg(B, H_kv, S_kv, G=G, is_bp3=False)
        t_asym3b_reg = measure_ms(lambda: ans_fa2.fused_asym3b_decode_reg(q, ck_hb, cv_dc, splits_reg_asym), flusher, 8, 25)
        t_bp3hb_reg = measure_ms(lambda: ans_fa2.fused_asym3b_decode_reg(q, ck_hb, cv_hb, splits_reg_asym), flusher, 8, 25)
        del ck_hb, cv_dc, cv_hb
        torch.cuda.empty_cache()

        # 5. rANS v4 64r ILP4 -> TwoPass + SDPA
        p4rk = ans_fa2.ANSV4ScratchPool(B, H_kv, S_kv, 10)
        ckr4 = ans_fa2.compress_kv_v4_layer_pool(k, p4rk, 10).trimmed_clone()
        del p4rk
        p4rv = ans_fa2.ANSV4ScratchPool(B, H_kv, S_kv, 10)
        cvr4 = ans_fa2.compress_kv_v4_layer_pool(v, p4rv, 10).trimmed_clone()
        del p4rv
        torch.cuda.empty_cache()

        r_rans4 = (ckr4.raw_bytes + cvr4.raw_bytes) / (ckr4.compressed_bytes + cvr4.compressed_bytes)

        def twopass_rans4_sdpa():
            ans_fa2.decompress_kv_v4_layer(ckr4, out=k_tmp)
            ans_fa2.decompress_kv_v4_layer(cvr4, out=v_tmp)
            return sdpa_tmp()

        t_tp_rans4 = measure_ms(twopass_rans4_sdpa, flusher, 8, 20)
        del ckr4, cvr4, k_tmp, v_tmp, k, v, q
        torch.cuda.empty_cache()
        gc.collect()

        eff = lambda ms: round((raw_bytes / 1e9) / (ms / 1e3), 1)
        row = {
            "B": B, "H_q": H_q, "H_kv": H_kv, "G": G, "S_kv": S_kv,
            "splits_v3": splits_v3, "splits_reg": splits_reg,
            "ratio_bp4": round(r_bp4, 4),
            "ratio_bp3": round(r_bp3, 4),
            "ratio_asym3b": round(r_asym3b, 4),
            "ratio_bp3head": round(r_bp3hb, 4),
            "ratio_rans4": round(r_rans4, 4),
            "sdpa_ms": round(t_sdpa, 3),
            "uncomp_fa2_v3_ms": round(t_fa2_v3, 3),
            "old_v3_ws_ms": round(t_old_ws, 3),
            "mod1_rans_reg_ms": round(t_mod1, 3),
            "mod2a_bp4_reg_ms": round(t_mod2a_reg, 3),
            "mod2b_bp3_reg_ms": round(t_mod2b_reg, 3),
            "asym3b_reg_ms": round(t_asym3b_reg, 3),
            "bp3head_reg_ms": round(t_bp3hb_reg, 3),
            "bp4_mma_seq_ms": round(t_bp4_mma_seq, 3),
            "bp4_mma_ws_ms": round(t_bp4_mma_ws, 3),
            "bp3_mma_ws_ms": round(t_bp3_mma_ws, 3),
            "twopass_bp4_sdpa_ms": round(t_tp_bp4, 3),
            "twopass_rans4_sdpa_ms": round(t_tp_rans4, 3),
            "eff_gbps_sdpa": eff(t_sdpa),
            "eff_gbps_uncomp_fa2": eff(t_fa2_v3),
            "eff_gbps_old_ws": eff(t_old_ws),
            "eff_gbps_bp4_reg": eff(t_mod2a_reg),
            "eff_gbps_bp3_reg": eff(t_mod2b_reg),
            "eff_gbps_asym3b_reg": eff(t_asym3b_reg),
            "eff_gbps_bp3head_reg": eff(t_bp3hb_reg),
            "eff_gbps_bp4_mma_seq": eff(t_bp4_mma_seq),
            "eff_gbps_bp4_mma_ws": eff(t_bp4_mma_ws),
            "eff_gbps_bp3_mma_ws": eff(t_bp3_mma_ws),
            "eff_gbps_twopass_bp4": eff(t_tp_bp4),
            "eff_gbps_twopass_rans4": eff(t_tp_rans4),
            "bp4_reg_vs_sdpa": round(t_sdpa / t_mod2a_reg, 3),
            "asym3b_reg_vs_sdpa": round(t_sdpa / t_asym3b_reg, 3),
            "bp3head_reg_vs_sdpa": round(t_sdpa / t_bp3hb_reg, 3),
            "bp4_mma_ws_vs_reg": round(t_mod2a_reg / t_bp4_mma_ws, 2),
            "bp4_mma_ws_vs_fa2": round(t_fa2_v3 / t_bp4_mma_ws, 3),
            "bp4_mma_ws_vs_sdpa": round(t_sdpa / t_bp4_mma_ws, 3),
        }
        rows.append(row)
        print(
            f"\nB={B:2d}, G={G} ({H_q}/{H_kv}), S_kv={S_kv} (splits_v3={splits_v3}, "
            f"R_bp4={r_bp4:.2f}x, R_bp3={r_bp3:.2f}x, R_asym3b={r_asym3b:.2f}x, R_rans4={r_rans4:.2f}x)"
        )
        print(
            f"  Uncomp:    SDPA={t_sdpa:.3f}ms ({row['eff_gbps_sdpa']}GB/s) | "
            f"FA2_v3={t_fa2_v3:.3f}ms ({row['eff_gbps_uncomp_fa2']}GB/s)"
        )
        print(
            f"  Scalar v2: Old_WS={t_old_ws:.3f}ms ({row['eff_gbps_old_ws']}GB/s) | "
            f"rANS_Reg={t_mod1:.3f}ms | BP4_Reg={t_mod2a_reg:.3f}ms ({row['eff_gbps_bp4_reg']}GB/s, "
            f"{row['bp4_reg_vs_sdpa']:.2f}x SDPA) | BP3_Reg={t_mod2b_reg:.3f}ms ({row['eff_gbps_bp3_reg']}GB/s)"
        )
        print(
            f"  V5 SWAR3b: Asym3b_Reg={t_asym3b_reg:.3f}ms ({row['eff_gbps_asym3b_reg']}GB/s, "
            f"{row['asym3b_reg_vs_sdpa']:.2f}x SDPA) | BP3Head_Reg={t_bp3hb_reg:.3f}ms ({row['eff_gbps_bp3head_reg']}GB/s, "
            f"{row['bp3head_reg_vs_sdpa']:.2f}x SDPA)"
        )
        print(
            f"  TC Fused:  BP4_MMA_Seq={t_bp4_mma_seq:.3f}ms ({row['eff_gbps_bp4_mma_seq']}GB/s) | "
            f"BP4_MMA_WS={t_bp4_mma_ws:.3f}ms ({row['eff_gbps_bp4_mma_ws']}GB/s, "
            f"{row['bp4_mma_ws_vs_reg']}x vs BP4Reg, {row['bp4_mma_ws_vs_fa2']:.2f}x vs FA2v3)"
        )
        print(
            f"             BP3_MMA_WS={t_bp3_mma_ws:.3f}ms ({row['eff_gbps_bp3_mma_ws']}GB/s)"
        )
        print(
            f"  TwoPass:   BP4Fast+SDPA={t_tp_bp4:.3f}ms ({row['eff_gbps_twopass_bp4']}GB/s) | "
            f"rANSv4+SDPA={t_tp_rans4:.3f}ms ({row['eff_gbps_twopass_rans4']}GB/s)"
        )
    return rows


def _make_decoder_weights(hidden: int, q_dim: int, kv_dim: int, ffn: int) -> Dict[str, torch.Tensor]:
    # Scale cleanly to avoid NaN/Inf in chained GEMMs
    inv_h = 1.0 / math.sqrt(hidden)
    inv_f = 1.0 / math.sqrt(ffn)
    return {
        "w_qkv": (torch.randn((q_dim + 2 * kv_dim, hidden), device="cuda", dtype=torch.bfloat16) * inv_h),
        "w_o": (torch.randn((hidden, q_dim), device="cuda", dtype=torch.bfloat16) * inv_h),
        "w_gu": (torch.randn((2 * ffn, hidden), device="cuda", dtype=torch.bfloat16) * inv_h),
        "w_down": (torch.randn((hidden, ffn), device="cuda", dtype=torch.bfloat16) * inv_f),
    }


def run_bench3_capacity_serving(flusher: L2Flusher) -> List[Dict]:
    print("\n" + "=" * 100)
    print("BENCH 3: High-Concurrency Fixed-KV-VRAM End-to-End Decode Layer Serving Throughput (Tokens/sec)")
    print("=" * 100)
    rows = []
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)

    scenarios = [
        # (name, hidden, ffn, H_q, H_kv, B_uncomp, S_kv)
        ("Llama3-8B_8K_B32", 4096, 14336, 32, 8, 32, 8192),
        ("Llama3-8B_16K_B32", 4096, 14336, 32, 8, 32, 16384),
        ("Llama3-70B_8K_B64", 8192, 28672, 64, 8, 64, 8192),
        ("Llama3-70B_16K_B32", 8192, 28672, 64, 8, 32, 16384),
    ]

    for sname, hidden, ffn, H_q, H_kv, B_u, S_kv in scenarios:
        kv_budget_gb = (B_u * H_kv * S_kv * 128 * 2 * 2) / (1024**3)
        if total_vram_gb < 14.0 and kv_budget_gb >= 1.5:
            print(f"Skipping {sname} due to low VRAM ({total_vram_gb:.1f} GiB)")
            continue

        G = H_q // H_kv
        q_dim = H_q * 128
        kv_dim = H_kv * 128
        weights = _make_decoder_weights(hidden, q_dim, kv_dim, ffn)

        def run_layer_step(x_in: torch.Tensor, attn_fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
            qkv = F.linear(x_in, weights["w_qkv"])
            q_new = qkv[:, :q_dim].contiguous().view(x_in.size(0), H_q, 1, 128)
            attn_out = attn_fn(q_new).reshape(x_in.size(0), q_dim)
            h = x_in + F.linear(attn_out, weights["w_o"])
            gu = F.linear(h, weights["w_gu"])
            g, u = gu.chunk(2, dim=-1)
            return h + F.linear(F.silu(g) * u, weights["w_down"])

        # Calibrate exact batch sizes fitting inside the SAME KV VRAM budget as B_u uncompressed
        probe_k = make_real_layer_1p44x_kv(1, H_kv, S_kv, 128, seed=1)
        probe_v = make_real_layer_1p44x_kv(1, H_kv, S_kv, 128, seed=2)

        p4_probe = ans_fa2.BPScratchPool(1, H_kv, S_kv, mode="bp4")
        c4_k = ans_fa2.compress_bp4_fast_pool(probe_k, p4_probe).trimmed_clone()
        c4_v = ans_fa2.compress_bp4_fast_pool(probe_v, p4_probe).trimmed_clone()
        R_bp4 = (c4_k.raw_bytes + c4_v.raw_bytes) / (c4_k.compressed_bytes + c4_v.compressed_bytes)
        B_bp4 = max(B_u, int(math.floor(B_u * R_bp4)))
        del p4_probe, c4_k, c4_v

        p3_probe = ans_fa2.BPScratchPool(1, H_kv, S_kv, mode="bp3")
        c3_k = ans_fa2.compress_bp3_fast_pool(probe_k, p3_probe).trimmed_clone()
        c3_v = ans_fa2.compress_bp3_fast_pool(probe_v, p3_probe).trimmed_clone()
        R_bp3 = (c3_k.raw_bytes + c3_v.raw_bytes) / (c3_k.compressed_bytes + c3_v.compressed_bytes)
        B_bp3 = max(B_u, int(math.floor(B_u * R_bp3)))
        del p3_probe, c3_k, c3_v

        phb_probe = ans_fa2.Asym3bScratchPool(1, H_kv, S_kv, is_dict=False)
        pdc_probe = ans_fa2.Asym3bScratchPool(1, H_kv, S_kv, is_dict=True)
        chb_k = ans_fa2.compress_bp3_headbase_pool(probe_k, phb_probe).trimmed_clone()
        chb_v = ans_fa2.compress_bp3_headbase_pool(probe_v, phb_probe).trimmed_clone()
        cdc_v = ans_fa2.compress_prmt_dict3b_pool(probe_v, pdc_probe).trimmed_clone()
        R_bp3hb = (chb_k.raw_bytes + chb_v.raw_bytes) / (chb_k.compressed_bytes + chb_v.compressed_bytes)
        R_asym3b = (chb_k.raw_bytes + cdc_v.raw_bytes) / (chb_k.compressed_bytes + cdc_v.compressed_bytes)
        B_bp3hb = max(B_u, int(math.floor(B_u * R_bp3hb)))
        B_asym3b = max(B_u, int(math.floor(B_u * R_asym3b)))
        del phb_probe, pdc_probe, chb_k, chb_v, cdc_v

        pr4_probe = ans_fa2.ANSV4ScratchPool(1, H_kv, S_kv, 10)
        cr4_k = ans_fa2.compress_kv_v4_layer_pool(probe_k, pr4_probe, 10).trimmed_clone()
        cr4_v = ans_fa2.compress_kv_v4_layer_pool(probe_v, pr4_probe, 10).trimmed_clone()
        R_rans4 = (cr4_k.raw_bytes + cr4_v.raw_bytes) / (cr4_k.compressed_bytes + cr4_v.compressed_bytes)
        B_rans4 = max(B_u, int(math.floor(B_u * R_rans4)))
        del pr4_probe, cr4_k, cr4_v, probe_k, probe_v
        torch.cuda.empty_cache()

        results_map = {}

        # 1. Uncompressed baselines at B_u
        x_u = torch.randn((B_u, hidden), device="cuda", dtype=torch.bfloat16)
        k_u = make_real_layer_1p44x_kv(B_u, H_kv, S_kv, 128, seed=10)
        v_u = make_real_layer_1p44x_kv(B_u, H_kv, S_kv, 128, seed=11)
        splits_u = ans_fa2.auto_num_splits_gqa(B_u, H_kv, 1, S_kv, G)
        q_u = torch.randn((B_u, H_q, 1, 128), device="cuda", dtype=torch.bfloat16)

        # Clean SDPA attn_fn preserving GQA fallback from sdpa_fn_builder
        def _build_gqa_sdpa_caller(q_probe, k_ref, v_ref):
            # Test enable_gqa support on dummy tensor
            try:
                _ = F.scaled_dot_product_attention(q_probe[:1, :, :1, :], k_ref[:1, :, :1, :], v_ref[:1, :, :1, :], is_causal=False, enable_gqa=True)
                return lambda qq: F.scaled_dot_product_attention(qq, k_ref, v_ref, is_causal=False, enable_gqa=True)
            except Exception:
                k_rep = k_ref.repeat_interleave(G, dim=1)
                v_rep = v_ref.repeat_interleave(G, dim=1)
                return lambda qq: F.scaled_dot_product_attention(qq, k_rep, v_rep, is_causal=False)

        sdpa_caller_u = _build_gqa_sdpa_caller(q_u, k_u, v_u)
        t_attn_sdpa = measure_ms(lambda: sdpa_caller_u(q_u), flusher, 6, 15)
        t_layer_sdpa = measure_ms(lambda: run_layer_step(x_u, sdpa_caller_u), flusher, 6, 15)

        t_attn_fa2 = measure_ms(lambda: ans_fa2.uncompressed_fa2_gqa_v3(q_u, k_u, v_u, True, splits_u), flusher, 6, 15)
        t_layer_fa2 = measure_ms(
            lambda: run_layer_step(x_u, lambda qq: ans_fa2.uncompressed_fa2_gqa_v3(qq, k_u, v_u, True, splits_u)),
            flusher, 6, 15,
        )
        results_map["Uncomp_SDPA"] = (B_u, t_attn_sdpa, t_layer_sdpa)
        results_map["Uncomp_FA2_v3"] = (B_u, t_attn_fa2, t_layer_fa2)
        del k_u, v_u, q_u, x_u, sdpa_caller_u
        torch.cuda.empty_cache()

        # 2. Compressed BP4 at B_bp4 (same KV VRAM budget!)
        x_bp4 = torch.randn((B_bp4, hidden), device="cuda", dtype=torch.bfloat16)
        q_bp4 = torch.randn((B_bp4, H_q, 1, 128), device="cuda", dtype=torch.bfloat16)
        k_tmp = make_real_layer_1p44x_kv(B_bp4, H_kv, S_kv, 128, seed=20)
        p4k = ans_fa2.BPScratchPool(B_bp4, H_kv, S_kv, mode="bp4")
        ck4 = ans_fa2.compress_bp4_fast_pool(k_tmp, p4k).trimmed_clone()
        del p4k, k_tmp
        torch.cuda.empty_cache()

        v_tmp = make_real_layer_1p44x_kv(B_bp4, H_kv, S_kv, 128, seed=21)
        p4v = ans_fa2.BPScratchPool(B_bp4, H_kv, S_kv, mode="bp4")
        cv4 = ans_fa2.compress_bp4_fast_pool(v_tmp, p4v).trimmed_clone()
        del p4v, v_tmp
        torch.cuda.empty_cache()

        splits_4 = ans_fa2.auto_num_splits_gqa(B_bp4, H_kv, 1, S_kv, G)
        splits_4_reg = ans_fa2.auto_num_splits_decode_reg(B_bp4, H_kv, S_kv, G=G, is_bp3=False)
        t_attn_4reg = measure_ms(lambda: ans_fa2.fused_bp4_decode_reg(q_bp4, ck4, cv4, splits_4_reg), flusher, 6, 15)
        t_layer_4reg = measure_ms(
            lambda: run_layer_step(x_bp4, lambda qq: ans_fa2.fused_bp4_decode_reg(qq, ck4, cv4, splits_4_reg)),
            flusher, 6, 15,
        )
        t_attn_4ws = measure_ms(lambda: ans_fa2.fused_bp4_fa2_v3_ws(q_bp4, ck4, cv4, True, splits_4), flusher, 6, 15)
        t_layer_4ws = measure_ms(
            lambda: run_layer_step(x_bp4, lambda qq: ans_fa2.fused_bp4_fa2_v3_ws(qq, ck4, cv4, True, splits_4)),
            flusher, 6, 15,
        )

        # TwoPass BP4Fast + SDPA at B_bp4 (reusing workspace scratch)
        ws_k = torch.empty((B_bp4, H_kv, S_kv, 128), device="cuda", dtype=torch.bfloat16)
        ws_v = torch.empty((B_bp4, H_kv, S_kv, 128), device="cuda", dtype=torch.bfloat16)
        sdpa_caller_4 = _build_gqa_sdpa_caller(q_bp4, ws_k, ws_v)

        def tp4_fn(qq):
            ans_fa2.decompress_bp4_fast(ck4, out=ws_k)
            ans_fa2.decompress_bp4_fast(cv4, out=ws_v)
            return sdpa_caller_4(qq)

        t_attn_tp4 = measure_ms(lambda: tp4_fn(q_bp4), flusher, 6, 15)
        t_layer_tp4 = measure_ms(lambda: run_layer_step(x_bp4, tp4_fn), flusher, 6, 15)

        results_map["Fused_BP4_Reg"] = (B_bp4, t_attn_4reg, t_layer_4reg)
        results_map["Fused_BP4_MMA_WS"] = (B_bp4, t_attn_4ws, t_layer_4ws)
        results_map["TwoPass_BP4Fast_SDPA"] = (B_bp4, t_attn_tp4, t_layer_tp4)
        del ck4, cv4, ws_k, ws_v, q_bp4, x_bp4, sdpa_caller_4
        torch.cuda.empty_cache()

        # 3. Compressed BP3 Reg v2, Progressive Top-25%, and Fused MMA WS at B_bp3
        x_bp3 = torch.randn((B_bp3, hidden), device="cuda", dtype=torch.bfloat16)
        q_bp3 = torch.randn((B_bp3, H_q, 1, 128), device="cuda", dtype=torch.bfloat16)
        k_tmp = make_real_layer_1p44x_kv(B_bp3, H_kv, S_kv, 128, seed=30)
        p3k = ans_fa2.BPScratchPool(B_bp3, H_kv, S_kv, mode="bp3")
        ck3 = ans_fa2.compress_bp3_fast_pool(k_tmp, p3k).trimmed_clone()
        del p3k, k_tmp
        torch.cuda.empty_cache()

        v_tmp = make_real_layer_1p44x_kv(B_bp3, H_kv, S_kv, 128, seed=31)
        p3v = ans_fa2.BPScratchPool(B_bp3, H_kv, S_kv, mode="bp3")
        cv3 = ans_fa2.compress_bp3_fast_pool(v_tmp, p3v).trimmed_clone()
        del p3v, v_tmp
        torch.cuda.empty_cache()

        splits_3 = ans_fa2.auto_num_splits_gqa(B_bp3, H_kv, 1, S_kv, G)
        splits_3_reg = ans_fa2.auto_num_splits_decode_reg(B_bp3, H_kv, S_kv, G=G, is_bp3=True)
        t_attn_3reg = measure_ms(lambda: ans_fa2.fused_bp3_decode_reg(q_bp3, ck3, cv3, None, splits_3_reg), flusher, 6, 15)
        t_layer_3reg = measure_ms(
            lambda: run_layer_step(x_bp3, lambda qq: ans_fa2.fused_bp3_decode_reg(qq, ck3, cv3, None, splits_3_reg)),
            flusher, 6, 15,
        )
        t_attn_3p25 = measure_ms(lambda: ans_fa2.progressive_bp3_decode_reg(q_bp3, ck3, cv3, 0.25), flusher, 6, 15)
        t_layer_3p25 = measure_ms(
            lambda: run_layer_step(x_bp3, lambda qq: ans_fa2.progressive_bp3_decode_reg(qq, ck3, cv3, 0.25)),
            flusher, 6, 15,
        )
        t_attn_3ws = measure_ms(lambda: ans_fa2.fused_bp3_fa2_v3_ws(q_bp3, ck3, cv3, True, splits_3), flusher, 6, 15)
        t_layer_3ws = measure_ms(
            lambda: run_layer_step(x_bp3, lambda qq: ans_fa2.fused_bp3_fa2_v3_ws(qq, ck3, cv3, True, splits_3)),
            flusher, 6, 15,
        )
        results_map["Fused_BP3_Reg"] = (B_bp3, t_attn_3reg, t_layer_3reg)
        results_map["Prog_BP3_Reg_25pct"] = (B_bp3, t_attn_3p25, t_layer_3p25)
        results_map["Fused_BP3_MMA_WS"] = (B_bp3, t_attn_3ws, t_layer_3ws)
        del ck3, cv3, q_bp3, x_bp3
        torch.cuda.empty_cache()

        # 3B. V5 Fused_Asym3b_Reg (K=BP3_HeadBase, V=PRMT_Dict3b) & Fused_BP3Head_Reg (K=V=BP3_HeadBase)
        x_as = torch.randn((B_asym3b, hidden), device="cuda", dtype=torch.bfloat16)
        q_as = torch.randn((B_asym3b, H_q, 1, 128), device="cuda", dtype=torch.bfloat16)
        k_tmp = make_real_layer_1p44x_kv(B_asym3b, H_kv, S_kv, 128, seed=32)
        pas_k = ans_fa2.Asym3bScratchPool(B_asym3b, H_kv, S_kv, is_dict=False)
        ck_as = ans_fa2.compress_bp3_headbase_pool(k_tmp, pas_k).trimmed_clone()
        del pas_k, k_tmp
        torch.cuda.empty_cache()

        v_tmp = make_real_layer_1p44x_kv(B_asym3b, H_kv, S_kv, 128, seed=33)
        pas_v = ans_fa2.Asym3bScratchPool(B_asym3b, H_kv, S_kv, is_dict=True)
        cv_as = ans_fa2.compress_prmt_dict3b_pool(v_tmp, pas_v).trimmed_clone()
        del pas_v, v_tmp
        torch.cuda.empty_cache()

        splits_asym = ans_fa2.auto_num_splits_decode_reg(B_asym3b, H_kv, S_kv, G=G, is_bp3=False)
        t_attn_as = measure_ms(lambda: ans_fa2.fused_asym3b_decode_reg(q_as, ck_as, cv_as, splits_asym), flusher, 6, 15)
        t_layer_as = measure_ms(
            lambda: run_layer_step(x_as, lambda qq: ans_fa2.fused_asym3b_decode_reg(qq, ck_as, cv_as, splits_asym)),
            flusher, 6, 15,
        )
        results_map["Fused_Asym3b_Reg"] = (B_asym3b, t_attn_as, t_layer_as)
        del ck_as, cv_as, q_as, x_as
        torch.cuda.empty_cache()

        x_hb = torch.randn((B_bp3hb, hidden), device="cuda", dtype=torch.bfloat16)
        q_hb = torch.randn((B_bp3hb, H_q, 1, 128), device="cuda", dtype=torch.bfloat16)
        k_tmp = make_real_layer_1p44x_kv(B_bp3hb, H_kv, S_kv, 128, seed=34)
        phb_k = ans_fa2.Asym3bScratchPool(B_bp3hb, H_kv, S_kv, is_dict=False)
        ck_hb = ans_fa2.compress_bp3_headbase_pool(k_tmp, phb_k).trimmed_clone()
        del phb_k, k_tmp
        torch.cuda.empty_cache()

        v_tmp = make_real_layer_1p44x_kv(B_bp3hb, H_kv, S_kv, 128, seed=35)
        phb_v = ans_fa2.Asym3bScratchPool(B_bp3hb, H_kv, S_kv, is_dict=False)
        cv_hb = ans_fa2.compress_bp3_headbase_pool(v_tmp, phb_v).trimmed_clone()
        del phb_v, v_tmp
        torch.cuda.empty_cache()

        splits_hb = ans_fa2.auto_num_splits_decode_reg(B_bp3hb, H_kv, S_kv, G=G, is_bp3=False)
        t_attn_hb = measure_ms(lambda: ans_fa2.fused_asym3b_decode_reg(q_hb, ck_hb, cv_hb, splits_hb), flusher, 6, 15)
        t_layer_hb = measure_ms(
            lambda: run_layer_step(x_hb, lambda qq: ans_fa2.fused_asym3b_decode_reg(qq, ck_hb, cv_hb, splits_hb)),
            flusher, 6, 15,
        )
        results_map["Fused_BP3Head_Reg"] = (B_bp3hb, t_attn_hb, t_layer_hb)
        del ck_hb, cv_hb, q_hb, x_hb
        torch.cuda.empty_cache()

        # 4. Compressed rANS_v4 + SDPA at B_rans4 (~1.44x-1.48x)
        x_r4 = torch.randn((B_rans4, hidden), device="cuda", dtype=torch.bfloat16)
        q_r4 = torch.randn((B_rans4, H_q, 1, 128), device="cuda", dtype=torch.bfloat16)
        k_tmp = make_real_layer_1p44x_kv(B_rans4, H_kv, S_kv, 128, seed=40)
        prk = ans_fa2.ANSV4ScratchPool(B_rans4, H_kv, S_kv, 10)
        ckr4 = ans_fa2.compress_kv_v4_layer_pool(k_tmp, prk, 10).trimmed_clone()
        del prk, k_tmp
        torch.cuda.empty_cache()

        v_tmp = make_real_layer_1p44x_kv(B_rans4, H_kv, S_kv, 128, seed=41)
        prv = ans_fa2.ANSV4ScratchPool(B_rans4, H_kv, S_kv, 10)
        cvr4 = ans_fa2.compress_kv_v4_layer_pool(v_tmp, prv, 10).trimmed_clone()
        del prv, v_tmp
        torch.cuda.empty_cache()

        ws_k = torch.empty((B_rans4, H_kv, S_kv, 128), device="cuda", dtype=torch.bfloat16)
        ws_v = torch.empty((B_rans4, H_kv, S_kv, 128), device="cuda", dtype=torch.bfloat16)
        sdpa_caller_r4 = _build_gqa_sdpa_caller(q_r4, ws_k, ws_v)

        def tpr4_fn(qq):
            ans_fa2.decompress_kv_v4_layer(ckr4, out=ws_k)
            ans_fa2.decompress_kv_v4_layer(cvr4, out=ws_v)
            return sdpa_caller_r4(qq)

        t_attn_tpr4 = measure_ms(lambda: tpr4_fn(q_r4), flusher, 6, 15)
        t_layer_tpr4 = measure_ms(lambda: run_layer_step(x_r4, tpr4_fn), flusher, 6, 15)
        results_map["TwoPass_rANSv4_SDPA"] = (B_rans4, t_attn_tpr4, t_layer_tpr4)

        del ckr4, cvr4, ws_k, ws_v, q_r4, x_r4, sdpa_caller_r4, weights
        torch.cuda.empty_cache()
        gc.collect()

        base_layer_sdpa_tps = B_u / (results_map["Uncomp_SDPA"][2] / 1e3)
        base_attn_sdpa_tps = B_u / (results_map["Uncomp_SDPA"][1] / 1e3)
        base_layer_fa2_tps = B_u / (results_map["Uncomp_FA2_v3"][2] / 1e3)

        print(
            f"\n[{sname}] Fixed KV VRAM={kv_budget_gb:.2f} GiB | B_uncomp={B_u}, "
            f"B_bp4={B_bp4} ({R_bp4:.2f}x), B_bp3={B_bp3} ({R_bp3:.2f}x), "
            f"B_asym3b={B_asym3b} ({R_asym3b:.2f}x), B_bp3head={B_bp3hb} ({R_bp3hb:.2f}x), "
            f"B_rans4={B_rans4} ({R_rans4:.2f}x)"
        )
        for mname, (b_cur, ta, tl) in results_map.items():
            a_tps = b_cur / (ta / 1e3)
            l_tps = b_cur / (tl / 1e3)
            row = {
                "scenario": sname,
                "hidden": hidden,
                "ffn": ffn,
                "H_q": H_q,
                "H_kv": H_kv,
                "S_kv": S_kv,
                "kv_budget_gb": round(kv_budget_gb, 2),
                "method": mname,
                "batch_size": b_cur,
                "attn_ms": round(ta, 3),
                "layer_ms": round(tl, 3),
                "attn_tok_per_s": round(a_tps, 1),
                "layer_tok_per_s": round(l_tps, 1),
                "attn_vs_sdpa": round(a_tps / base_attn_sdpa_tps, 3),
                "layer_vs_sdpa": round(l_tps / base_layer_sdpa_tps, 3),
                "layer_vs_fa2v3": round(l_tps / base_layer_fa2_tps, 3),
            }
            rows.append(row)
            print(
                f"  {mname:21s} (B={b_cur:2d}) | Attn={ta:6.3f}ms ({a_tps:8.0f} tok/s, {row['attn_vs_sdpa']:.2f}x SDPA) | "
                f"Layer={tl:6.3f}ms ({l_tps:8.0f} tok/s, {row['layer_vs_sdpa']:.2f}x SDPA / {row['layer_vs_fa2v3']:.2f}x FA2)"
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=str, default="/tmp/zipcake_serving_v4_results.json")
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    print(
        f"Device: {props.name} (CC {props.major}.{props.minor}, SMs={props.multi_processor_count}, "
        f"VRAM={props.total_memory / (1024**3):.2f} GiB), torch={torch.__version__}, cuda={torch.version.cuda}"
    )
    flusher = L2Flusher(128)
    raw_hbm_gbps = measure_raw_hbm_bw(flusher)
    print(f"Empirical Raw HBM Copy Bandwidth (256 MiB R+W): {raw_hbm_gbps:.1f} GB/s")

    results = {
        "device_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "raw_hbm_copy_gbps": raw_hbm_gbps,
        "bench1_codecs": run_bench1_codecs(flusher),
        "bench2_hbm_decode": run_bench2_hbm_decode(flusher),
        "bench3_capacity_serving": run_bench3_capacity_serving(flusher),
    }

    with open(args.json_out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Serving V4 JSON to {args.json_out}")
    print("=== SERVING_V4_JSON_START ===")
    print(json.dumps(results, indent=2))
    print("=== SERVING_V4_JSON_END ===")


if __name__ == "__main__":
    main()

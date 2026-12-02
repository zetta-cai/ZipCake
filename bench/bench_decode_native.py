import argparse
import json
import math
from typing import Dict, List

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


def make_peaked_kv(q: torch.Tensor, k_base: torch.Tensor, seed: int = 999) -> torch.Tensor:
    """Inject ~5% salient key pages matching realistic attention sparsity."""
    B, H_q, _, D = q.shape
    _, H_kv, S_kv, _ = k_base.shape
    num_tiles = (S_kv + 63) // 64
    k = k_base.clone()
    q_mean = q.float().view(B, H_kv, H_q // H_kv, D).mean(dim=2, keepdim=True)
    q_mean_sq = (q_mean * q_mean).sum(dim=-1, keepdim=True).clamp(min=1e-6)
    k_sal = (q_mean * (12.5 * math.sqrt(float(D)) / q_mean_sq)).to(torch.bfloat16)
    gen = torch.Generator(device=q.device).manual_seed(seed)
    salient_cnt = max(2, num_tiles // 20)
    salient_pages = torch.randperm(num_tiles, generator=gen, device=q.device)[:salient_cnt].tolist()
    for p in salient_pages:
        t = p * 64 + 8
        if t + 4 <= S_kv:
            k[:, :, t : t + 4, :] = k_sal
    return k


def run_codec_shootout(flusher: L2Flusher) -> List[Dict]:
    print("\n" + "=" * 95)
    print("BENCH A: Standalone Codec Shootout (S_kv=32768, B=1, H_kv=8, D=128)")
    print("=" * 95)
    rows = []
    B, H_kv, S_kv, D = 1, 8, 32768, 128
    pool = ans_fa2.CompressScratchPool(B, H_kv, S_kv, prob_bits=10)

    for dist_name, make_fn in [
        ("zipcake_4x", lambda: make_zipcake_like_kv(B, H_kv, S_kv, D, seed=100 + S_kv)),
        ("llama_8x_outlier", lambda: make_heavy_outlier_kv(B, H_kv, S_kv, D, seed=200 + S_kv)),
    ]:
        kv = make_fn()
        ent = bf16_exponent_entropy(kv)
        raw_bytes = kv.numel() * 2
        out_tmp = torch.empty_like(kv)

        # 1. rANS v3 FastPool (p=10)
        t_c_rans = measure_ms(lambda: ans_fa2.compress_kv_v3_fast_pool(kv, pool, prob_bits=10), flusher, 5, 15)
        ck_rans = ans_fa2.compress_kv_v3_fast(kv, prob_bits=10)
        t_d_rans = measure_ms(lambda: ans_fa2.decompress_kv_v3(ck_rans, out=out_tmp), flusher, 5, 20)

        # 2. BitPack-4b
        t_c_bp4 = measure_ms(lambda: ans_fa2.compress_bp4(kv), flusher, 5, 15)
        ck_bp4 = ans_fa2.compress_bp4(kv)
        t_d_bp4 = measure_ms(lambda: ans_fa2.decompress_bp4(ck_bp4, out=out_tmp), flusher, 5, 20)

        # 3. BitPack-3b (SignExp4+Mant7)
        t_c_bp3 = measure_ms(lambda: ans_fa2.compress_bp3(kv), flusher, 5, 15)
        ck_bp3 = ans_fa2.compress_bp3(kv)
        t_d_bp3 = measure_ms(lambda: ans_fa2.decompress_bp3(ck_bp3, out=out_tmp), flusher, 5, 20)

        variants = [
            ("rANS_v3_FastPool", ck_rans.compressed_bytes, ck_rans.compression_ratio, t_c_rans, t_d_rans, None),
            ("BitPack_4b", ck_bp4.compressed_bytes, ck_bp4.compression_ratio, t_c_bp4, t_d_bp4, ck_bp4.outlier_rate),
            ("BitPack_3b", ck_bp3.compressed_bytes, ck_bp3.compression_ratio, t_c_bp3, t_d_bp3, ck_bp3.outlier_rate),
        ]
        for cname, cbytes, ratio, tc, td, orate in variants:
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
                f"{dist_name:16s} | {cname:16s} | R={ratio:.3f}x ({row['comp_mb']:5.2f}/{row['raw_mb']:5.2f}M) | "
                f"Out={o_str} | Comp={tc:5.3f}ms ({row['comp_gbps']:6.1f}GB/s) | "
                f"Decomp={td:5.3f}ms ({row['decomp_gbps']:6.1f}GB/s)"
            )
    return rows


def run_hbm_decode_shootout(flusher: L2Flusher) -> List[Dict]:
    print("\n" + "=" * 95)
    print("BENCH B: HBM In-Memory Decode (S_q=1, D=128, L2-Flushed 128 MiB) Head-to-Head")
    print("=" * 95)
    rows = []
    configs = [
        # (B, H_q, H_kv, S_kv)
        (1, 32, 8, 32768),
        (1, 32, 8, 65536),
        (4, 32, 8, 16384),
        (1, 32, 4, 65536),
    ]

    for B, H_q, H_kv, S_kv in configs:
        G = H_q // H_kv
        gen = torch.Generator(device="cuda").manual_seed(700 + S_kv + B + G)
        q = (torch.randn((B, H_q, 1, 128), device="cuda", dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
        k_base = make_zipcake_like_kv(B, H_kv, S_kv, 128, seed=800 + S_kv + H_kv)
        k = make_peaked_kv(q, k_base, seed=900 + S_kv + H_kv)
        v = make_zipcake_like_kv(B, H_kv, S_kv, 128, seed=1000 + S_kv + H_kv)

        ck_ans = ans_fa2.compress_kv_v3_fast(k, prob_bits=10)
        cv_ans = ans_fa2.compress_kv_v3_fast(v, prob_bits=10)
        ck_bp4 = ans_fa2.compress_bp4(k)
        cv_bp4 = ans_fa2.compress_bp4(v)
        ck_bp3 = ans_fa2.compress_bp3(k)
        cv_bp3 = ans_fa2.compress_bp3(v)

        k_tmp = torch.empty_like(k)
        v_tmp = torch.empty_like(v)

        splits_v3 = ans_fa2.auto_num_splits_gqa(B, H_kv, 1, S_kv, G)
        splits_reg = ans_fa2.auto_num_splits_decode_reg(B, H_kv, S_kv)
        splits_p25 = ans_fa2.auto_num_splits_decode_reg(B, H_kv, max(64, S_kv // 4))
        splits_p12 = ans_fa2.auto_num_splits_decode_reg(B, H_kv, max(64, S_kv // 8))

        sdpa_call = sdpa_fn_builder(q, k, v, causal=True, prefix_cache=True)

        def twopass_rans_fn():
            ans_fa2.decompress_kv_v3(ck_ans, out=k_tmp)
            ans_fa2.decompress_kv_v3(cv_ans, out=v_tmp)
            return ans_fa2.uncompressed_decode_reg(q, k_tmp, v_tmp, num_splits=splits_reg)

        t_sdpa = measure_ms(sdpa_call, flusher, 10, 30)
        t_fa2_v3 = measure_ms(lambda: ans_fa2.uncompressed_fa2_gqa_v3(q, k, v, True, splits_v3), flusher, 10, 30)
        t_u_reg = measure_ms(lambda: ans_fa2.uncompressed_decode_reg(q, k, v, splits_reg), flusher, 10, 30)
        t_tp = measure_ms(twopass_rans_fn, flusher, 8, 20)
        t_old_ws = measure_ms(lambda: ans_fa2.fused_ans_fa2_v3_ws(q, ck_ans, cv_ans, True, splits_v3), flusher, 8, 20)
        t_rans_reg = measure_ms(lambda: ans_fa2.fused_rans_decode_reg(q, ck_ans, cv_ans, splits_reg), flusher, 10, 30)
        t_bp4_reg = measure_ms(lambda: ans_fa2.fused_bp4_decode_reg(q, ck_bp4, cv_bp4, splits_reg), flusher, 10, 30)
        t_bp3_reg = measure_ms(lambda: ans_fa2.fused_bp3_decode_reg(q, ck_bp3, cv_bp3, None, splits_reg), flusher, 10, 30)
        t_p25 = measure_ms(lambda: ans_fa2.progressive_bp3_decode_reg(q, ck_bp3, cv_bp3, 0.25, splits_p25), flusher, 10, 30)
        t_p12 = measure_ms(lambda: ans_fa2.progressive_bp3_decode_reg(q, ck_bp3, cv_bp3, 0.125, splits_p12), flusher, 10, 30)

        # Measure fidelity of progressive sparse runs on the peaked attention instance
        exact_ref = ans_fa2.uncompressed_decode_reg(q, k, v, num_splits=splits_reg)
        out_p25 = ans_fa2.progressive_bp3_decode_reg(q, ck_bp3, cv_bp3, 0.25, splits_p25)
        out_p12 = ans_fa2.progressive_bp3_decode_reg(q, ck_bp3, cv_bp3, 0.125, splits_p12)
        cos_p25 = F.cosine_similarity(out_p25.float().view(-1), exact_ref.float().view(-1), dim=0).item()
        cos_p12 = F.cosine_similarity(out_p12.float().view(-1), exact_ref.float().view(-1), dim=0).item()
        mean_err_p25 = (out_p25.float() - exact_ref.float()).abs().mean().item()
        mean_err_p12 = (out_p12.float() - exact_ref.float()).abs().mean().item()

        raw_bytes = (k.numel() + v.numel()) * 2
        eff_gbps = lambda ms: round((raw_bytes / 1e9) / (ms / 1e3), 1)
        row = {
            "B": B, "H_q": H_q, "H_kv": H_kv, "G": G, "S_kv": S_kv,
            "splits_v3": splits_v3, "splits_reg": splits_reg,
            "ratio_rans": round((ck_ans.raw_bytes + cv_ans.raw_bytes) / (ck_ans.compressed_bytes + cv_ans.compressed_bytes), 4),
            "ratio_bp4": round((ck_bp4.raw_bytes + cv_bp4.raw_bytes) / (ck_bp4.compressed_bytes + cv_bp4.compressed_bytes), 4),
            "ratio_bp3": round((ck_bp3.raw_bytes + cv_bp3.raw_bytes) / (ck_bp3.compressed_bytes + cv_bp3.compressed_bytes), 4),
            "sdpa_ms": round(t_sdpa, 3),
            "uncomp_fa2_v3_ms": round(t_fa2_v3, 3),
            "uncomp_reg_ms": round(t_u_reg, 3),
            "twopass_rans_ms": round(t_tp, 3),
            "old_v3_ws_ms": round(t_old_ws, 3),
            "rans_reg_ms": round(t_rans_reg, 3),
            "bp4_reg_ms": round(t_bp4_reg, 3),
            "bp3_reg_ms": round(t_bp3_reg, 3),
            "prog_bp3_25_ms": round(t_p25, 3),
            "prog_bp3_12_ms": round(t_p12, 3),
            "eff_gbps_uncomp_fa2": eff_gbps(t_fa2_v3),
            "eff_gbps_uncomp_reg": eff_gbps(t_u_reg),
            "eff_gbps_old_v3_ws": eff_gbps(t_old_ws),
            "eff_gbps_rans_reg": eff_gbps(t_rans_reg),
            "eff_gbps_bp4_reg": eff_gbps(t_bp4_reg),
            "eff_gbps_bp3_reg": eff_gbps(t_bp3_reg),
            "eff_gbps_prog25": eff_gbps(t_p25),
            "eff_gbps_prog12": eff_gbps(t_p12),
            "rans_reg_vs_old_ws": round(t_old_ws / t_rans_reg, 2),
            "bp4_vs_uncomp_reg": round(t_u_reg / t_bp4_reg, 3),
            "bp3_vs_uncomp_reg": round(t_u_reg / t_bp3_reg, 3),
            "bp4_vs_uncomp_fa2": round(t_fa2_v3 / t_bp4_reg, 3),
            "bp3_vs_uncomp_fa2": round(t_fa2_v3 / t_bp3_reg, 3),
            "prog25_vs_uncomp_reg": round(t_u_reg / t_p25, 2),
            "prog12_vs_uncomp_reg": round(t_u_reg / t_p12, 2),
            "prog25_cos_sim": round(cos_p25, 5),
            "prog12_cos_sim": round(cos_p12, 5),
            "prog25_mean_abs": round(mean_err_p25, 5),
            "prog12_mean_abs": round(mean_err_p12, 5),
        }
        rows.append(row)
        print(f"\nB={B}, G={G} ({H_q}/{H_kv}), S_kv={S_kv} (splits_reg={splits_reg}, R_bp4={row['ratio_bp4']:.2f}x, R_bp3={row['ratio_bp3']:.2f}x)")
        print(f"  [Uncompressed]  SDPA={t_sdpa:.3f}ms | FA2_v3={t_fa2_v3:.3f}ms ({row['eff_gbps_uncomp_fa2']}GB/s) | DecodeReg={t_u_reg:.3f}ms ({row['eff_gbps_uncomp_reg']}GB/s)")
        print(f"  [Lossless rANS] Old_FA2_WS={t_old_ws:.3f}ms ({row['eff_gbps_old_v3_ws']}GB/s) | TwoPass={t_tp:.3f}ms | Mod1_rANS_Reg={t_rans_reg:.3f}ms ({row['eff_gbps_rans_reg']}GB/s, {row['rans_reg_vs_old_ws']}x vs OldWS)")
        print(f"  [Lossless BP]   Mod2A_BP4_Reg={t_bp4_reg:.3f}ms ({row['eff_gbps_bp4_reg']}GB/s, {row['bp4_vs_uncomp_reg']:.2f}x vs UncompReg) | Mod2B_BP3_Reg={t_bp3_reg:.3f}ms ({row['eff_gbps_bp3_reg']}GB/s, {row['bp3_vs_uncomp_reg']:.2f}x vs UncompReg)")
        print(f"  [Progressive]   Mod3_Top25%={t_p25:.3f}ms ({row['eff_gbps_prog25']}GB/s, {row['prog25_vs_uncomp_reg']}x, cos={cos_p25:.5f}) | Mod3_Top12.5%={t_p12:.3f}ms ({row['eff_gbps_prog12']}GB/s, {row['prog12_vs_uncomp_reg']}x, cos={cos_p12:.5f})")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=str, default="/tmp/zipcake_decode_native_results.json")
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
        "bench_a_codec_shootout": run_codec_shootout(flusher),
        "bench_b_hbm_decode_shootout": run_hbm_decode_shootout(flusher),
    }

    with open(args.json_out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Decode-Native JSON to {args.json_out}")
    print("=== DECODE_NATIVE_JSON_START ===")
    print(json.dumps(results, indent=2))
    print("=== DECODE_NATIVE_JSON_END ===")


if __name__ == "__main__":
    main()

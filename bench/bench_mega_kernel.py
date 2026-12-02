import argparse
import json
from typing import Callable, Dict, List, Optional

import torch
import torch.nn.functional as F

import ans_fa2


class L2Flusher:
    def __init__(self, mb: int = 128):
        self.buf = torch.empty(mb * 1024 * 1024, dtype=torch.uint8, device="cuda")

    def flush(self):
        self.buf.zero_()


def measure_ms(
    fn: Callable[[], torch.Tensor],
    flusher: L2Flusher,
    warmup: int = 10,
    iters: int = 30,
) -> float:
    for _ in range(warmup):
        flusher.flush()
        _ = fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        flusher.flush()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        _ = fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    lo = max(0, len(times) // 5)
    hi = min(len(times), len(times) - lo)
    return sum(times[lo:hi]) / max(1, hi - lo)


def make_zipcake_like_kv(
    B: int,
    H_kv: int,
    S_kv: int,
    D: int = 128,
    sigma: float = 0.35,
    seed: int = 42,
) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((B, H_kv, S_kv, D), device="cuda", dtype=torch.float32, generator=gen) * sigma
    scale = torch.ones((1, H_kv, 1, D), device="cuda", dtype=torch.float32)
    scale[..., ::16] = 4.0
    return (x * scale).to(torch.bfloat16)


def bf16_exponent_entropy(kv: torch.Tensor) -> float:
    u = kv.contiguous().view(-1).view(torch.uint16).to(torch.int32)
    r = ((u << 1) | (u >> 15)) & 0xFFFF
    exp = (r >> 8).to(torch.int64)
    counts = torch.bincount(exp, minlength=256).float()
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(-(probs * torch.log2(probs)).sum().item())


_SDPA_GQA_SUPPORTED: Optional[bool] = None


def _check_sdpa_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    global _SDPA_GQA_SUPPORTED
    if _SDPA_GQA_SUPPORTED is not None:
        return _SDPA_GQA_SUPPORTED
    try:
        _ = F.scaled_dot_product_attention(
            q[:1, :, :1, :], k[:1, :, :1, :], v[:1, :, :1, :], is_causal=False, enable_gqa=True
        )
        _SDPA_GQA_SUPPORTED = True
    except Exception:
        _SDPA_GQA_SUPPORTED = False
    return _SDPA_GQA_SUPPORTED


def sdpa_fn_builder(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool, prefix_cache: bool):
    H_q, H_kv = q.size(1), k.size(1)
    group = H_q // H_kv
    supports_gqa = _check_sdpa_gqa(q, k, v) if group > 1 else False

    if group > 1 and not supports_gqa:
        k_use = k.repeat_interleave(group, dim=1)
        v_use = v.repeat_interleave(group, dim=1)
        gqa_kwargs = {}
    elif group > 1 and supports_gqa:
        k_use = k
        v_use = v
        gqa_kwargs = {"enable_gqa": True}
    else:
        k_use = k
        v_use = v
        gqa_kwargs = {}

    is_c = False if prefix_cache else causal
    return lambda: F.scaled_dot_product_attention(q, k_use, v_use, is_causal=is_c, **gqa_kwargs)


def run_codec_bench_variant(flusher: L2Flusher, title: str, comp_fn, decomp_fn) -> List[Dict]:
    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)
    rows = []
    for S_kv in (4096, 16384, 32768):
        kv = make_zipcake_like_kv(1, 8, S_kv, 128, seed=100 + S_kv)
        ent = bf16_exponent_entropy(kv)
        raw_bytes = kv.numel() * 2
        for prob_bits in (9, 10):
            comp_ms = measure_ms(lambda: comp_fn(kv, prob_bits=prob_bits), flusher, warmup=5, iters=15)
            ckv = comp_fn(kv, prob_bits=prob_bits)
            decomp_out = torch.empty_like(kv)
            decomp_ms = measure_ms(lambda: decomp_fn(ckv, out=decomp_out), flusher, warmup=10, iters=30)

            ratio = ckv.compression_ratio
            comp_gbps = (raw_bytes / 1e9) / (comp_ms / 1e3)
            decomp_gbps = (raw_bytes / 1e9) / (decomp_ms / 1e3)
            row = {
                "S_kv": S_kv,
                "prob_bits": prob_bits,
                "exp_entropy_bits": round(ent, 3),
                "raw_mb": round(raw_bytes / (1024**2), 2),
                "comp_mb": round(ckv.compressed_bytes / (1024**2), 2),
                "ratio": round(ratio, 4),
                "comp_ms": round(comp_ms, 3),
                "decomp_ms": round(decomp_ms, 3),
                "comp_gbps": round(comp_gbps, 2),
                "decomp_gbps": round(decomp_gbps, 2),
            }
            rows.append(row)
            print(
                f"S_kv={S_kv:5d} | ProbBits={prob_bits:2d} | ExpH={ent:.2f}b | "
                f"Ratio={ratio:.3f}x ({ckv.compressed_bytes/1024**2:6.2f}/{raw_bytes/1024**2:6.2f} MiB) | "
                f"Comp={comp_ms:6.3f}ms ({comp_gbps:6.1f} GB/s) | "
                f"Decomp={decomp_ms:6.3f}ms ({decomp_gbps:6.1f} GB/s)"
            )
    return rows


def run_decode_gqa_bench(flusher: L2Flusher) -> List[Dict]:
    print("\n" + "=" * 95)
    print("BENCH 2a: Decode & Speculative Decode — GQA-Packed v3 Regime (D=128, causal=True, ProbBits=10)")
    print("=" * 95)
    rows = []
    configs = [
        # (B, H_q, H_kv, S_q, S_kv)
        (1, 32, 8, 1, 32768),
        (1, 32, 8, 16, 32768),
        (1, 32, 8, 16, 65536),
        (4, 32, 8, 16, 16384),
        (1, 32, 4, 8, 65536),
    ]
    for B, H_q, H_kv, S_q, S_kv in configs:
        G = H_q // H_kv
        q = torch.randn((B, H_q, S_q, 128), device="cuda", dtype=torch.bfloat16)
        k = make_zipcake_like_kv(B, H_kv, S_kv, 128, seed=30 + S_kv + H_kv)
        v = make_zipcake_like_kv(B, H_kv, S_kv, 128, seed=40 + S_kv + H_kv)
        ck3 = ans_fa2.compress_kv_v3(k, prob_bits=10)
        cv3 = ans_fa2.compress_kv_v3(v, prob_bits=10)

        splits = ans_fa2.auto_num_splits_gqa(B, H_kv, S_q, S_kv, G)
        sdpa_call = sdpa_fn_builder(q, k, v, causal=True, prefix_cache=True)

        k_tmp = torch.empty_like(k)
        v_tmp = torch.empty_like(v)
        sdpa_twopass = sdpa_fn_builder(q, k_tmp, v_tmp, causal=True, prefix_cache=True)

        def twopass_v3_fn():
            ans_fa2.decompress_kv_v3(ck3, out=k_tmp)
            ans_fa2.decompress_kv_v3(cv3, out=v_tmp)
            return sdpa_twopass()

        t_sdpa = measure_ms(sdpa_call, flusher)
        t_u3 = measure_ms(lambda: ans_fa2.uncompressed_fa2_gqa_v3(q, k, v, causal=True, num_splits=splits), flusher)
        t_tp = measure_ms(twopass_v3_fn, flusher)
        t_seq3 = measure_ms(lambda: ans_fa2.fused_ans_fa2_v3_seq(q, ck3, cv3, causal=True, num_splits=splits), flusher)
        t_ws3 = measure_ms(lambda: ans_fa2.fused_ans_fa2_v3_ws(q, ck3, cv3, causal=True, num_splits=splits), flusher)

        raw_bytes = ck3.raw_bytes + cv3.raw_bytes
        comp_bytes = ck3.compressed_bytes + cv3.compressed_bytes
        ratio = raw_bytes / comp_bytes
        best_v3 = min(t_seq3, t_ws3)

        row = {
            "B": B,
            "H_q": H_q,
            "H_kv": H_kv,
            "G": G,
            "S_q": S_q,
            "S_kv": S_kv,
            "splits": splits,
            "ratio": round(ratio, 4),
            "sdpa_ms": round(t_sdpa, 3),
            "uncomp_v3_ms": round(t_u3, 3),
            "twopass_v3_ms": round(t_tp, 3),
            "v3_seq_ms": round(t_seq3, 3),
            "v3_ws_ms": round(t_ws3, 3),
            "best_v3_vs_uncomp_v3": round(t_u3 / best_v3, 3),
            "best_v3_vs_twopass": round(t_tp / best_v3, 3),
            "best_v3_vs_sdpa": round(t_sdpa / best_v3, 3),
            "eff_bw_uncomp_v3_gbps": round((raw_bytes / 1e9) / (t_u3 / 1e3), 1),
            "eff_bw_best_v3_gbps": round((raw_bytes / 1e9) / (best_v3 / 1e3), 1),
            "phys_bw_best_v3_gbps": round((comp_bytes / 1e9) / (best_v3 / 1e3), 1),
        }
        rows.append(row)
        print(
            f"B={B}, G={G} ({H_q}/{H_kv}), S_q={S_q:2d}, S_kv={S_kv:5d} (splits={splits:2d}) | "
            f"SDPA*={t_sdpa:6.3f}ms | UncompV3={t_u3:6.3f}ms | 2PassV3={t_tp:6.3f}ms | "
            f"V3_Seq={t_seq3:6.3f}ms | V3_WS={t_ws3:6.3f}ms | "
            f"Best/UncompV3={t_u3/best_v3:.2f}x | Best/2Pass={t_tp/best_v3:.2f}x | "
            f"EffBW={row['eff_bw_best_v3_gbps']:6.1f} GB/s"
        )
    return rows


def run_attention_bench(flusher: L2Flusher) -> Dict[str, List[Dict]]:
    B, H_q, H_kv, D = 1, 32, 8, 128
    G = H_q // H_kv

    print("\n" + "=" * 95)
    print("BENCH 2b: Prefix-Cache Hit (v1/v2 vs v3, B=1, H_q=32, H_kv=8, D=128, causal=True, ProbBits=10)")
    print("=" * 95)
    prefix_rows = []
    for S_q, S_kv in [
        (64, 4096),
        (64, 16384),
        (64, 32768),
        (64, 65536),
        (128, 32768),
        (256, 32768),
    ]:
        q = torch.randn((B, H_q, S_q, D), device="cuda", dtype=torch.bfloat16)
        k = make_zipcake_like_kv(B, H_kv, S_kv, D, seed=10 + S_kv)
        v = make_zipcake_like_kv(B, H_kv, S_kv, D, seed=20 + S_kv)
        ck1 = ans_fa2.compress_kv(k, prob_bits=10)
        cv1 = ans_fa2.compress_kv(v, prob_bits=10)
        ck3 = ans_fa2.compress_kv_v3(k, prob_bits=10)
        cv3 = ans_fa2.compress_kv_v3(v, prob_bits=10)

        splits12 = ans_fa2.auto_num_splits(B, H_q, S_q, S_kv, causal=True)
        splits3 = ans_fa2.auto_num_splits_gqa(B, H_kv, S_q, S_kv, G)
        sdpa_call = sdpa_fn_builder(q, k, v, causal=True, prefix_cache=True)

        k_tmp = torch.empty_like(k)
        v_tmp = torch.empty_like(v)
        sdpa_twopass = sdpa_fn_builder(q, k_tmp, v_tmp, causal=True, prefix_cache=True)

        def twopass_v3_fn():
            ans_fa2.decompress_kv_v3(ck3, out=k_tmp)
            ans_fa2.decompress_kv_v3(cv3, out=v_tmp)
            return sdpa_twopass()

        t_sdpa = measure_ms(sdpa_call, flusher)
        t_u1 = measure_ms(lambda: ans_fa2.uncompressed_fa2(q, k, v, causal=True, num_splits=splits12), flusher)
        t_u3 = measure_ms(lambda: ans_fa2.uncompressed_fa2_gqa_v3(q, k, v, causal=True, num_splits=splits3), flusher)
        t_tp = measure_ms(twopass_v3_fn, flusher)
        t_seq1 = measure_ms(lambda: ans_fa2.fused_ans_fa2_seq(q, ck1, cv1, causal=True, num_splits=splits12), flusher)
        t_ws2 = measure_ms(lambda: ans_fa2.fused_ans_fa2_ws(q, ck1, cv1, causal=True, num_splits=splits12), flusher)
        t_seq3 = measure_ms(lambda: ans_fa2.fused_ans_fa2_v3_seq(q, ck3, cv3, causal=True, num_splits=splits3), flusher)
        t_ws3 = measure_ms(lambda: ans_fa2.fused_ans_fa2_v3_ws(q, ck3, cv3, causal=True, num_splits=splits3), flusher)

        raw_kv_bytes = ck3.raw_bytes + cv3.raw_bytes
        comp_kv_bytes = ck3.compressed_bytes + cv3.compressed_bytes
        ratio = raw_kv_bytes / comp_kv_bytes
        best_v3 = min(t_seq3, t_ws3)

        row = {
            "S_q": S_q,
            "S_kv": S_kv,
            "splits12": splits12,
            "splits3": splits3,
            "ratio_v3": round(ratio, 4),
            "sdpa_ms": round(t_sdpa, 3),
            "uncomp_v1_ms": round(t_u1, 3),
            "uncomp_v3_ms": round(t_u3, 3),
            "twopass_v3_ms": round(t_tp, 3),
            "v1_seq_ms": round(t_seq1, 3),
            "v2_ws_ms": round(t_ws2, 3),
            "v3_seq_ms": round(t_seq3, 3),
            "v3_ws_ms": round(t_ws3, 3),
            "v3_vs_v2": round(t_ws2 / best_v3, 2),
            "v3_vs_uncomp_v3": round(t_u3 / best_v3, 3),
            "v3_vs_twopass": round(t_tp / best_v3, 3),
            "eff_bw_best_v3_gbps": round((raw_kv_bytes / 1e9) / (best_v3 / 1e3), 1),
        }
        prefix_rows.append(row)
        print(
            f"S_q={S_q:3d}, S_kv={S_kv:5d} | SDPA*={t_sdpa:5.3f} | U_v1={t_u1:5.3f} | U_v3={t_u3:5.3f} | "
            f"2P={t_tp:5.3f} | v1={t_seq1:6.3f} | v2={t_ws2:6.3f} | "
            f"v3_Seq={t_seq3:5.3f} | v3_WS={t_ws3:5.3f} | "
            f"v2->v3={t_ws2/best_v3:.2f}x | v3/U_v3={t_u3/best_v3:.2f}x"
        )

    print("\n" + "=" * 95)
    print("BENCH 3: Full Prefill (v1/v2 vs v3, B=1, H_q=32, H_kv=8, S_q=S_kv, D=128, causal=True)")
    print("=" * 95)
    prefill_rows = []
    for S in (1024, 2048, 4096, 8192):
        q = torch.randn((B, H_q, S, D), device="cuda", dtype=torch.bfloat16)
        k = make_zipcake_like_kv(B, H_kv, S, D, seed=100 + S)
        v = make_zipcake_like_kv(B, H_kv, S, D, seed=200 + S)
        ck1 = ans_fa2.compress_kv(k, prob_bits=10)
        cv1 = ans_fa2.compress_kv(v, prob_bits=10)
        ck3 = ans_fa2.compress_kv_v3(k, prob_bits=10)
        cv3 = ans_fa2.compress_kv_v3(v, prob_bits=10)

        splits12 = ans_fa2.auto_num_splits(B, H_q, S, S, causal=True)
        splits3 = ans_fa2.auto_num_splits_gqa(B, H_kv, S, S, G)
        sdpa_call = sdpa_fn_builder(q, k, v, causal=True, prefix_cache=False)

        k_tmp = torch.empty_like(k)
        v_tmp = torch.empty_like(v)
        sdpa_twopass = sdpa_fn_builder(q, k_tmp, v_tmp, causal=True, prefix_cache=False)

        def twopass_v3_fn():
            ans_fa2.decompress_kv_v3(ck3, out=k_tmp)
            ans_fa2.decompress_kv_v3(cv3, out=v_tmp)
            return sdpa_twopass()

        t_sdpa = measure_ms(sdpa_call, flusher, warmup=5, iters=20)
        t_u1 = measure_ms(lambda: ans_fa2.uncompressed_fa2(q, k, v, causal=True, num_splits=splits12), flusher, warmup=5, iters=20)
        t_u3 = measure_ms(lambda: ans_fa2.uncompressed_fa2_gqa_v3(q, k, v, causal=True, num_splits=splits3), flusher, warmup=5, iters=20)
        t_tp = measure_ms(twopass_v3_fn, flusher, warmup=5, iters=20)
        t_seq1 = measure_ms(lambda: ans_fa2.fused_ans_fa2_seq(q, ck1, cv1, causal=True, num_splits=splits12), flusher, warmup=5, iters=20)
        t_ws2 = measure_ms(lambda: ans_fa2.fused_ans_fa2_ws(q, ck1, cv1, causal=True, num_splits=splits12), flusher, warmup=5, iters=20)
        t_seq3 = measure_ms(lambda: ans_fa2.fused_ans_fa2_v3_seq(q, ck3, cv3, causal=True, num_splits=splits3), flusher, warmup=5, iters=20)
        t_ws3 = measure_ms(lambda: ans_fa2.fused_ans_fa2_v3_ws(q, ck3, cv3, causal=True, num_splits=splits3), flusher, warmup=5, iters=20)

        flops = 2.0 * B * H_q * S * S * D
        best_v3 = min(t_seq3, t_ws3)
        row = {
            "S": S,
            "splits12": splits12,
            "splits3": splits3,
            "sdpa_ms": round(t_sdpa, 3),
            "uncomp_v1_ms": round(t_u1, 3),
            "uncomp_v3_ms": round(t_u3, 3),
            "twopass_v3_ms": round(t_tp, 3),
            "v1_seq_ms": round(t_seq1, 3),
            "v2_ws_ms": round(t_ws2, 3),
            "v3_seq_ms": round(t_seq3, 3),
            "v3_ws_ms": round(t_ws3, 3),
            "v3_vs_v2": round(t_ws2 / best_v3, 2),
            "tflops_sdpa": round((flops / 1e12) / (t_sdpa / 1e3), 1),
            "tflops_uncomp_v3": round((flops / 1e12) / (t_u3 / 1e3), 1),
            "tflops_best_v3": round((flops / 1e12) / (best_v3 / 1e3), 1),
        }
        prefill_rows.append(row)
        print(
            f"S={S:4d} | SDPA={t_sdpa:5.3f}({row['tflops_sdpa']:5.1f}T) | U_v3={t_u3:5.3f}({row['tflops_uncomp_v3']:5.1f}T) | "
            f"2P={t_tp:5.3f} | v1={t_seq1:6.3f} | v2={t_ws2:6.3f} | "
            f"v3_Seq={t_seq3:5.3f} | v3_WS={t_ws3:5.3f} ({row['tflops_best_v3']:5.1f}T) | "
            f"v2->v3={t_ws2/best_v3:.2f}x"
        )

    return {"prefix_cache": prefix_rows, "full_prefill": prefill_rows}


def run_ablation_and_memory(flusher: L2Flusher) -> Dict:
    B, H_q, H_kv, D = 1, 32, 8, 128
    G = H_q // H_kv

    print("\n" + "=" * 95)
    print("BENCH 4: ProbBits=9 vs ProbBits=10 Ablation (v3 Seq & v3 WS)")
    print("=" * 95)
    ablation_rows = []
    for S_q, S_kv in [(16, 32768), (64, 32768), (4096, 4096)]:
        q = torch.randn((B, H_q, S_q, D), device="cuda", dtype=torch.bfloat16)
        k = make_zipcake_like_kv(B, H_kv, S_kv, D, seed=777)
        v = make_zipcake_like_kv(B, H_kv, S_kv, D, seed=778)
        splits = ans_fa2.auto_num_splits_gqa(B, H_kv, S_q, S_kv, G)
        for pb in (9, 10):
            ck = ans_fa2.compress_kv_v3(k, prob_bits=pb)
            cv = ans_fa2.compress_kv_v3(v, prob_bits=pb)
            ratio = (ck.raw_bytes + cv.raw_bytes) / (ck.compressed_bytes + cv.compressed_bytes)
            t_seq = measure_ms(lambda: ans_fa2.fused_ans_fa2_v3_seq(q, ck, cv, causal=True, num_splits=splits), flusher)
            t_ws = measure_ms(lambda: ans_fa2.fused_ans_fa2_v3_ws(q, ck, cv, causal=True, num_splits=splits), flusher)
            row = {
                "S_q": S_q,
                "S_kv": S_kv,
                "prob_bits": pb,
                "ratio": round(ratio, 4),
                "v3_seq_ms": round(t_seq, 3),
                "v3_ws_ms": round(t_ws, 3),
            }
            ablation_rows.append(row)
            print(
                f"S_q={S_q:4d}, S_kv={S_kv:5d} | ProbBits={pb:2d} | Ratio={ratio:.3f}x | "
                f"v3_Seq={t_seq:6.3f}ms | v3_WS={t_ws:6.3f}ms"
            )

    print("\n" + "=" * 95)
    print("BENCH 5: Peak HBM Memory Comparison (B=1, H_q=32, H_kv=8, S_q=16, S_kv=65536)")
    print("=" * 95)
    S_q, S_kv = 16, 65536
    q = torch.randn((B, H_q, S_q, D), device="cuda", dtype=torch.bfloat16)
    k = make_zipcake_like_kv(B, H_kv, S_kv, D, seed=888)
    v = make_zipcake_like_kv(B, H_kv, S_kv, D, seed=889)
    ck = ans_fa2.compress_kv_v3(k, prob_bits=10)
    cv = ans_fa2.compress_kv_v3(v, prob_bits=10)
    splits = ans_fa2.auto_num_splits_gqa(B, H_kv, S_q, S_kv, G)

    raw_kv_mb = (ck.raw_bytes + cv.raw_bytes) / (1024**2)
    comp_kv_mb = (ck.compressed_bytes + cv.compressed_bytes) / (1024**2)

    del k, v
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_comp = torch.cuda.memory_allocated()
    _ = ans_fa2.fused_ans_fa2_v3_ws(q, ck, cv, causal=True, num_splits=splits)
    torch.cuda.synchronize()
    fused_peak_extra_mb = (torch.cuda.max_memory_allocated() - base_comp) / (1024**2)

    torch.cuda.reset_peak_memory_stats()
    _ = ans_fa2.decompress_kv_v3(ck)
    _ = ans_fa2.decompress_kv_v3(cv)
    torch.cuda.synchronize()
    twopass_temp_mb = (torch.cuda.max_memory_allocated() - base_comp) / (1024**2)

    mem_info = {
        "raw_kv_mb": round(raw_kv_mb, 2),
        "comp_kv_v3_mb": round(comp_kv_mb, 2),
        "fused_v3_ws_extra_mb": round(fused_peak_extra_mb, 2),
        "fused_v3_ws_total_mb": round(comp_kv_mb + fused_peak_extra_mb, 2),
        "twopass_v3_peak_mb": round(comp_kv_mb + twopass_temp_mb, 2),
    }
    print(
        f"Raw KV: {raw_kv_mb:.2f} MiB | Compressed KV v3: {comp_kv_mb:.2f} MiB | "
        f"Fused v3 WS Extra: {fused_peak_extra_mb:.2f} MiB (Total={comp_kv_mb + fused_peak_extra_mb:.2f} MiB) | "
        f"Two-Pass v3 Peak: {comp_kv_mb + twopass_temp_mb:.2f} MiB"
    )
    return {"ablation": ablation_rows, "memory": mem_info}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    cc = torch.cuda.get_device_capability(0)
    vram_gb = props.total_memory / (1024 ** 3)
    print(
        f"Device: {props.name} (CC {cc[0]}.{cc[1]}, SMs={props.multi_processor_count}, "
        f"VRAM={vram_gb:.2f} GiB), torch={torch.__version__}, cuda={torch.version.cuda}"
    )
    flusher = L2Flusher(mb=128)

    results = {
        "device_name": props.name,
        "compute_capability": f"{cc[0]}.{cc[1]}",
        "sm_count": int(props.multi_processor_count),
        "vram_gb": round(vram_gb, 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "codec_v1": run_codec_bench_variant(
            flusher, "BENCH 1a: Standalone Tile-Aligned BF16 rANS Codec v1 (ILP=1, B=1, H_kv=8, D=128)",
            ans_fa2.compress_kv, ans_fa2.decompress_kv,
        ),
        "codec_v3": run_codec_bench_variant(
            flusher, "BENCH 1b: Standalone Tile-Aligned BF16 rANS Codec v3 (ILP=2 SMEM, B=1, H_kv=8, D=128)",
            ans_fa2.compress_kv_v3, ans_fa2.decompress_kv_v3,
        ),
        "decode_gqa": run_decode_gqa_bench(flusher),
    }
    results.update(run_attention_bench(flusher))
    results.update(run_ablation_and_memory(flusher))

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved benchmark JSON to {args.json_out}")

    print("\n=== JSON_SUMMARY_START ===")
    print(json.dumps(results, indent=2))
    print("=== JSON_SUMMARY_END ===")


if __name__ == "__main__":
    main()

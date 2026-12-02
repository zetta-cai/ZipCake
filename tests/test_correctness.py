import math
import torch
import torch.nn.functional as F

import ans_fa2


def fp32_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
) -> torch.Tensor:
    B, H_q, S_q, D = q.shape
    H_kv = k.shape[1]
    S_kv = k.shape[2]
    group = H_q // H_kv
    k_exp = k.repeat_interleave(group, dim=1) if group > 1 else k
    v_exp = v.repeat_interleave(group, dim=1) if group > 1 else v

    qf = q.float()
    kf = k_exp.float()
    vf = v_exp.float()

    scores = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(D)
    if causal:
        q_pos = (S_kv - S_q) + torch.arange(S_q, device=q.device).unsqueeze(1)
        kv_pos = torch.arange(S_kv, device=q.device).unsqueeze(0)
        mask = kv_pos > q_pos
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    out = torch.matmul(probs, vf)
    return out.to(torch.bfloat16)


def make_kv_realistic(B: int, H_kv: int, S_kv: int, D: int = 128, seed: int = 42) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    base = torch.randn((B, H_kv, S_kv, D), device="cuda", dtype=torch.float32, generator=gen) * 0.35
    ch_scale = torch.ones((1, H_kv, 1, D), device="cuda", dtype=torch.float32)
    ch_scale[..., ::16] = 6.0
    return (base * ch_scale).to(torch.bfloat16)


def run_codec_bit_exact(compress_fn, decompress_fn, label: str):
    print(f"[{label}] Codec bit-exactness...")
    for prob_bits in (9, 10):
        x_zero = torch.zeros((2, 4, 130, 128), device="cuda", dtype=torch.bfloat16)
        cx = compress_fn(x_zero, prob_bits=prob_bits)
        rx = decompress_fn(cx)
        assert torch.equal(x_zero.view(torch.uint16), rx.view(torch.uint16)), f"{label} zero failed p={prob_bits}"

        x_const = torch.full((1, 2, 65, 128), 3.25, device="cuda", dtype=torch.bfloat16)
        cx = compress_fn(x_const, prob_bits=prob_bits)
        rx = decompress_fn(cx)
        assert torch.equal(x_const.view(torch.uint16), rx.view(torch.uint16)), f"{label} const failed p={prob_bits}"

        x_edge = make_kv_realistic(2, 4, 195, 128, seed=100 + prob_bits)
        u = x_edge.view(torch.uint16)
        u[:, :, 0, 0] = 0x0000
        u[:, :, 0, 1] = 0x8000
        u[:, :, 1, 2] = 0x0001
        u[:, :, 1, 3] = 0x8001
        u[:, :, 2, 4] = 0x7F7F
        u[:, :, 2, 5] = 0xFF7F
        cx = compress_fn(x_edge, prob_bits=prob_bits)
        rx = decompress_fn(cx)
        assert torch.equal(u, rx.view(torch.uint16)), f"{label} edge patterns failed p={prob_bits}"

        # Also test adversarial high-entropy random uint16 (> 1024 words fallback path!)
        x_rand = torch.randint(0, 65536, (1, 2, 130, 128), device="cuda", dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
        cx = compress_fn(x_rand, prob_bits=prob_bits)
        rx = decompress_fn(cx)
        assert torch.equal(x_rand.view(torch.uint16), rx.view(torch.uint16)), f"{label} high-entropy fallback failed p={prob_bits}"

        for s in (1, 17, 63, 64, 65):
            xs = make_kv_realistic(1, 2, s, 128, seed=s)
            cxs = compress_fn(xs, prob_bits=prob_bits)
            rxs = decompress_fn(cxs)
            assert torch.equal(xs.view(torch.uint16), rxs.view(torch.uint16)), f"{label} S={s} failed p={prob_bits}"

    print(f"  -> PASS: all {label} bit-exact codec tests passed!")


def check_close(name: str, out: torch.Tensor, ref: torch.Tensor, max_tol: float = 2e-2, mean_tol: float = 1.5e-3):
    assert not torch.isnan(out).any(), f"{name}: output contains NaN!"
    assert not torch.isinf(out).any(), f"{name}: output contains Inf!"
    diff = (out.float() - ref.float()).abs()
    max_err = diff.max().item()
    mean_err = diff.mean().item()
    print(f"    {name:24s}: max_abs={max_err:.6f}, mean_abs={mean_err:.6f}")
    assert max_err < max_tol, f"{name} max_err={max_err} >= {max_tol}"
    assert mean_err < mean_tol, f"{name} mean_err={mean_err} >= {mean_tol}"


def test_v12_attention_correctness():
    print("[Test 2] Attention correctness (v1/v2) vs FP32 reference...")
    cases = [
        (1, 4, 4, 64, 64, False, [1], 10),
        (1, 4, 4, 64, 64, True, [1], 10),
        (2, 8, 2, 37, 195, False, [1, 4], 10),
        (2, 8, 2, 37, 195, True, [1, 4], 10),
        (1, 8, 2, 130, 260, True, [1, 4, 8], 9),
        (1, 32, 8, 64, 512, True, [1, 4, 8], 10),
        (1, 32, 8, 256, 256, True, [1, 2], 10),
        (1, 4, 2, 64, 128, True, [8], 10),
    ]

    for idx, (B, H_q, H_kv, S_q, S_kv, causal, splits_list, prob_bits) in enumerate(cases):
        gen = torch.Generator(device="cuda").manual_seed(1000 + idx)
        q = (torch.randn((B, H_q, S_q, 128), device="cuda", dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
        k = make_kv_realistic(B, H_kv, S_kv, 128, seed=2000 + idx)
        v = make_kv_realistic(B, H_kv, S_kv, 128, seed=3000 + idx)

        ck = ans_fa2.compress_kv(k, prob_bits=prob_bits)
        cv = ans_fa2.compress_kv(v, prob_bits=prob_bits)
        ref = fp32_attention_ref(q, k, v, causal=causal)

        for splits in splits_list:
            print(
                f"  v1/v2 Case {idx}: B={B}, H_q={H_q}, H_kv={H_kv}, S_q={S_q}, S_kv={S_kv}, "
                f"causal={causal}, splits={splits}, p={prob_bits}"
            )
            out_uncomp = ans_fa2.uncompressed_fa2(q, k, v, causal=causal, num_splits=splits)
            out_seq = ans_fa2.fused_ans_fa2_seq(q, ck, cv, causal=causal, num_splits=splits)
            out_ws = ans_fa2.fused_ans_fa2_ws(q, ck, cv, causal=causal, num_splits=splits)
            out_ws_repeat = ans_fa2.fused_ans_fa2_ws(q, ck, cv, causal=causal, num_splits=splits)

            check_close("uncompressed_fa2", out_uncomp, ref)
            check_close("fused_ans_fa2_seq", out_seq, ref)
            check_close("fused_ans_fa2_ws", out_ws, ref)

            assert torch.equal(out_ws.view(torch.uint16), out_ws_repeat.view(torch.uint16))
            assert (out_seq.float() - out_uncomp.float()).abs().max().item() < 5e-3
            assert (out_ws.float() - out_seq.float()).abs().max().item() < 5e-3

    print("  -> PASS: all v1/v2 attention correctness tests passed!")


def test_v3_gqa_attention_correctness():
    print("[Test 4] Attention correctness (v3 GQA-Packed + ILP=2) vs FP32 reference...")
    cases = [
        # G=1 (MHA), G=4 (Qwen3/Llama70B), G=8 (Llama8B), decode S_q=1, spec-decode S_q=7,16, prefill
        (1, 4, 4, 64, 195, False, [1, 4], 10),
        (1, 4, 4, 64, 195, True, [1, 4], 10),
        (1, 32, 8, 1, 512, True, [1, 4, 16], 10),
        (1, 32, 8, 7, 195, True, [1, 4], 10),
        (2, 32, 8, 16, 512, True, [1, 4], 9),
        (1, 32, 4, 1, 512, True, [1, 16], 10),
        (1, 32, 4, 8, 260, True, [1, 4], 10),
        (1, 8, 4, 37, 195, False, [1, 4], 10),
        (1, 32, 8, 130, 260, True, [1, 4], 9),
        # Edge case where num_splits > num_tiles
        (1, 8, 2, 16, 128, True, [8], 10),
    ]

    for idx, (B, H_q, H_kv, S_q, S_kv, causal, splits_list, prob_bits) in enumerate(cases):
        gen = torch.Generator(device="cuda").manual_seed(5000 + idx)
        q = (torch.randn((B, H_q, S_q, 128), device="cuda", dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
        k = make_kv_realistic(B, H_kv, S_kv, 128, seed=6000 + idx)
        v = make_kv_realistic(B, H_kv, S_kv, 128, seed=7000 + idx)

        ck3 = ans_fa2.compress_kv_v3(k, prob_bits=prob_bits)
        cv3 = ans_fa2.compress_kv_v3(v, prob_bits=prob_bits)
        ref = fp32_attention_ref(q, k, v, causal=causal)

        for splits in splits_list:
            print(
                f"  v3 Case {idx}: B={B}, H_q={H_q}, H_kv={H_kv} (G={H_q//H_kv}), S_q={S_q}, S_kv={S_kv}, "
                f"causal={causal}, splits={splits}, p={prob_bits}"
            )
            out_u3 = ans_fa2.uncompressed_fa2_gqa_v3(q, k, v, causal=causal, num_splits=splits)
            out_seq3 = ans_fa2.fused_ans_fa2_v3_seq(q, ck3, cv3, causal=causal, num_splits=splits)
            out_ws3 = ans_fa2.fused_ans_fa2_v3_ws(q, ck3, cv3, causal=causal, num_splits=splits)
            out_ws3_rep = ans_fa2.fused_ans_fa2_v3_ws(q, ck3, cv3, causal=causal, num_splits=splits)

            check_close("uncompressed_fa2_gqa_v3", out_u3, ref)
            check_close("fused_ans_fa2_v3_seq", out_seq3, ref)
            check_close("fused_ans_fa2_v3_ws", out_ws3, ref)

            assert torch.equal(out_ws3.view(torch.uint16), out_ws3_rep.view(torch.uint16)), (
                "fused_ans_fa2_v3_ws is non-deterministic!"
            )
            assert (out_seq3.float() - out_u3.float()).abs().max().item() < 5e-3
            assert (out_ws3.float() - out_seq3.float()).abs().max().item() < 5e-3

    # Cross-check full prefill S_q == S_kv against PyTorch SDPA
    q = torch.randn((1, 8, 512, 128), device="cuda", dtype=torch.bfloat16)
    k = make_kv_realistic(1, 2, 512, 128, seed=999)
    v = make_kv_realistic(1, 2, 512, 128, seed=998)
    ck3 = ans_fa2.compress_kv_v3(k, prob_bits=10)
    cv3 = ans_fa2.compress_kv_v3(v, prob_bits=10)
    out_ws3 = ans_fa2.fused_ans_fa2_v3_ws(q, ck3, cv3, causal=True, num_splits=1)
    k_rep = k.repeat_interleave(4, dim=1)
    v_rep = v.repeat_interleave(4, dim=1)
    out_sdpa = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
    print("  v3 SDPA cross-check: S_q=S_kv=512, GQA 8/2, causal=True")
    check_close("fused_v3_ws vs SDPA", out_ws3, out_sdpa)

    print("  -> PASS: all v3 GQA attention correctness tests passed!")


if __name__ == "__main__":
    run_codec_bit_exact(ans_fa2.compress_kv, ans_fa2.decompress_kv, "Test 1 (ILP=1)")
    test_v12_attention_correctness()
    run_codec_bit_exact(ans_fa2.compress_kv_v3, ans_fa2.decompress_kv_v3, "Test 3 (ILP=2 v3)")
    test_v3_gqa_attention_correctness()
    print("ALL TESTS PASSED!")

import math
import torch
import torch.nn.functional as F

import ans_fa2
from test_correctness import fp32_attention_ref, make_kv_realistic, check_close


def make_heavy_outlier_kv(B: int, H_kv: int, S_kv: int, D: int = 128, seed: int = 77) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((B, H_kv, S_kv, D), device="cuda", dtype=torch.float32, generator=gen) * 0.25
    scale = torch.ones((1, H_kv, 1, D), device="cuda", dtype=torch.float32)
    scale[..., ::8] = 8.0
    return (x * scale).to(torch.bfloat16)


def test_bp4_bp3_bit_exactness():
    print("[DecodeNative Test 1] BitPack-4b & BitPack-3b codec bit-exactness...")
    x_zero = torch.zeros((2, 4, 130, 128), device="cuda", dtype=torch.bfloat16)
    x_const = torch.full((1, 2, 65, 128), -3.25, device="cuda", dtype=torch.bfloat16)

    x_edge = make_kv_realistic(2, 4, 195, 128, seed=123)
    u = x_edge.view(torch.uint16)
    u[:, :, 0, 0] = 0x0000
    u[:, :, 0, 1] = 0x8000
    u[:, :, 1, 2] = 0x0001
    u[:, :, 1, 3] = 0x8001
    u[:, :, 2, 4] = 0x7F7F
    u[:, :, 2, 5] = 0xFF7F
    u[:, :, 3, 6] = 0x7FC0

    x_freak = make_kv_realistic(1, 4, 256, 128, seed=456)
    x_freak[:, :, 0, ::4] = 1e30
    x_freak[:, :, 17, 1::8] = -1e25

    x_rand = (
        torch.randint(0, 65536, (1, 2, 130, 128), device="cuda", dtype=torch.int32)
        .to(torch.uint16)
        .view(torch.bfloat16)
    )
    x_heavy = make_heavy_outlier_kv(1, 8, 512, 128, seed=789)

    cases = [
        ("zero", x_zero),
        ("const", x_const),
        ("edge", x_edge),
        ("freak_1e30", x_freak),
        ("rand", x_rand),
        ("heavy_outlier", x_heavy),
    ]
    for s in (1, 17, 63, 64, 65, 195):
        cases.append((f"S={s}", make_kv_realistic(1, 2, s, 128, seed=s)))

    for name, x in cases:
        c4 = ans_fa2.compress_bp4(x)
        d4 = ans_fa2.decompress_bp4(c4)
        assert torch.equal(x.view(torch.uint16), d4.view(torch.uint16)), f"BP4 roundtrip failed on {name}"

        c3 = ans_fa2.compress_bp3(x)
        d3 = ans_fa2.decompress_bp3(c3)
        assert torch.equal(x.view(torch.uint16), d3.view(torch.uint16)), f"BP3 roundtrip failed on {name}"

    print("  -> PASS: all BitPack-4b & BitPack-3b codecs are 100% bit-exact!")


def test_decode_native_exact_attention():
    print("[DecodeNative Test 2] Decode-Native exact attention (UncompReg, rANS-Reg, BP4-Reg, BP3-Reg)...")
    cases = [
        # (B, H_q, H_kv, S_kv, splits_list, prob_bits)
        (1, 4, 4, 64, [1, 4], 10),         # G=1, also splits=4 > num_tiles=1 edge case!
        (2, 8, 4, 195, [1, 4], 10),        # G=2, non-64 S_kv
        (1, 32, 8, 512, [1, 4, 16], 9),    # G=4, p=9
        (1, 32, 8, 4096, [1, 16, 64], 10), # G=4, p=10, splits=64
        (1, 32, 4, 512, [1, 16], 10),      # G=8
        (2, 32, 4, 1024, [1, 8], 10),      # G=8, B=2
    ]
    for idx, (B, H_q, H_kv, S_kv, splits_list, prob_bits) in enumerate(cases):
        gen = torch.Generator(device="cuda").manual_seed(8000 + idx)
        q = (torch.randn((B, H_q, 1, 128), device="cuda", dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
        k = make_kv_realistic(B, H_kv, S_kv, 128, seed=8100 + idx)
        v = make_kv_realistic(B, H_kv, S_kv, 128, seed=8200 + idx)

        ck_ans = ans_fa2.compress_kv_v3_fast(k, prob_bits=prob_bits)
        cv_ans = ans_fa2.compress_kv_v3_fast(v, prob_bits=prob_bits)
        ck_bp4 = ans_fa2.compress_bp4(k)
        cv_bp4 = ans_fa2.compress_bp4(v)
        ck_bp3 = ans_fa2.compress_bp3(k)
        cv_bp3 = ans_fa2.compress_bp3(v)

        ref = fp32_attention_ref(q, k, v, causal=True)

        for splits in splits_list:
            print(
                f"  DecodeReg Case {idx}: B={B}, H_q={H_q}, H_kv={H_kv} (G={H_q//H_kv}), "
                f"S_kv={S_kv}, splits={splits}, p={prob_bits}"
            )
            out_ur = ans_fa2.uncompressed_decode_reg(q, k, v, num_splits=splits)
            out_rr = ans_fa2.fused_rans_decode_reg(q, ck_ans, cv_ans, num_splits=splits)
            out_4r = ans_fa2.fused_bp4_decode_reg(q, ck_bp4, cv_bp4, num_splits=splits)
            out_3r = ans_fa2.fused_bp3_decode_reg(q, ck_bp3, cv_bp3, num_splits=splits)

            check_close("uncomp_decode_reg", out_ur, ref)
            check_close("fused_rans_decode_reg", out_rr, ref)
            check_close("fused_bp4_decode_reg", out_4r, ref)
            check_close("fused_bp3_decode_reg", out_3r, ref)

            assert (out_rr.float() - out_ur.float()).abs().max().item() < 5e-3
            assert (out_4r.float() - out_ur.float()).abs().max().item() < 5e-3
            assert (out_3r.float() - out_ur.float()).abs().max().item() < 5e-3

    print("  -> PASS: all 4 Decode-Native exact attention kernels match FP32 ref!")


def test_progressive_bp3():
    print("[DecodeNative Test 3] Progressive Two-Stage Attention (Mod 3) correctness & fidelity...")
    B, H_q, H_kv, S_kv = 1, 32, 8, 4096
    gen = torch.Generator(device="cuda").manual_seed(9001)
    q = (torch.randn((B, H_q, 1, 128), device="cuda", dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
    k = make_kv_realistic(B, H_kv, S_kv, 128, seed=9002)
    v = make_kv_realistic(B, H_kv, S_kv, 128, seed=9003)

    # Inject salient tokens aligned with Q in selected pages to reflect realistic peaked softmax (~12.5 logit)
    k_peaked = k.clone()
    salient_pages = [3, 12, 27, 41, 55]
    q_mean = q.float().view(B, H_kv, H_q // H_kv, 128).mean(dim=2, keepdim=True)  # [B, H_kv, 1, 128]
    q_mean_sq = (q_mean * q_mean).sum(dim=-1, keepdim=True).clamp(min=1e-6)
    k_sal = (q_mean * (12.5 * math.sqrt(128.0) / q_mean_sq)).to(torch.bfloat16)
    for p in salient_pages:
        t = p * 64 + 17
        k_peaked[:, :, t : t + 4, :] = k_sal

    ck_bp3 = ans_fa2.compress_bp3(k_peaked)
    cv_bp3 = ans_fa2.compress_bp3(v)

    exact = ans_fa2.fused_bp3_decode_reg(q, ck_bp3, cv_bp3, num_splits=32)

    # Verify topk_ratio=1.0 (and explicit all-tile selection) matches exact lossless output
    num_tiles = (S_kv + 63) // 64
    all_tiles = torch.arange(num_tiles, device="cuda", dtype=torch.int32).view(1, 1, num_tiles).expand(B, H_kv, num_tiles).contiguous()
    out_all_sel = ans_fa2.fused_bp3_decode_reg(q, ck_bp3, cv_bp3, selected_tiles=all_tiles, num_splits=32)
    assert (out_all_sel.float() - exact.float()).abs().max().item() < 5e-3, "100% tile selection mismatch"

    # Verify topk_ratio=0.25 on peaked attention achieves high fidelity (>0.99 cosine sim) vs both exact and oracle
    scores = ans_fa2.score_bp3_pages(q, ck_bp3)
    k_sel = max(1, int(round(num_tiles * 0.25)))
    _, top_idx = torch.topk(scores, k=k_sel, dim=-1, sorted=False)

    qf = q.float().view(B, H_kv, H_q // H_kv, 128)
    kf = k_peaked.float().view(B, H_kv, num_tiles, 64, 128)
    exact_page_scores = (torch.einsum("bhgd,bhtnd->bhgtn", qf, kf) / math.sqrt(128.0)).amax(dim=(2, 4))
    _, oracle_idx = torch.topk(exact_page_scores, k=k_sel, dim=-1, sorted=False)
    out_oracle = ans_fa2.fused_bp3_decode_reg(
        q, ck_bp3, cv_bp3, selected_tiles=oracle_idx.to(torch.int32).contiguous()
    )

    # Check recall of salient pages
    sel_set = set(top_idx[0, 0].tolist())
    hit = sum(1 for p in salient_pages if p in sel_set)

    out_p25 = ans_fa2.progressive_bp3_decode_reg(q, ck_bp3, cv_bp3, topk_ratio=0.25)
    cos = F.cosine_similarity(out_p25.float().view(-1), exact.float().view(-1), dim=0).item()
    oracle_cos = F.cosine_similarity(out_oracle.float().view(-1), exact.float().view(-1), dim=0).item()
    prog_vs_oracle_cos = F.cosine_similarity(out_p25.float().view(-1), out_oracle.float().view(-1), dim=0).item()
    max_err = (out_p25.float() - exact.float()).abs().max().item()
    mean_err = (out_p25.float() - exact.float()).abs().mean().item()
    print(
        f"  Progressive topk=25% (salient hit={hit}/{len(salient_pages)} head0): "
        f"cos={cos:.6f}, oracle_cos={oracle_cos:.6f}, prog_vs_oracle_cos={prog_vs_oracle_cos:.6f}, "
        f"max_abs={max_err:.5f}, mean_abs={mean_err:.5f}"
    )
    assert hit == len(salient_pages), f"Expected all {len(salient_pages)} salient pages recalled, got {hit}"
    assert cos > 0.99, f"Expected cosine_similarity > 0.99, got {cos}"
    print("  -> PASS: Progressive BP3 100%-exact and 25%-topk fidelity verified!")


if __name__ == "__main__":
    test_bp4_bp3_bit_exactness()
    test_decode_native_exact_attention()
    test_progressive_bp3()
    print("ALL DECODE-NATIVE TESTS PASSED!")

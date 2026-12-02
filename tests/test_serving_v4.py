import math
import torch

import ans_fa2
from test_correctness import fp32_attention_ref, make_kv_realistic, check_close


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


def test_bp_atomic_bit_exactness():
    print("[ServingV4 Test 1] 1-Pass Atomic Zero-Sync BP4_Fast & BP3_Fast bit-exactness...")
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

    pool4 = ans_fa2.BPScratchPool(2, 8, 512, mode="bp4")
    pool3 = ans_fa2.BPScratchPool(2, 8, 512, mode="bp3")

    for name, x in cases:
        c4 = ans_fa2.compress_bp4_fast_pool(x, pool4).trimmed_clone()
        d4 = ans_fa2.decompress_bp4_fast(c4)
        assert torch.equal(x.view(torch.uint16), d4.view(torch.uint16)), f"BP4Fast failed on {name}"

        c3 = ans_fa2.compress_bp3_fast_pool(x, pool3).trimmed_clone()
        d3 = ans_fa2.decompress_bp3_fast(c3)
        assert torch.equal(x.view(torch.uint16), d3.view(torch.uint16)), f"BP3Fast failed on {name}"

    print("  -> PASS: 1-Pass Atomic BP4_Fast & BP3_Fast are 100% bit-exact across all cases!")


def test_rans_v4_64r_ilp4():
    print("[ServingV4 Test 2] rANS_v4_64r_ILP4 Per-Layer Dynamic & Static table bit-exactness...")
    x_edge = make_kv_realistic(2, 4, 195, 128, seed=99)
    u = x_edge.view(torch.uint16)
    u[:, :, 0, 0] = 0x0000
    u[:, :, 0, 1] = 0x8000
    u[:, :, 2, 4] = 0x7FC0

    x_rand = (
        torch.randint(0, 65536, (1, 2, 195, 128), device="cuda", dtype=torch.int32)
        .to(torch.uint16)
        .view(torch.bfloat16)
    )

    cases = [
        ("S=1", make_kv_realistic(1, 4, 1, 128, seed=10), 10),
        ("S=63", make_kv_realistic(1, 4, 63, 128, seed=11), 10),
        ("S=64", make_kv_realistic(1, 4, 64, 128, seed=12), 10),
        ("S=65", make_kv_realistic(1, 4, 65, 128, seed=13), 10),
        ("edge_p9", x_edge, 9),
        ("edge_p10", x_edge, 10),
        ("rand_ring_refill_p10", x_rand, 10),
        ("B4_512_p10", make_kv_realistic(4, 8, 512, 128, seed=14), 10),
        ("heavy_p10", make_heavy_outlier_kv(2, 8, 512, 128, seed=15), 10),
        ("real_layer_1p44x", make_real_layer_1p44x_kv(2, 8, 2048, 128, seed=16), 10),
    ]

    pool = ans_fa2.ANSV4ScratchPool(4, 8, 2048, prob_bits=10)
    for name, x, pbits in cases:
        ck_dyn = ans_fa2.compress_kv_v4_layer_pool(x, pool, prob_bits=pbits).trimmed_clone()
        dec_dyn = ans_fa2.decompress_kv_v4_layer(ck_dyn)
        assert torch.equal(x.view(torch.uint16), dec_dyn.view(torch.uint16)), f"rANS_v4 dynamic failed on {name}"

        if name == "real_layer_1p44x":
            print(f"  real_layer_1p44x rANS_v4 ratio={ck_dyn.compression_ratio:.4f}x")
            assert ck_dyn.compression_ratio >= 1.43, (
                f"Expected >=1.43x per-layer ratio on calibrated layer dist, got {ck_dyn.compression_ratio:.4f}"
            )

    # Verify static pre-calibrated table reuse on unseen batch with same layer distribution
    cal_x = make_real_layer_1p44x_kv(2, 8, 2048, 128, seed=500)
    live_x = make_real_layer_1p44x_kv(4, 8, 512, 128, seed=501)
    tables = ans_fa2.calibrate_ans_v4_layer(cal_x, prob_bits=10)
    ck_static = ans_fa2.compress_kv_v4_layer_pool(live_x, pool, prob_bits=10, tables=tables).trimmed_clone()
    dec_static = ans_fa2.decompress_kv_v4_layer(ck_static)
    assert torch.equal(live_x.view(torch.uint16), dec_static.view(torch.uint16)), "rANS_v4 static failed"
    print(f"  Static pre-calibrated layer rANS_v4 ratio={ck_static.compression_ratio:.4f}x (zero hist pass)")
    print("  -> PASS: all rANS_v4_64r_ILP4 tests passed 100% bit-exactly!")


def test_tensorcore_fused_bitpack_attention():
    print("[ServingV4 Test 3] Tensor Core MMA Fused BP4/BP3 FA2 v3 correctness vs FP32 ref...")
    cases = [
        (1, 4, 4, 1, 195, False, [1, 4]),     # G=1
        (2, 8, 4, 1, 195, True, [1, 4]),      # G=2
        (1, 32, 8, 1, 512, True, [1, 8]),     # G=4
        (1, 32, 8, 8, 512, True, [1, 8]),     # G=4, S_q=8
        (1, 32, 8, 1, 4096, True, [1, 32]),   # G=4, splits=32
        (2, 32, 8, 1, 1024, True, [1, 4]),    # G=4, B=2
        (1, 32, 4, 1, 512, True, [1, 16]),    # G=8
    ]
    pool4_k = ans_fa2.BPScratchPool(2, 8, 4096, mode="bp4")
    pool4_v = ans_fa2.BPScratchPool(2, 8, 4096, mode="bp4")
    pool3_k = ans_fa2.BPScratchPool(2, 8, 4096, mode="bp3")
    pool3_v = ans_fa2.BPScratchPool(2, 8, 4096, mode="bp3")

    for idx, (B, H_q, H_kv, S_q, S_kv, causal, splits_list) in enumerate(cases):
        gen = torch.Generator(device="cuda").manual_seed(11000 + idx)
        q = (torch.randn((B, H_q, S_q, 128), device="cuda", dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
        k = make_kv_realistic(B, H_kv, S_kv, 128, seed=11100 + idx)
        v = make_kv_realistic(B, H_kv, S_kv, 128, seed=11200 + idx)

        ck4_leg = ans_fa2.compress_bp4(k)
        cv4_leg = ans_fa2.compress_bp4(v)
        ck4_fst = ans_fa2.compress_bp4_fast_pool(k, pool4_k).trimmed_clone()
        cv4_fst = ans_fa2.compress_bp4_fast_pool(v, pool4_v).trimmed_clone()
        ck3_fst = ans_fa2.compress_bp3_fast_pool(k, pool3_k).trimmed_clone()
        cv3_fst = ans_fa2.compress_bp3_fast_pool(v, pool3_v).trimmed_clone()

        ref = fp32_attention_ref(q, k, v, causal=causal)
        for splits in splits_list:
            print(f"  TC Case {idx}: B={B}, G={H_q//H_kv}, S_q={S_q}, S_kv={S_kv}, causal={causal}, splits={splits}")
            o_4seq_leg = ans_fa2.fused_bp4_fa2_v3_seq(q, ck4_leg, cv4_leg, causal=causal, num_splits=splits)
            o_4ws_leg = ans_fa2.fused_bp4_fa2_v3_ws(q, ck4_leg, cv4_leg, causal=causal, num_splits=splits)
            o_4seq_fst = ans_fa2.fused_bp4_fa2_v3_seq(q, ck4_fst, cv4_fst, causal=causal, num_splits=splits)
            o_4ws_fst = ans_fa2.fused_bp4_fa2_v3_ws(q, ck4_fst, cv4_fst, causal=causal, num_splits=splits)
            o_3ws_fst = ans_fa2.fused_bp3_fa2_v3_ws(q, ck3_fst, cv3_fst, causal=causal, num_splits=splits)

            check_close("fused_bp4_fa2_v3_seq_leg", o_4seq_leg, ref)
            check_close("fused_bp4_fa2_v3_ws_leg", o_4ws_leg, ref)
            check_close("fused_bp4_fa2_v3_seq_fst", o_4seq_fst, ref)
            check_close("fused_bp4_fa2_v3_ws_fst", o_4ws_fst, ref)
            check_close("fused_bp3_fa2_v3_ws_fst", o_3ws_fst, ref)

    print("  -> PASS: all Tensor Core MMA Fused BP4/BP3 FA2 v3 kernels match FP32 ref!")


def test_decode_reg_packed_meta():
    print("[ServingV4 Test 4] DecodeReg v2 SWAR + packed_meta correctness across G={1,2,4,8}...")
    cases = [
        (1, 4, 4, 195, [1, 4], False),       # G=1
        (2, 8, 4, 195, [1, 4], False),       # G=2
        (1, 32, 8, 512, [1, 16], False),     # G=4
        (2, 32, 8, 1024, [1, 4], True),      # G=4 heavy outlier
        (1, 32, 4, 512, [1, 16], False),     # G=8
        (2, 64, 8, 577, [1, 4, None], True), # G=8 multi-batch + B*H_kv=16 split_q path
        (3, 64, 8, 260, [1, 2, None], True), # G=8 high-batch B*H_kv=24 > 16 (<8,*,1> path)
    ]
    pool4_k = ans_fa2.BPScratchPool(3, 8, 1024, mode="bp4")
    pool4_v = ans_fa2.BPScratchPool(3, 8, 1024, mode="bp4")
    pool3_k = ans_fa2.BPScratchPool(3, 8, 1024, mode="bp3")
    pool3_v = ans_fa2.BPScratchPool(3, 8, 1024, mode="bp3")

    for idx, (B, H_q, H_kv, S_kv, splits_list, heavy) in enumerate(cases):
        gen = torch.Generator(device="cuda").manual_seed(14000 + idx)
        q = (torch.randn((B, H_q, 1, 128), device="cuda", dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
        if heavy:
            k = make_heavy_outlier_kv(B, H_kv, S_kv, 128, seed=14100 + idx)
            v = make_heavy_outlier_kv(B, H_kv, S_kv, 128, seed=14200 + idx)
        else:
            k = make_real_layer_1p44x_kv(B, H_kv, S_kv, 128, seed=14100 + idx)
            v = make_real_layer_1p44x_kv(B, H_kv, S_kv, 128, seed=14200 + idx)

        ck4 = ans_fa2.compress_bp4_fast_pool(k, pool4_k).trimmed_clone()
        cv4 = ans_fa2.compress_bp4_fast_pool(v, pool4_v).trimmed_clone()
        ck3 = ans_fa2.compress_bp3_fast_pool(k, pool3_k).trimmed_clone()
        cv3 = ans_fa2.compress_bp3_fast_pool(v, pool3_v).trimmed_clone()

        ref = fp32_attention_ref(q, k, v, causal=True)
        for splits in splits_list:
            print(f"  DecodeReg v2 Case {idx}: B={B}, G={H_q//H_kv}, S_kv={S_kv}, splits={splits}, heavy={heavy}")
            o4 = ans_fa2.fused_bp4_decode_reg(q, ck4, cv4, num_splits=splits)
            o3 = ans_fa2.fused_bp3_decode_reg(q, ck3, cv3, selected_tiles=None, num_splits=splits)
            op = ans_fa2.progressive_bp3_decode_reg(q, ck3, cv3, topk_ratio=1.0, num_splits=splits)
            check_close("fused_bp4_decode_reg_fast", o4, ref)
            check_close("fused_bp3_decode_reg_fast", o3, ref)
            check_close("prog_bp3_top100_fast", op, ref)

    print("  -> PASS: DecodeReg v2 SWAR + packed_meta matches FP32 ref across all cases!")


if __name__ == "__main__":
    test_bp_atomic_bit_exactness()
    test_rans_v4_64r_ilp4()
    test_tensorcore_fused_bitpack_attention()
    test_decode_reg_packed_meta()
    print("ALL SERVING V4 TESTS PASSED!")

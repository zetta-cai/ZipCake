import os
import torch

import ans_fa2
from test_correctness import check_close, fp32_attention_ref, make_kv_realistic


def make_heavy_outlier_kv(B: int, H_kv: int, S_kv: int, D: int = 128, seed: int = 77) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((B, H_kv, S_kv, D), device="cuda", dtype=torch.float32, generator=gen) * 0.25
    scale = torch.ones((1, H_kv, 1, D), device="cuda", dtype=torch.float32)
    scale[..., ::8] = 16.0
    return (x * scale).to(torch.bfloat16)


def make_real_layer_1p44x_kv(B: int, H_kv: int, S_kv: int, D: int = 128, seed: int = 314) -> torch.Tensor:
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


def make_bimodal_kv(B: int, H_kv: int, S_kv: int, D: int = 128, seed: int = 909) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((B, H_kv, S_kv, D), device="cuda", dtype=torch.float32, generator=gen) * 0.3
    mask = torch.rand((B, H_kv, S_kv, D), device="cuda", generator=gen) > 0.4
    return (x * mask).to(torch.bfloat16)


def make_high_outlier_kv(B: int, H_kv: int, S_kv: int, D: int = 128, seed: int = 515) -> torch.Tensor:
    """Force >20% random wide exponents so WITH_OUT outlier paths trigger heavily."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = make_real_layer_1p44x_kv(B, H_kv, S_kv, D, seed=seed)
    u = x.view(torch.uint16).to(torch.int32)
    mask = torch.rand((B, H_kv, S_kv, D), device="cuda", generator=gen) < 0.28
    rand_exp = torch.randint(90, 155, (B, H_kv, S_kv, D), device="cuda", dtype=torch.int32)
    u_out = (u & 0x807F) | (rand_exp << 7)
    return torch.where(mask, u_out, u).to(torch.uint16).view(torch.bfloat16)


def test_asym3b_bit_exactness():
    print("[V5 Test 1] Byte-Aligned BP3_HeadBase & PRMT_Dict3b 100% bit-exactness...")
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

    x_rand = (
        torch.randint(0, 65536, (1, 2, 130, 128), device="cuda", dtype=torch.int32)
        .to(torch.uint16)
        .view(torch.bfloat16)
    )
    cases = [
        ("zero", x_zero),
        ("const", x_const),
        ("edge", x_edge),
        ("rand_u16", x_rand),
        ("heavy_16x", make_heavy_outlier_kv(1, 8, 512, 128, seed=789)),
        ("high_outlier_28pct", make_high_outlier_kv(2, 4, 256, 128, seed=515)),
        ("bimodal_zero_norm", make_bimodal_kv(1, 4, 193, 128, seed=909)),
        ("real_layer_1024", make_real_layer_1p44x_kv(1, 8, 1024, 128, seed=314)),
    ]
    for s in (1, 17, 63, 64, 65, 193, 512, 1024):
        cases.append((f"S={s}", make_real_layer_1p44x_kv(1, 2, s, 128, seed=s)))

    pool_hb = ans_fa2.Asym3bScratchPool(2, 8, 1024, is_dict=False)
    pool_dc = ans_fa2.Asym3bScratchPool(2, 8, 1024, is_dict=True)

    for name, x in cases:
        ch = ans_fa2.compress_bp3_headbase_pool(x, pool_hb).trimmed_clone()
        dh = ans_fa2.decompress_asym3b(ch)
        assert torch.equal(x.view(torch.uint16), dh.view(torch.uint16)), f"BP3_HeadBase failed on {name}"

        cd = ans_fa2.compress_prmt_dict3b_pool(x, pool_dc).trimmed_clone()
        dd = ans_fa2.decompress_asym3b(cd)
        assert torch.equal(x.view(torch.uint16), dd.view(torch.uint16)), f"PRMT_Dict3b failed on {name}"

        if name == "high_outlier_28pct":
            assert ch.outlier_rate > 0.15 and cd.outlier_rate > 0.15

    # Static pre-calibrated table reuse (including B=1 table broadcast to B=3 unseen data)
    cal = make_real_layer_1p44x_kv(1, 8, 1024, 128, seed=801)
    live = make_real_layer_1p44x_kv(3, 8, 512, 128, seed=802)
    hb_tbl = ans_fa2.calibrate_bp3_headbase(cal)
    dict_tbl, lut_tbl = ans_fa2.calibrate_prmt_dict3b(cal)

    pool_hb_s = ans_fa2.Asym3bScratchPool(3, 8, 512, is_dict=False)
    pool_dc_s = ans_fa2.Asym3bScratchPool(3, 8, 512, is_dict=True)
    ch_s = ans_fa2.compress_bp3_headbase_pool(live, pool_hb_s, head_meta=hb_tbl).trimmed_clone()
    cd_s = ans_fa2.compress_prmt_dict3b_pool(live, pool_dc_s, head_meta=dict_tbl, enc_lut=lut_tbl).trimmed_clone()
    assert torch.equal(live.view(torch.uint16), ans_fa2.decompress_asym3b(ch_s).view(torch.uint16))
    assert torch.equal(live.view(torch.uint16), ans_fa2.decompress_asym3b(cd_s).view(torch.uint16))
    print(
        f"  Static B=3 unseen ratios: BP3_HeadBase={ch_s.compression_ratio:.4f}x (out={ch_s.outlier_rate*100:.2f}%), "
        f"PRMT_Dict3b={cd_s.compression_ratio:.4f}x (out={cd_s.outlier_rate*100:.2f}%)"
    )
    print("  -> PASS: All BP3_HeadBase & PRMT_Dict3b lossless tests passed 100% bit-exactly!")


def test_fused_asym3b_decode_reg_accuracy():
    print("[V5 Test 2] Fused Asym3b DecodeReg accuracy across all 4 (K,V) modes and G={1,2,4,8}...")
    cases = [
        (1, 4, 4, 193, [1, 4], "normal"),
        (2, 8, 4, 513, [1, 4], "heavy"),
        (1, 32, 8, 513, [1, 16], "normal"),
        (2, 32, 8, 1024, [1, 4, None], "high_out"),
        (1, 32, 4, 512, [1, 16], "normal"),
        (2, 64, 8, 577, [1, 4, None], "heavy"),   # G=8 low-batch (B*H_kv=16, split_q=True)
        (3, 64, 8, 260, [1, 2, None], "bimodal"), # G=8 high-batch (B*H_kv=24, <8,*,1>)
    ]

    pool_hb_k = ans_fa2.Asym3bScratchPool(3, 8, 1024, is_dict=False)
    pool_dc_k = ans_fa2.Asym3bScratchPool(3, 8, 1024, is_dict=True)
    pool_hb_v = ans_fa2.Asym3bScratchPool(3, 8, 1024, is_dict=False)
    pool_dc_v = ans_fa2.Asym3bScratchPool(3, 8, 1024, is_dict=True)

    for idx, (B, H_q, H_kv, S_kv, splits_list, kind) in enumerate(cases):
        gen = torch.Generator(device="cuda").manual_seed(20000 + idx)
        q = (torch.randn((B, H_q, 1, 128), device="cuda", dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
        if kind == "heavy":
            k = make_heavy_outlier_kv(B, H_kv, S_kv, 128, seed=21000 + idx)
            v = make_heavy_outlier_kv(B, H_kv, S_kv, 128, seed=22000 + idx)
        elif kind == "high_out":
            k = make_high_outlier_kv(B, H_kv, S_kv, 128, seed=21000 + idx)
            v = make_high_outlier_kv(B, H_kv, S_kv, 128, seed=22000 + idx)
        elif kind == "bimodal":
            k = make_bimodal_kv(B, H_kv, S_kv, 128, seed=21000 + idx)
            v = make_bimodal_kv(B, H_kv, S_kv, 128, seed=22000 + idx)
        else:
            k = make_real_layer_1p44x_kv(B, H_kv, S_kv, 128, seed=21000 + idx)
            v = make_real_layer_1p44x_kv(B, H_kv, S_kv, 128, seed=22000 + idx)

        k_hb = ans_fa2.compress_bp3_headbase_pool(k, pool_hb_k).trimmed_clone()
        k_dc = ans_fa2.compress_prmt_dict3b_pool(k, pool_dc_k).trimmed_clone()
        v_hb = ans_fa2.compress_bp3_headbase_pool(v, pool_hb_v).trimmed_clone()
        v_dc = ans_fa2.compress_prmt_dict3b_pool(v, pool_dc_v).trimmed_clone()

        ref = fp32_attention_ref(q, k, v, causal=True)
        for splits in splits_list:
            # 1. Asym3b (K=HeadBase, V=Dict3b)
            o_asym = ans_fa2.fused_asym3b_decode_reg(q, k_hb, v_dc, num_splits=splits)
            check_close(f"Asym3b_c{idx}_s{splits}", o_asym, ref)
            # 2. BP3Head (K=HeadBase, V=HeadBase)
            o_hb = ans_fa2.fused_asym3b_decode_reg(q, k_hb, v_hb, num_splits=splits)
            check_close(f"BP3Head_c{idx}_s{splits}", o_hb, ref)
            # 3. PRMT3b (K=Dict3b, V=Dict3b)
            o_dc = ans_fa2.fused_asym3b_decode_reg(q, k_dc, v_dc, num_splits=splits)
            check_close(f"PRMT3b_c{idx}_s{splits}", o_dc, ref)
            # 4. RevAsym (K=Dict3b, V=HeadBase)
            o_rev = ans_fa2.fused_asym3b_decode_reg(q, k_dc, v_hb, num_splits=splits)
            check_close(f"RevAsym_c{idx}_s{splits}", o_rev, ref)

    print("  -> PASS: Fused Asym3b DecodeReg matches FP32 ref across all 4 modes, G={1,2,4,8}, and split paths!")


def test_optional_real_qwen3_chunk():
    chunk_path = "/code/tmp_data/chunk_000000_000256.pt"
    if not os.path.isfile(chunk_path):
        print(f"[V5 Test 3] Optional real chunk skipped ({chunk_path} not present).")
        return
    print(f"[V5 Test 3] Real Qwen3-8B KV chunk roundtrip + accuracy ({chunk_path})...")
    d = torch.load(chunk_path, map_location="cpu", weights_only=False)
    kv = d["kv_2ltd"]
    L, S, HD = int(kv.shape[1]), int(kv.shape[2]), int(kv.shape[3])
    H_kv = HD // 128
    pool_hb = ans_fa2.Asym3bScratchPool(1, H_kv, S, is_dict=False)
    pool_dc = ans_fa2.Asym3bScratchPool(1, H_kv, S, is_dict=True)
    tot_raw = 0
    tot_asym = 0
    tot_hb = 0
    for l in range(L):
        k_l = kv[0, l].view(1, S, H_kv, 128).permute(0, 2, 1, 3).contiguous().cuda()
        v_l = kv[1, l].view(1, S, H_kv, 128).permute(0, 2, 1, 3).contiguous().cuda()
        ck = ans_fa2.compress_bp3_headbase_pool(k_l, pool_hb).trimmed_clone()
        cv_dc = ans_fa2.compress_prmt_dict3b_pool(v_l, pool_dc).trimmed_clone()
        cv_hb = ans_fa2.compress_bp3_headbase_pool(v_l, pool_hb).trimmed_clone()
        assert torch.equal(k_l.view(torch.uint16), ans_fa2.decompress_asym3b(ck).view(torch.uint16))
        assert torch.equal(v_l.view(torch.uint16), ans_fa2.decompress_asym3b(cv_dc).view(torch.uint16))
        assert torch.equal(v_l.view(torch.uint16), ans_fa2.decompress_asym3b(cv_hb).view(torch.uint16))
        tot_raw += k_l.numel() * 2 + v_l.numel() * 2
        tot_asym += ck.compressed_bytes + cv_dc.compressed_bytes
        tot_hb += ck.compressed_bytes + cv_hb.compressed_bytes
    print(f"  Real 36L Qwen3-8B CUDA bit-exact ratios: Asym3b={tot_raw/tot_asym:.4f}x, BP3Head={tot_raw/tot_hb:.4f}x")


if __name__ == "__main__":
    test_asym3b_bit_exactness()
    test_fused_asym3b_decode_reg_accuracy()
    test_optional_real_qwen3_chunk()
    print("ALL V5 ASYM3B TESTS PASSED!")

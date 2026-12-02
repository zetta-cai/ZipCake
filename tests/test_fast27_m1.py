import math
import torch

import ans_fa2
from test_correctness import fp32_attention_ref, make_kv_realistic, check_close


def assert_ckv_equal(a: ans_fa2.CompressedKV, b: ans_fa2.CompressedKV, label: str):
    assert torch.equal(a.raw_lo, b.raw_lo), f"{label}: raw_lo mismatch"
    assert torch.equal(a.ans_offsets, b.ans_offsets), f"{label}: ans_offsets mismatch"
    assert torch.equal(a.dec_lut, b.dec_lut), f"{label}: dec_lut mismatch"
    assert torch.equal(a.exact_ans_blob, b.exact_ans_blob), f"{label}: ans_blob mismatch"


def test_fast_bf16_encoder():
    print("[Fast27 Test 1] Fast 1-pass BF16 encoder bit-exactness vs v3 reference...")
    pool = ans_fa2.CompressScratchPool(1, 2, 128, prob_bits=10)

    for prob_bits in (9, 10):
        # 1. All-zero
        x_zero = torch.zeros((2, 4, 130, 128), device="cuda", dtype=torch.bfloat16)
        # 2. Constant 0-entropy
        x_const = torch.full((1, 2, 65, 128), 3.25, device="cuda", dtype=torch.bfloat16)
        # 3. Rare symbol (pdf == 1 clamp) + edge BF16 bit patterns
        x_edge = make_kv_realistic(2, 4, 195, 128, seed=100 + prob_bits)
        u = x_edge.view(torch.uint16)
        u[:, :, 0, 0] = 0x0000
        u[:, :, 0, 1] = 0x8000
        u[:, :, 1, 2] = 0x0001
        u[:, :, 1, 3] = 0x8001
        u[:, :, 2, 4] = 0x7F7F
        u[:, :, 2, 5] = 0xFF7F
        # Rare single exponent symbol to test pdf == 1 clamping + Barrett d=1
        x_rare = torch.full((1, 2, 1024, 128), 1.0, device="cuda", dtype=torch.bfloat16)
        x_rare[:, :, 0, 0] = 65504.0
        # 4. High-entropy random uint16 (> 1024 words fallback)
        x_rand = (
            torch.randint(0, 65536, (1, 2, 130, 128), device="cuda", dtype=torch.int32)
            .to(torch.uint16)
            .view(torch.bfloat16)
        )
        # 5. Larger multi-chunk realistic KV
        x_large = make_kv_realistic(1, 8, 4096, 128, seed=777 + prob_bits)

        cases = [
            ("zero", x_zero),
            ("const", x_const),
            ("edge", x_edge),
            ("rare", x_rare),
            ("rand", x_rand),
            ("large4k", x_large),
        ]
        for s in (1, 17, 63, 64, 65):
            cases.append((f"S={s}", make_kv_realistic(1, 2, s, 128, seed=s + 10 * prob_bits)))

        for cname, x in cases:
            ref = ans_fa2.compress_kv_v3(x, prob_bits=prob_bits)
            fast = ans_fa2.compress_kv_v3_fast(x, prob_bits=prob_bits)
            pooled = ans_fa2.compress_kv_v3_fast_pool(x, pool, prob_bits=prob_bits)

            assert_ckv_equal(fast, ref, f"fast p={prob_bits} {cname}")
            assert_ckv_equal(pooled, ref, f"pool p={prob_bits} {cname}")

            dec_fast = ans_fa2.decompress_kv_v3(fast)
            dec_pool = ans_fa2.decompress_kv_v3(
                ans_fa2.CompressedKV(
                    raw_lo=pooled.raw_lo,
                    ans_blob=pooled.exact_ans_blob,
                    ans_offsets=pooled.ans_offsets,
                    dec_lut=pooled.dec_lut,
                    B=pooled.B,
                    H_kv=pooled.H_kv,
                    S_kv=pooled.S_kv,
                    D=pooled.D,
                    prob_bits=pooled.prob_bits,
                    version=3,
                )
            )
            assert torch.equal(x.view(torch.uint16), dec_fast.view(torch.uint16)), (
                f"decode fast mismatch p={prob_bits} {cname}"
            )
            assert torch.equal(x.view(torch.uint16), dec_pool.view(torch.uint16)), (
                f"decode pool mismatch p={prob_bits} {cname}"
            )

    print("  -> PASS: fast 1-pass encoder matches v3 bit-for-bit across all cases!")


def test_paged_kv_decompression():
    print("[Fast27 Test 2] Fused ans_decompress_to_paged_kv bit-exactness & OOB guard...")
    sentinel_u16 = 0x5A5A
    configs = [
        (1, 8, 17, 10),
        (1, 8, 63, 9),
        (1, 8, 64, 10),
        (1, 8, 130, 10),
        (2, 4, 195, 9),
        (1, 8, 1024, 10),
    ]
    for idx, (B, H_kv, S_kv, prob_bits) in enumerate(configs):
        kv = make_kv_realistic(B, H_kv, S_kv, 128, seed=200 + idx)
        ckv = ans_fa2.compress_kv_v3_fast(kv, prob_bits=prob_bits)

        num_pages = (S_kv + 15) // 16
        total_blocks = B * num_pages + 7
        gen = torch.Generator(device="cuda").manual_seed(900 + idx)
        perm = torch.randperm(total_blocks, generator=gen, device="cuda", dtype=torch.int32)
        block_table = perm[: B * num_pages].view(B, num_pages).contiguous()

        paged_fused = torch.empty((total_blocks, 16, H_kv, 128), device="cuda", dtype=torch.bfloat16)
        paged_fused.view(torch.uint16).fill_(sentinel_u16)

        paged_scatter = paged_fused.clone()
        paged_ref = paged_fused.clone()

        ans_fa2.decompress_to_paged_kv(ckv, block_table, paged_fused)
        ans_fa2.scatter_to_paged_kv(kv, block_table, paged_scatter)

        for b in range(B):
            for p in range(num_pages):
                phys = int(block_table[b, p].item())
                valid = min(16, S_kv - p * 16)
                paged_ref[phys, :valid, :, :] = kv[b, :, p * 16 : p * 16 + valid, :].transpose(0, 1)

        assert torch.equal(paged_scatter.view(torch.uint16), paged_ref.view(torch.uint16)), (
            f"scatter_to_paged_kv mismatch cfg={idx}"
        )
        assert torch.equal(paged_fused.view(torch.uint16), paged_ref.view(torch.uint16)), (
            f"decompress_to_paged_kv mismatch cfg={idx}"
        )

    print("  -> PASS: fused PagedKV decompression bit-exact with zero OOB overwrites!")


def pcie_streamed_attention_host_to_gpu(
    q: torch.Tensor,
    k_chunks_pinned: list,
    v_chunks_pinned: list,
    total_S_kv: int,
    causal: bool,
    mode: str,  # "uncomp_v3" | "fused_v3_ws"
    num_splits_per_chunk: int = 4,
) -> torch.Tensor:
    B, H_q, S_q, D = q.shape
    H_kv = k_chunks_pinned[0]["H_kv"]
    prob_bits = k_chunks_pinned[0].get("prob_bits", 10)
    max_chunk_tokens = max(c["chunk_len"] for c in k_chunks_pinned)

    # Preallocate ping-pong GPU buffers (size = 2 chunks)
    if mode == "uncomp_v3":
        gpu_bufs = [
            (
                torch.empty((B, H_kv, max_chunk_tokens, D), device="cuda", dtype=torch.bfloat16),
                torch.empty((B, H_kv, max_chunk_tokens, D), device="cuda", dtype=torch.bfloat16),
            )
            for _ in range(2)
        ]
    else:
        max_tiles = (max_chunk_tokens + 63) // 64
        max_wt = B * H_kv * max_tiles * 4
        max_words = max_wt * 2176
        prob_scale = 1 << prob_bits
        gpu_bufs = [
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

    out_part = torch.empty((B, H_q, num_splits_per_chunk, S_q, D), device="cuda", dtype=torch.float32)
    lse_part = torch.empty((B, H_q, num_splits_per_chunk, S_q), device="cuda", dtype=torch.float32)
    out_acc = torch.zeros((B, H_q, S_q, D), device="cuda", dtype=torch.float32)
    lse_acc = torch.full((B, H_q, S_q), float("-inf"), device="cuda", dtype=torch.float32)

    h2d_stream = torch.cuda.Stream()
    comp_stream = torch.cuda.current_stream()
    h2d_done = [torch.cuda.Event(), torch.cuda.Event()]
    comp_done = [torch.cuda.Event(), torch.cuda.Event()]

    def enqueue_h2d(cidx: int, slot: int):
        kc = k_chunks_pinned[cidx]
        vc = v_chunks_pinned[cidx]
        with torch.cuda.stream(h2d_stream):
            h2d_stream.wait_event(comp_done[slot])
            if mode == "uncomp_v3":
                clen = kc["chunk_len"]
                gpu_bufs[slot][0][:, :, :clen, :].copy_(kc["tensor"], non_blocking=True)
                gpu_bufs[slot][1][:, :, :clen, :].copy_(vc["tensor"], non_blocking=True)
            else:
                gb = gpu_bufs[slot]
                tiles = kc["num_tiles"]
                wt = B * H_kv * tiles * 4
                gb["k_raw_lo"][:, :, :tiles, ...].copy_(kc["raw_lo"], non_blocking=True)
                gb["k_ans_blob"][: kc["ans_blob"].numel()].copy_(kc["ans_blob"], non_blocking=True)
                gb["k_ans_offsets"][: wt + 1].copy_(kc["ans_offsets"], non_blocking=True)
                gb["k_dec_lut"].copy_(kc["dec_lut"], non_blocking=True)
                gb["v_raw_lo"][:, :, :tiles, ...].copy_(vc["raw_lo"], non_blocking=True)
                gb["v_ans_blob"][: vc["ans_blob"].numel()].copy_(vc["ans_blob"], non_blocking=True)
                gb["v_ans_offsets"][: wt + 1].copy_(vc["ans_offsets"], non_blocking=True)
                gb["v_dec_lut"].copy_(vc["dec_lut"], non_blocking=True)
            h2d_done[slot].record(h2d_stream)

    comp_done[0].record(comp_stream)
    comp_done[1].record(comp_stream)

    num_chunks = len(k_chunks_pinned)
    enqueue_h2d(0, 0)
    for cidx in range(num_chunks):
        slot = cidx & 1
        if cidx + 1 < num_chunks:
            enqueue_h2d(cidx + 1, slot ^ 1)

        comp_stream.wait_event(h2d_done[slot])
        clen = k_chunks_pinned[cidx]["chunk_len"]
        chunk_end = k_chunks_pinned[cidx]["chunk_end"]
        # Queries occupy global positions [total_S_kv - S_q, total_S_kv)
        chunk_causal = causal and (chunk_end > total_S_kv - S_q)
        if chunk_causal:
            assert clen >= S_q, "Last causal chunk must be >= S_q"

        if mode == "uncomp_v3":
            k_view = gpu_bufs[slot][0][:, :, :clen, :].contiguous()
            v_view = gpu_bufs[slot][1][:, :, :clen, :].contiguous()
            ans_fa2.uncompressed_fa2_gqa_v3_partial(
                q, k_view, v_view, out_part, lse_part, causal=chunk_causal, num_splits=num_splits_per_chunk
            )
        else:
            gb = gpu_bufs[slot]
            tiles = k_chunks_pinned[cidx]["num_tiles"]
            wt = B * H_kv * tiles * 4
            k_ckv = ans_fa2.CompressedKV(
                raw_lo=gb["k_raw_lo"][:, :, :tiles, ...].contiguous(),
                ans_blob=gb["k_ans_blob"],
                ans_offsets=gb["k_ans_offsets"][: wt + 1],
                dec_lut=gb["k_dec_lut"],
                B=B, H_kv=H_kv, S_kv=clen, D=D, prob_bits=prob_bits, version=3,
            )
            v_ckv = ans_fa2.CompressedKV(
                raw_lo=gb["v_raw_lo"][:, :, :tiles, ...].contiguous(),
                ans_blob=gb["v_ans_blob"],
                ans_offsets=gb["v_ans_offsets"][: wt + 1],
                dec_lut=gb["v_dec_lut"],
                B=B, H_kv=H_kv, S_kv=clen, D=D, prob_bits=prob_bits, version=3,
            )
            ans_fa2.fused_ans_fa2_v3_ws_partial(
                q, k_ckv, v_ckv, out_part, lse_part, causal=chunk_causal, num_splits=num_splits_per_chunk
            )
        ans_fa2.online_softmax_merge(out_part, lse_part, out_acc, lse_acc)
        comp_done[slot].record(comp_stream)

    return out_acc.to(torch.bfloat16)


def make_pinned_chunks(tensor: torch.Tensor, chunk_tokens: int, prob_bits: int = 10):
    B, H_kv, S_kv, D = tensor.shape
    raw_chunks = []
    comp_chunks = []
    pos = 0
    while pos < S_kv:
        end = min(S_kv, pos + chunk_tokens)
        sub = tensor[:, :, pos:end, :].contiguous()
        ckv = ans_fa2.compress_kv_v3_fast(sub, prob_bits=prob_bits)
        raw_chunks.append({
            "tensor": sub.cpu().pin_memory(),
            "chunk_len": end - pos,
            "chunk_end": end,
            "H_kv": H_kv,
        })
        comp_chunks.append({
            "raw_lo": ckv.raw_lo.cpu().pin_memory(),
            "ans_blob": ckv.ans_blob.cpu().pin_memory(),
            "ans_offsets": ckv.ans_offsets.cpu().pin_memory(),
            "dec_lut": ckv.dec_lut.cpu().pin_memory(),
            "chunk_len": end - pos,
            "chunk_end": end,
            "num_tiles": (end - pos + 63) // 64,
            "H_kv": H_kv,
            "prob_bits": prob_bits,
        })
        pos = end
    return raw_chunks, comp_chunks


def test_streaming_pcie_offload_correctness():
    print("[Fast27 Test 3] PCIe double-buffered streaming + online softmax merge...")
    cases = [
        (1, 32, 8, 1, 1024, 256, True),
        (1, 32, 8, 16, 1024, 256, True),
        (2, 32, 8, 16, 2048, 512, False),
        (1, 32, 4, 8, 4096, 1024, True),
        (1, 32, 8, 16, 1050, 512, True),  # Non-64 tail length (26 >= S_q=16)
    ]
    for idx, (B, H_q, H_kv, S_q, S_kv, chunk_tokens, causal) in enumerate(cases):
        gen = torch.Generator(device="cuda").manual_seed(4000 + idx)
        q = (torch.randn((B, H_q, S_q, 128), device="cuda", dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
        k = make_kv_realistic(B, H_kv, S_kv, 128, seed=4100 + idx)
        v = make_kv_realistic(B, H_kv, S_kv, 128, seed=4200 + idx)

        k_raw_chunks, k_comp_chunks = make_pinned_chunks(k, chunk_tokens, prob_bits=10)
        v_raw_chunks, v_comp_chunks = make_pinned_chunks(v, chunk_tokens, prob_bits=10)

        ref = fp32_attention_ref(q, k, v, causal=causal)
        out_u = pcie_streamed_attention_host_to_gpu(q, k_raw_chunks, v_raw_chunks, S_kv, causal, "uncomp_v3", 4)
        out_f = pcie_streamed_attention_host_to_gpu(q, k_comp_chunks, v_comp_chunks, S_kv, causal, "fused_v3_ws", 4)

        print(f"  Stream Case {idx}: B={B}, G={H_q//H_kv}, S_q={S_q}, S_kv={S_kv}, chunk={chunk_tokens}, causal={causal}")
        check_close("stream_uncomp_v3", out_u, ref)
        check_close("stream_fused_v3_ws", out_f, ref)
        assert (out_f.float() - out_u.float()).abs().max().item() < 5e-3

    print("  -> PASS: PCIe streaming + online softmax merge matches FP32 reference!")


def test_fp8_u8_codec():
    print("[Fast27 Test 4] FP8 (float8_e4m3fn & float8_e5m2) + uint8 bit-exact codec...")
    pool = ans_fa2.CompressScratchPool(1, 2, 128, prob_bits=10)

    dtypes = [torch.uint8]
    if hasattr(torch, "float8_e4m3fn"):
        dtypes.append(torch.float8_e4m3fn)
    if hasattr(torch, "float8_e5m2"):
        dtypes.append(torch.float8_e5m2)

    for dt in dtypes:
        for prob_bits in (9, 10):
            # Realistic KV clamped cleanly before FP8 cast + edge cases
            bf = make_kv_realistic(2, 4, 195, 128, seed=800 + prob_bits)
            if dt == torch.uint8:
                x_real = (bf.view(torch.uint16).to(torch.int32) >> 8).to(torch.uint8).contiguous()
                x_small = (
                    (make_kv_realistic(1, 2, 17, 128, seed=17).view(torch.uint16).to(torch.int32) >> 8)
                    .to(torch.uint8)
                    .contiguous()
                )
            else:
                x_real = bf.float().clamp(-200.0, 200.0).to(dt)
                x_small = make_kv_realistic(1, 2, 17, 128, seed=17).float().clamp(-200.0, 200.0).to(dt)
            x_zero = torch.zeros((1, 4, 130, 128), device="cuda", dtype=torch.uint8).view(dt)
            x_const = torch.full((1, 2, 65, 128), 0x3C, device="cuda", dtype=torch.uint8).view(dt)
            x_rand = torch.randint(0, 256, (1, 2, 130, 128), device="cuda", dtype=torch.uint8).view(dt)

            for name, tens in [("real", x_real), ("zero", x_zero), ("const", x_const), ("rand", x_rand), ("S=17", x_small)]:
                c_exact = ans_fa2.compress_u8_fast(tens, prob_bits=prob_bits)
                c_pool = ans_fa2.compress_u8_fast_pool(tens, pool, prob_bits=prob_bits)
                assert torch.equal(c_exact.ans_offsets, c_pool.ans_offsets), f"{dt} {name} offsets mismatch"
                assert torch.equal(c_exact.dec_lut, c_pool.dec_lut), f"{dt} {name} lut mismatch"
                assert torch.equal(c_exact.exact_ans_blob, c_pool.exact_ans_blob), f"{dt} {name} blob mismatch"

                dec = ans_fa2.decompress_u8_ilp2(c_exact)
                assert dec.dtype == dt, f"dtype mismatch {dec.dtype} vs {dt}"
                assert torch.equal(tens.view(torch.uint8), dec.view(torch.uint8)), f"{dt} p={prob_bits} {name} bit mismatch"

    print("  -> PASS: all FP8 / uint8 codec tests passed bit-exactly!")


if __name__ == "__main__":
    test_fast_bf16_encoder()
    test_paged_kv_decompression()
    test_streaming_pcie_offload_correctness()
    test_fp8_u8_codec()
    print("ALL FAST27 MILESTONE 1 TESTS PASSED!")

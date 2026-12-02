from dataclasses import dataclass
from typing import Optional, Union
import torch

from . import _C


@dataclass
class CompressedKV:
    raw_lo: torch.Tensor
    ans_blob: torch.Tensor
    ans_offsets: torch.Tensor
    dec_lut: torch.Tensor
    B: int
    H_kv: int
    S_kv: int
    D: int
    prob_bits: int
    version: int = 1  # 1 = ILP=1 (v1/v2), 3 = ILP=2 (v3)
    is_pooled: bool = False

    @property
    def exact_ans_blob(self) -> torch.Tensor:
        if not self.is_pooled:
            return self.ans_blob
        total_words = int(self.ans_offsets[-1].item())
        return self.ans_blob[:total_words]

    @property
    def compressed_bytes(self) -> int:
        blob_words = int(self.ans_offsets[-1].item()) if self.is_pooled else self.ans_blob.numel()
        return (
            self.raw_lo.numel() * self.raw_lo.element_size()
            + blob_words * self.ans_blob.element_size()
            + self.ans_offsets.numel() * self.ans_offsets.element_size()
            + self.dec_lut.numel() * self.dec_lut.element_size()
        )

    @property
    def raw_bytes(self) -> int:
        return self.B * self.H_kv * self.S_kv * self.D * 2

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / max(1, self.compressed_bytes)


@dataclass
class CompressedU8:
    ans_blob: torch.Tensor
    ans_offsets: torch.Tensor
    dec_lut: torch.Tensor
    B: int
    H_kv: int
    S_kv: int
    D: int
    prob_bits: int
    orig_dtype: torch.dtype = torch.uint8
    is_pooled: bool = False

    @property
    def exact_ans_blob(self) -> torch.Tensor:
        if not self.is_pooled:
            return self.ans_blob
        total_words = int(self.ans_offsets[-1].item())
        return self.ans_blob[:total_words]

    @property
    def compressed_bytes(self) -> int:
        blob_words = int(self.ans_offsets[-1].item()) if self.is_pooled else self.ans_blob.numel()
        return (
            blob_words * self.ans_blob.element_size()
            + self.ans_offsets.numel() * self.ans_offsets.element_size()
            + self.dec_lut.numel() * self.dec_lut.element_size()
        )

    @property
    def raw_bytes(self) -> int:
        return self.B * self.H_kv * self.S_kv * self.D

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / max(1, self.compressed_bytes)


class CompressScratchPool:
    """Reusable GPU workspace for zero-alloc, zero-sync 1-pass rANS compression."""

    FAST_SCRATCH_STRIDE_WORDS = 2176

    def __init__(
        self,
        B: int,
        H_kv: int,
        S_kv: int,
        prob_bits: int = 10,
        device: str = "cuda",
    ):
        self.device = torch.device(device)
        self.cap_bh = 0
        self.cap_wt = 0
        self.cap_prob_bits = 0
        self.ensure_capacity(B, H_kv, S_kv, prob_bits)

    def ensure_capacity(self, B: int, H_kv: int, S_kv: int, prob_bits: int) -> None:
        num_tiles = (S_kv + 63) // 64
        bh = B * H_kv
        wt = bh * num_tiles * 4
        if bh <= self.cap_bh and wt <= self.cap_wt and prob_bits <= self.cap_prob_bits:
            return
        self.cap_bh = max(self.cap_bh, bh)
        self.cap_wt = max(self.cap_wt, wt)
        self.cap_prob_bits = max(self.cap_prob_bits, prob_bits)

        i32 = {"dtype": torch.int32, "device": self.device}
        i64 = {"dtype": torch.int64, "device": self.device}
        i16 = {"dtype": torch.int16, "device": self.device}

        self.gmem_hist = torch.empty(self.cap_bh * 256, **i32)
        self.dec_lut = torch.empty(self.cap_bh * (1 << self.cap_prob_bits), **i32)
        self.enc_pdf = torch.empty(self.cap_bh * 256, **i32)
        self.enc_cdf = torch.empty(self.cap_bh * 256, **i32)
        self.enc_rcp_mul = torch.empty(self.cap_bh * 256, **i32)
        self.enc_rcp_shift = torch.empty(self.cap_bh * 256, **i32)
        self.raw_lo = torch.empty(self.cap_wt * 16 * 32, **i32)
        self.word_counts = torch.empty(self.cap_wt, **i64)
        self.ans_offsets = torch.empty(self.cap_wt + 1, **i64)
        self.scratch_blob = torch.empty(self.cap_wt * self.FAST_SCRATCH_STRIDE_WORDS, **i16)
        self.ans_blob_buf = torch.empty(self.cap_wt * self.FAST_SCRATCH_STRIDE_WORDS, **i16)


def _get_sm_count() -> int:
    if torch.cuda.is_available():
        try:
            return int(torch.cuda.get_device_properties(0).multi_processor_count)
        except Exception:
            pass
    return 108


def auto_num_splits(B: int, H_q: int, S_q: int, S_kv: int, causal: bool = True) -> int:
    """Heuristic Split-KV count targeting full GPU SM saturation (v1/v2)."""
    num_q_tiles = (S_q + 63) // 64
    num_kv_tiles = (S_kv + 63) // 64
    base_ctas = B * H_q * num_q_tiles
    if num_kv_tiles <= 2:
        return 1
    sm_count = _get_sm_count()
    target_ctas = sm_count * 2
    if base_ctas >= target_ctas:
        return 1
    max_by_tiles = max(1, num_kv_tiles // 4)
    ideal = max(1, (target_ctas + base_ctas - 1) // max(1, base_ctas))
    return max(1, min(ideal, max_by_tiles, 16))


def auto_num_splits_gqa(B: int, H_kv: int, S_q: int, S_kv: int, G: int) -> int:
    """Heuristic Split-KV count for GQA-packed v3 CTAs targeting full SM saturation."""
    B_q = 64 // G
    num_q_tiles = (S_q + B_q - 1) // B_q
    num_kv_tiles = (S_kv + 63) // 64
    base_ctas = B * H_kv * num_q_tiles
    if num_kv_tiles <= 2:
        return 1
    sm_count = _get_sm_count()
    target_ctas = sm_count * 2
    if base_ctas >= target_ctas:
        return 1
    max_by_tiles = max(1, num_kv_tiles // 4)
    ideal = max(1, (target_ctas + base_ctas - 1) // max(1, base_ctas))
    return max(1, min(ideal, max_by_tiles, 32))


def compress_kv(kv: torch.Tensor, prob_bits: int = 10) -> CompressedKV:
    kv = kv.contiguous()
    raw_lo, ans_blob, ans_offsets, dec_lut = _C.ans_compress_kv(kv, prob_bits)
    B, H_kv, S_kv, D = kv.shape
    return CompressedKV(
        raw_lo=raw_lo,
        ans_blob=ans_blob,
        ans_offsets=ans_offsets,
        dec_lut=dec_lut,
        B=B,
        H_kv=H_kv,
        S_kv=S_kv,
        D=D,
        prob_bits=prob_bits,
        version=1,
    )


def decompress_kv(ckv: CompressedKV, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    return _C.ans_decompress_kv(
        ckv.raw_lo,
        ckv.ans_blob,
        ckv.ans_offsets,
        ckv.dec_lut,
        ckv.S_kv,
        ckv.prob_bits,
        out,
    )


def compress_kv_v3(kv: torch.Tensor, prob_bits: int = 10) -> CompressedKV:
    kv = kv.contiguous()
    raw_lo, ans_blob, ans_offsets, dec_lut = _C.ans_compress_kv_v3(kv, prob_bits)
    B, H_kv, S_kv, D = kv.shape
    return CompressedKV(
        raw_lo=raw_lo,
        ans_blob=ans_blob,
        ans_offsets=ans_offsets,
        dec_lut=dec_lut,
        B=B,
        H_kv=H_kv,
        S_kv=S_kv,
        D=D,
        prob_bits=prob_bits,
        version=3,
    )


def decompress_kv_v3(ckv: CompressedKV, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    return _C.ans_decompress_kv_v3(
        ckv.raw_lo,
        ckv.ans_blob,
        ckv.ans_offsets,
        ckv.dec_lut,
        ckv.S_kv,
        ckv.prob_bits,
        out,
    )


def uncompressed_fa2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    if num_splits is None:
        num_splits = auto_num_splits(q.size(0), q.size(1), q.size(2), k.size(2), causal)
    return _C.uncompressed_fa2(q, k, v, causal, num_splits)


def uncompressed_fa2_gqa_v3(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    if num_splits is None:
        G = q.size(1) // k.size(1)
        num_splits = auto_num_splits_gqa(q.size(0), k.size(1), q.size(2), k.size(2), G)
    return _C.uncompressed_fa2_gqa_v3(q, k, v, causal, num_splits)


def _dispatch_fused(
    fn,
    q: torch.Tensor,
    ck: CompressedKV,
    cv: CompressedKV,
    causal: bool,
    num_splits: Optional[int],
    is_gqa_v3: bool,
) -> torch.Tensor:
    assert ck.S_kv == cv.S_kv and ck.prob_bits == cv.prob_bits
    q = q.contiguous()
    if num_splits is None:
        if is_gqa_v3:
            G = q.size(1) // ck.H_kv
            num_splits = auto_num_splits_gqa(q.size(0), ck.H_kv, q.size(2), ck.S_kv, G)
        else:
            num_splits = auto_num_splits(q.size(0), q.size(1), q.size(2), ck.S_kv, causal)
    return fn(
        q,
        ck.raw_lo,
        ck.ans_blob,
        ck.ans_offsets,
        ck.dec_lut,
        cv.raw_lo,
        cv.ans_blob,
        cv.ans_offsets,
        cv.dec_lut,
        ck.S_kv,
        ck.prob_bits,
        causal,
        num_splits,
    )


def fused_ans_fa2_seq(
    q: torch.Tensor,
    ck: CompressedKV,
    cv: CompressedKV,
    causal: bool = True,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    return _dispatch_fused(_C.fused_ans_fa2_seq, q, ck, cv, causal, num_splits, False)


def fused_ans_fa2_ws(
    q: torch.Tensor,
    ck: CompressedKV,
    cv: CompressedKV,
    causal: bool = True,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    return _dispatch_fused(_C.fused_ans_fa2_ws, q, ck, cv, causal, num_splits, False)


def fused_ans_fa2_v3_seq(
    q: torch.Tensor,
    ck: CompressedKV,
    cv: CompressedKV,
    causal: bool = True,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    assert ck.version == 3 and cv.version == 3, "v3 kernel requires compress_kv_v3"
    return _dispatch_fused(_C.fused_ans_fa2_v3_seq, q, ck, cv, causal, num_splits, True)


def fused_ans_fa2_v3_ws(
    q: torch.Tensor,
    ck: CompressedKV,
    cv: CompressedKV,
    causal: bool = True,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    assert ck.version == 3 and cv.version == 3, "v3 kernel requires compress_kv_v3"
    return _dispatch_fused(_C.fused_ans_fa2_v3_ws, q, ck, cv, causal, num_splits, True)


def compress_kv_v3_fast(kv: torch.Tensor, prob_bits: int = 10) -> CompressedKV:
    kv = kv.contiguous()
    raw_lo, ans_blob, ans_offsets, dec_lut = _C.ans_compress_kv_v3_fast(kv, prob_bits)
    B, H_kv, S_kv, D = kv.shape
    return CompressedKV(
        raw_lo=raw_lo,
        ans_blob=ans_blob,
        ans_offsets=ans_offsets,
        dec_lut=dec_lut,
        B=B,
        H_kv=H_kv,
        S_kv=S_kv,
        D=D,
        prob_bits=prob_bits,
        version=3,
        is_pooled=False,
    )


def compress_kv_v3_fast_pool(
    kv: torch.Tensor,
    pool: CompressScratchPool,
    prob_bits: int = 10,
) -> CompressedKV:
    kv = kv.contiguous()
    B, H_kv, S_kv, D = kv.shape
    pool.ensure_capacity(B, H_kv, S_kv, prob_bits)
    raw_lo, ans_blob, ans_offsets, dec_lut = _C.ans_compress_kv_v3_fast_pool(
        kv,
        prob_bits,
        pool.gmem_hist,
        pool.dec_lut,
        pool.enc_pdf,
        pool.enc_cdf,
        pool.enc_rcp_mul,
        pool.enc_rcp_shift,
        pool.raw_lo,
        pool.word_counts,
        pool.ans_offsets,
        pool.scratch_blob,
        pool.ans_blob_buf,
    )
    return CompressedKV(
        raw_lo=raw_lo,
        ans_blob=ans_blob,
        ans_offsets=ans_offsets,
        dec_lut=dec_lut,
        B=B,
        H_kv=H_kv,
        S_kv=S_kv,
        D=D,
        prob_bits=prob_bits,
        version=3,
        is_pooled=True,
    )


def decompress_to_paged_kv(
    ckv: CompressedKV,
    block_table: torch.Tensor,
    paged_kv: torch.Tensor,
) -> torch.Tensor:
    assert ckv.version == 3, "decompress_to_paged_kv requires v3 ILP=2 CompressedKV"
    return _C.ans_decompress_to_paged_kv(
        ckv.raw_lo,
        ckv.ans_blob,
        ckv.ans_offsets,
        ckv.dec_lut,
        block_table.contiguous(),
        paged_kv,
        ckv.S_kv,
        ckv.prob_bits,
    )


def scatter_to_paged_kv(
    kv_in: torch.Tensor,
    block_table: torch.Tensor,
    paged_kv: torch.Tensor,
) -> torch.Tensor:
    return _C.scatter_to_paged_kv(kv_in.contiguous(), block_table.contiguous(), paged_kv)


def uncompressed_fa2_gqa_v3_partial(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out_part: torch.Tensor,
    lse_part: torch.Tensor,
    causal: bool = True,
    num_splits: int = 2,
) -> None:
    _C.uncompressed_fa2_gqa_v3_partial(
        q.contiguous(), k.contiguous(), v.contiguous(), out_part, lse_part, causal, num_splits
    )


def fused_ans_fa2_v3_ws_partial(
    q: torch.Tensor,
    ck: CompressedKV,
    cv: CompressedKV,
    out_part: torch.Tensor,
    lse_part: torch.Tensor,
    causal: bool = True,
    num_splits: int = 2,
) -> None:
    assert ck.version == 3 and cv.version == 3 and ck.S_kv == cv.S_kv and ck.prob_bits == cv.prob_bits
    _C.fused_ans_fa2_v3_ws_partial(
        q.contiguous(),
        ck.raw_lo,
        ck.ans_blob,
        ck.ans_offsets,
        ck.dec_lut,
        cv.raw_lo,
        cv.ans_blob,
        cv.ans_offsets,
        cv.dec_lut,
        out_part,
        lse_part,
        ck.S_kv,
        ck.prob_bits,
        causal,
        num_splits,
    )


def online_softmax_merge(
    out_part: torch.Tensor,
    lse_part: torch.Tensor,
    out_acc: torch.Tensor,
    lse_acc: torch.Tensor,
) -> None:
    _C.online_softmax_merge(out_part, lse_part, out_acc, lse_acc)


def compress_u8_fast(data: torch.Tensor, prob_bits: int = 10) -> CompressedU8:
    orig_dtype = data.dtype
    u8 = data.contiguous().view(torch.uint8)
    _, ans_blob, ans_offsets, dec_lut = _C.ans_compress_u8_fast(u8, prob_bits)
    B, H_kv, S_kv, D = u8.shape
    return CompressedU8(
        ans_blob=ans_blob,
        ans_offsets=ans_offsets,
        dec_lut=dec_lut,
        B=B,
        H_kv=H_kv,
        S_kv=S_kv,
        D=D,
        prob_bits=prob_bits,
        orig_dtype=orig_dtype,
        is_pooled=False,
    )


def compress_u8_fast_pool(
    data: torch.Tensor,
    pool: CompressScratchPool,
    prob_bits: int = 10,
) -> CompressedU8:
    orig_dtype = data.dtype
    u8 = data.contiguous().view(torch.uint8)
    B, H_kv, S_kv, D = u8.shape
    pool.ensure_capacity(B, H_kv, S_kv, prob_bits)
    _, ans_blob, ans_offsets, dec_lut = _C.ans_compress_u8_fast_pool(
        u8,
        prob_bits,
        pool.gmem_hist,
        pool.dec_lut,
        pool.enc_pdf,
        pool.enc_cdf,
        pool.enc_rcp_mul,
        pool.enc_rcp_shift,
        pool.raw_lo,
        pool.word_counts,
        pool.ans_offsets,
        pool.scratch_blob,
        pool.ans_blob_buf,
    )
    return CompressedU8(
        ans_blob=ans_blob,
        ans_offsets=ans_offsets,
        dec_lut=dec_lut,
        B=B,
        H_kv=H_kv,
        S_kv=S_kv,
        D=D,
        prob_bits=prob_bits,
        orig_dtype=orig_dtype,
        is_pooled=True,
    )


def decompress_u8_ilp2(
    cu8: CompressedU8,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    out_u8_arg = None if out is None else out.contiguous().view(torch.uint8)
    decoded_u8 = _C.ans_decompress_u8_ilp2(
        cu8.ans_blob,
        cu8.ans_offsets,
        cu8.dec_lut,
        cu8.S_kv,
        cu8.prob_bits,
        out_u8_arg,
    )
    return decoded_u8.view(cu8.orig_dtype)


@dataclass
class CompressedBP4:
    base_exp: torch.Tensor
    raw_lo: torch.Tensor
    exp4_packed: torch.Tensor
    outlier_exps: torch.Tensor
    outlier_offsets: torch.Tensor
    B: int
    H_kv: int
    S_kv: int
    D: int

    @property
    def raw_bytes(self) -> int:
        return self.B * self.H_kv * self.S_kv * self.D * 2

    @property
    def outlier_count(self) -> int:
        return int(self.outlier_offsets[-1].item())

    @property
    def outlier_rate(self) -> float:
        return self.outlier_count / max(1, self.B * self.H_kv * self.S_kv * self.D)

    @property
    def compressed_bytes(self) -> int:
        return (
            self.base_exp.numel() * self.base_exp.element_size()
            + self.raw_lo.numel() * self.raw_lo.element_size()
            + self.exp4_packed.numel() * self.exp4_packed.element_size()
            + self.outlier_count
            + self.outlier_offsets.numel() * self.outlier_offsets.element_size()
        )

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / max(1, self.compressed_bytes)


@dataclass
class CompressedBP3:
    base_exp: torch.Tensor
    sign_exp4: torch.Tensor
    mant7: torch.Tensor
    outlier_exps: torch.Tensor
    outlier_offsets: torch.Tensor
    B: int
    H_kv: int
    S_kv: int
    D: int

    @property
    def raw_bytes(self) -> int:
        return self.B * self.H_kv * self.S_kv * self.D * 2

    @property
    def outlier_count(self) -> int:
        return int(self.outlier_offsets[-1].item())

    @property
    def outlier_rate(self) -> float:
        return self.outlier_count / max(1, self.B * self.H_kv * self.S_kv * self.D)

    @property
    def compressed_bytes(self) -> int:
        return (
            self.base_exp.numel() * self.base_exp.element_size()
            + self.sign_exp4.numel() * self.sign_exp4.element_size()
            + self.mant7.numel() * self.mant7.element_size()
            + self.outlier_count
            + self.outlier_offsets.numel() * self.outlier_offsets.element_size()
        )

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / max(1, self.compressed_bytes)


def auto_num_splits_decode_reg(
    B: int,
    H_kv: int,
    S_kv: int,
    G: int = 4,
    is_bp3: bool = False,
) -> int:
    """Multi-wave cost-optimal Split-KV count avoiding partial tail waves."""
    num_kv_tiles = (S_kv + 63) // 64
    if num_kv_tiles <= 2:
        return 1
    use_q_split = (G == 8) and (B * H_kv <= 16)
    q_groups = 2 if use_q_split else 1
    if G == 8 and not use_q_split:
        ctas_per_sm = 3
    elif is_bp3 and G >= 4:
        ctas_per_sm = 4
    else:
        ctas_per_sm = 5
    base_ctas = max(1, B * H_kv * q_groups)
    sm_count = _get_sm_count()
    max_wave = max(1, sm_count * ctas_per_sm)

    min_tiles = 16 if base_ctas >= sm_count else 4
    max_s = max(1, min(num_kv_tiles // min_tiles, 96))
    if base_ctas >= sm_count:
        max_s = min(max_s, 4)

    H_q = H_kv * G
    best_s = 1
    best_cost = float("inf")
    for s in range(1, max_s + 1):
        total_ctas = base_ctas * s
        full_waves = total_ctas // max_wave
        rem = total_ctas % max_wave
        eff_waves = full_waves + (0.0 if rem == 0 else (0.35 + 0.65 * (rem / max_wave)))
        tiles_per_split = (num_kv_tiles + s - 1) // s
        combine = 0.0 if s == 1 else (1.5 + 0.04 * (B * H_q * s) / max_wave + 0.015 * s * eff_waves * tiles_per_split)
        cost = eff_waves * tiles_per_split + combine
        if cost < best_cost:
            best_cost = cost
            best_s = s
    return best_s


def uncompressed_decode_reg(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    if num_splits is None:
        num_splits = auto_num_splits_decode_reg(
            q.size(0), k.size(1), k.size(2), G=(q.size(1) // k.size(1)), is_bp3=False
        )
    return _C.uncompressed_decode_reg(q, k, v, num_splits)


def fused_rans_decode_reg(
    q: torch.Tensor,
    ck: CompressedKV,
    cv: CompressedKV,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    assert ck.version == 3 and cv.version == 3 and ck.S_kv == cv.S_kv and ck.prob_bits == cv.prob_bits
    q = q.contiguous()
    if num_splits is None:
        num_splits = auto_num_splits_decode_reg(
            q.size(0), ck.H_kv, ck.S_kv, G=(q.size(1) // ck.H_kv), is_bp3=True
        )
    return _C.fused_rans_decode_reg(
        q,
        ck.raw_lo,
        ck.ans_blob,
        ck.ans_offsets,
        ck.dec_lut,
        cv.raw_lo,
        cv.ans_blob,
        cv.ans_offsets,
        cv.dec_lut,
        ck.S_kv,
        ck.prob_bits,
        num_splits,
    )


def compress_bp4(kv: torch.Tensor) -> CompressedBP4:
    kv = kv.contiguous()
    B, H_kv, S_kv, D = kv.shape
    base_exp, raw_lo, exp4_packed, outlier_exps, outlier_offsets = _C.bp4_compress(kv)
    return CompressedBP4(
        base_exp=base_exp,
        raw_lo=raw_lo,
        exp4_packed=exp4_packed,
        outlier_exps=outlier_exps,
        outlier_offsets=outlier_offsets,
        B=B,
        H_kv=H_kv,
        S_kv=S_kv,
        D=D,
    )


def decompress_bp4(cbp4: CompressedBP4, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    return _C.bp4_decompress(
        cbp4.base_exp,
        cbp4.raw_lo,
        cbp4.exp4_packed,
        cbp4.outlier_exps,
        cbp4.outlier_offsets,
        cbp4.S_kv,
        out,
    )


def fused_bp4_decode_reg(
    q: torch.Tensor,
    ck: Union[CompressedBP4, "CompressedBP4Fast"],
    cv: Union[CompressedBP4, "CompressedBP4Fast"],
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    assert ck.S_kv == cv.S_kv and ck.B == cv.B and ck.H_kv == cv.H_kv
    q = q.contiguous()
    if num_splits is None:
        num_splits = auto_num_splits_decode_reg(
            q.size(0),
            ck.H_kv,
            ck.S_kv,
            G=(q.size(1) // ck.H_kv),
            is_bp3=False,
        )
    packed_meta = isinstance(ck, CompressedBP4Fast)
    assert packed_meta == isinstance(cv, CompressedBP4Fast)
    km = ck.outlier_meta if packed_meta else ck.outlier_offsets
    vm = cv.outlier_meta if packed_meta else cv.outlier_offsets
    return _C.fused_bp4_decode_reg(
        q,
        ck.base_exp,
        ck.raw_lo,
        ck.exp4_packed,
        ck.outlier_exps,
        km,
        cv.base_exp,
        cv.raw_lo,
        cv.exp4_packed,
        cv.outlier_exps,
        vm,
        ck.S_kv,
        num_splits,
        packed_meta,
    )


def compress_bp3(kv: torch.Tensor) -> CompressedBP3:
    kv = kv.contiguous()
    B, H_kv, S_kv, D = kv.shape
    base_exp, sign_exp4, mant7, outlier_exps, outlier_offsets = _C.bp3_compress(kv)
    return CompressedBP3(
        base_exp=base_exp,
        sign_exp4=sign_exp4,
        mant7=mant7,
        outlier_exps=outlier_exps,
        outlier_offsets=outlier_offsets,
        B=B,
        H_kv=H_kv,
        S_kv=S_kv,
        D=D,
    )


def decompress_bp3(cbp3: CompressedBP3, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    return _C.bp3_decompress(
        cbp3.base_exp,
        cbp3.sign_exp4,
        cbp3.mant7,
        cbp3.outlier_exps,
        cbp3.outlier_offsets,
        cbp3.S_kv,
        out,
    )


def fused_bp3_decode_reg(
    q: torch.Tensor,
    ck: Union[CompressedBP3, "CompressedBP3Fast"],
    cv: Union[CompressedBP3, "CompressedBP3Fast"],
    selected_tiles: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    assert ck.S_kv == cv.S_kv and ck.B == cv.B and ck.H_kv == cv.H_kv
    q = q.contiguous()
    if num_splits is None:
        eff_tokens = ck.S_kv if selected_tiles is None else int(selected_tiles.size(-1)) * 64
        num_splits = auto_num_splits_decode_reg(
            q.size(0),
            ck.H_kv,
            eff_tokens,
            G=(q.size(1) // ck.H_kv),
            is_bp3=True,
        )
    sel_arg = None if selected_tiles is None else selected_tiles.contiguous()
    packed_meta = isinstance(ck, CompressedBP3Fast)
    assert packed_meta == isinstance(cv, CompressedBP3Fast)
    km = ck.outlier_meta if packed_meta else ck.outlier_offsets
    vm = cv.outlier_meta if packed_meta else cv.outlier_offsets
    return _C.fused_bp3_decode_reg(
        q,
        ck.base_exp,
        ck.sign_exp4,
        ck.mant7,
        ck.outlier_exps,
        km,
        cv.base_exp,
        cv.sign_exp4,
        cv.mant7,
        cv.outlier_exps,
        vm,
        sel_arg,
        ck.S_kv,
        num_splits,
        packed_meta,
    )


def score_bp3_pages(q: torch.Tensor, ck: Union[CompressedBP3, "CompressedBP3Fast"]) -> torch.Tensor:
    packed_meta = isinstance(ck, CompressedBP3Fast)
    km = ck.outlier_meta if packed_meta else ck.outlier_offsets
    return _C.bp3_score_pages(
        q.contiguous(),
        ck.base_exp,
        ck.sign_exp4,
        ck.outlier_exps,
        km,
        ck.S_kv,
        packed_meta,
    )


def progressive_bp3_decode_reg(
    q: torch.Tensor,
    ck: Union[CompressedBP3, "CompressedBP3Fast"],
    cv: Union[CompressedBP3, "CompressedBP3Fast"],
    topk_ratio: float = 0.25,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    num_tiles = (ck.S_kv + 63) // 64
    k_sel = max(1, min(num_tiles, int(round(num_tiles * topk_ratio))))
    if k_sel >= num_tiles:
        return fused_bp3_decode_reg(q, ck, cv, selected_tiles=None, num_splits=num_splits)
    page_scores = score_bp3_pages(q, ck)
    _, top_idx = torch.topk(page_scores, k=k_sel, dim=-1, sorted=False)
    sel = top_idx.to(torch.int32).contiguous()
    return fused_bp3_decode_reg(q, ck, cv, selected_tiles=sel, num_splits=num_splits)


@dataclass
class ANSLayerTables:
    dec_lut: torch.Tensor
    enc_pdf: torch.Tensor
    enc_cdf: torch.Tensor
    enc_rcp_mul: torch.Tensor
    enc_rcp_shift: torch.Tensor
    prob_bits: int


class ANSV4ScratchPool:
    """Reusable GPU workspace for zero-sync 64-row ILP=4 per-layer rANS compression."""

    MAX_WORDS_PER_TILE = 8448

    def __init__(
        self,
        B: int,
        H_kv: int,
        S_kv: int,
        prob_bits: int = 10,
        device: str = "cuda",
    ):
        self.device = torch.device(device)
        self.cap_tiles = 0
        self.cap_prob_bits = 0
        self.ensure_capacity(B, H_kv, S_kv, prob_bits)

    def ensure_capacity(self, B: int, H_kv: int, S_kv: int, prob_bits: int) -> None:
        num_tiles = (S_kv + 63) // 64
        total_tiles = B * H_kv * num_tiles
        if total_tiles <= self.cap_tiles and prob_bits <= self.cap_prob_bits:
            return
        self.cap_tiles = max(self.cap_tiles, total_tiles)
        self.cap_prob_bits = max(self.cap_prob_bits, prob_bits)

        i32 = {"dtype": torch.int32, "device": self.device}
        i64 = {"dtype": torch.int64, "device": self.device}
        i16 = {"dtype": torch.int16, "device": self.device}

        self.gmem_hist_u64 = torch.empty(256, **i64)
        self.dec_lut = torch.empty(1 << self.cap_prob_bits, **i32)
        self.enc_pdf = torch.empty(256, **i32)
        self.enc_cdf = torch.empty(256, **i32)
        self.enc_rcp_mul = torch.empty(256, **i32)
        self.enc_rcp_shift = torch.empty(256, **i32)
        self.raw_lo = torch.empty(self.cap_tiles * 64 * 32, **i32)
        self.ans_blob_buf = torch.empty(self.cap_tiles * self.MAX_WORDS_PER_TILE, **i16)
        self.ans_meta = torch.empty(self.cap_tiles, **i64)
        self.cursor = torch.empty(1, **i64)


@dataclass
class CompressedKVV4:
    raw_lo: torch.Tensor
    ans_blob: torch.Tensor
    ans_meta: torch.Tensor
    dec_lut: torch.Tensor
    cursor: torch.Tensor
    B: int
    H_kv: int
    S_kv: int
    D: int
    prob_bits: int
    is_trimmed: bool = False

    @property
    def raw_bytes(self) -> int:
        return self.B * self.H_kv * self.S_kv * self.D * 2

    @property
    def compressed_bytes(self) -> int:
        blob_words = self.ans_blob.numel() if self.is_trimmed else int(self.cursor.item())
        return (
            self.raw_lo.numel() * self.raw_lo.element_size()
            + blob_words * self.ans_blob.element_size()
            + self.ans_meta.numel() * self.ans_meta.element_size()
            + self.dec_lut.numel() * self.dec_lut.element_size()
        )

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / max(1, self.compressed_bytes)

    def trimmed_clone(self) -> "CompressedKVV4":
        blob_words = max(1, int(self.cursor.item()))
        return CompressedKVV4(
            raw_lo=self.raw_lo.clone(),
            ans_blob=self.ans_blob[:blob_words].clone(),
            ans_meta=self.ans_meta.clone(),
            dec_lut=self.dec_lut.clone(),
            cursor=self.cursor.clone(),
            B=self.B,
            H_kv=self.H_kv,
            S_kv=self.S_kv,
            D=self.D,
            prob_bits=self.prob_bits,
            is_trimmed=True,
        )


def calibrate_ans_v4_layer(kv: torch.Tensor, prob_bits: int = 10) -> ANSLayerTables:
    kv = kv.contiguous()
    dec_lut, enc_pdf, enc_cdf, enc_rcp_mul, enc_rcp_shift = _C.ans_calibrate_v4_layer(kv, prob_bits)
    return ANSLayerTables(
        dec_lut=dec_lut,
        enc_pdf=enc_pdf,
        enc_cdf=enc_cdf,
        enc_rcp_mul=enc_rcp_mul,
        enc_rcp_shift=enc_rcp_shift,
        prob_bits=prob_bits,
    )


def compress_kv_v4_layer_pool(
    kv: torch.Tensor,
    pool: ANSV4ScratchPool,
    prob_bits: int = 10,
    tables: Optional[ANSLayerTables] = None,
) -> CompressedKVV4:
    kv = kv.contiguous()
    B, H_kv, S_kv, D = kv.shape
    pool.ensure_capacity(B, H_kv, S_kv, prob_bits)
    if tables is None:
        raw_lo, ans_blob, ans_meta, dec_lut, cursor = _C.ans_compress_v4_layer_pool(
            kv,
            prob_bits,
            True,
            pool.gmem_hist_u64,
            pool.dec_lut,
            pool.enc_pdf,
            pool.enc_cdf,
            pool.enc_rcp_mul,
            pool.enc_rcp_shift,
            pool.raw_lo,
            pool.ans_blob_buf,
            pool.ans_meta,
            pool.cursor,
        )
    else:
        assert tables.prob_bits == prob_bits
        raw_lo, ans_blob, ans_meta, dec_lut, cursor = _C.ans_compress_v4_layer_pool(
            kv,
            prob_bits,
            False,
            pool.gmem_hist_u64,
            tables.dec_lut,
            tables.enc_pdf,
            tables.enc_cdf,
            tables.enc_rcp_mul,
            tables.enc_rcp_shift,
            pool.raw_lo,
            pool.ans_blob_buf,
            pool.ans_meta,
            pool.cursor,
        )
    return CompressedKVV4(
        raw_lo=raw_lo,
        ans_blob=ans_blob,
        ans_meta=ans_meta,
        dec_lut=dec_lut,
        cursor=cursor,
        B=B,
        H_kv=H_kv,
        S_kv=S_kv,
        D=D,
        prob_bits=prob_bits,
        is_trimmed=False,
    )


def decompress_kv_v4_layer(ckv4: CompressedKVV4, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    return _C.ans_decompress_v4_layer(
        ckv4.raw_lo,
        ckv4.ans_blob,
        ckv4.ans_meta,
        ckv4.dec_lut,
        ckv4.B,
        ckv4.H_kv,
        ckv4.S_kv,
        ckv4.prob_bits,
        out,
    )


class BPScratchPool:
    """Reusable GPU workspace for zero-sync 1-pass atomic BP4 / BP3 compression."""

    def __init__(self, B: int, H_kv: int, S_kv: int, mode: str = "bp4", device: str = "cuda"):
        assert mode in ("bp4", "bp3")
        self.mode = mode
        self.device = torch.device(device)
        self.cap_tiles = 0
        self.cap_wt = 0
        self.ensure_capacity(B, H_kv, S_kv)

    def ensure_capacity(self, B: int, H_kv: int, S_kv: int) -> None:
        num_tiles = (S_kv + 63) // 64
        total_tiles = B * H_kv * num_tiles
        total_wt = total_tiles * 4
        if total_tiles <= self.cap_tiles and total_wt <= self.cap_wt:
            return
        self.cap_tiles = max(self.cap_tiles, total_tiles)
        self.cap_wt = max(self.cap_wt, total_wt)

        i32 = {"dtype": torch.int32, "device": self.device}
        i64 = {"dtype": torch.int64, "device": self.device}
        u8 = {"dtype": torch.uint8, "device": self.device}

        self.base_exp = torch.empty(self.cap_tiles * 32, **i32)
        if self.mode == "bp4":
            self.t1 = torch.empty(self.cap_wt * 4 * 32 * 4, **i32)
            self.t2 = torch.empty(self.cap_wt * 4 * 32 * 2, **i32)
        else:
            self.t1 = torch.empty(self.cap_wt * 2 * 32 * 4, **i32)
            self.t2 = torch.empty(self.cap_wt * 2 * 7 * 32, **i32)
        self.outlier_exps_buf = torch.empty(max(1, self.cap_wt * 2048), **u8)
        self.outlier_meta = torch.empty(self.cap_wt, **i64)
        self.cursor = torch.empty(1, **i64)


@dataclass
class CompressedBP4Fast:
    base_exp: torch.Tensor
    raw_lo: torch.Tensor
    exp4_packed: torch.Tensor
    outlier_exps: torch.Tensor
    outlier_meta: torch.Tensor
    cursor: torch.Tensor
    B: int
    H_kv: int
    S_kv: int
    D: int
    is_trimmed: bool = False

    @property
    def raw_bytes(self) -> int:
        return self.B * self.H_kv * self.S_kv * self.D * 2

    @property
    def outlier_count(self) -> int:
        return int(self.cursor.item())

    @property
    def outlier_rate(self) -> float:
        return self.outlier_count / max(1, self.B * self.H_kv * self.S_kv * self.D)

    @property
    def compressed_bytes(self) -> int:
        return (
            self.base_exp.numel() * self.base_exp.element_size()
            + self.raw_lo.numel() * self.raw_lo.element_size()
            + self.exp4_packed.numel() * self.exp4_packed.element_size()
            + self.outlier_count
            + self.outlier_meta.numel() * self.outlier_meta.element_size()
        )

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / max(1, self.compressed_bytes)

    def trimmed_clone(self) -> "CompressedBP4Fast":
        n_out = max(1, int(self.cursor.item()))
        return CompressedBP4Fast(
            base_exp=self.base_exp.clone(),
            raw_lo=self.raw_lo.clone(),
            exp4_packed=self.exp4_packed.clone(),
            outlier_exps=self.outlier_exps[:n_out].clone(),
            outlier_meta=self.outlier_meta.clone(),
            cursor=self.cursor.clone(),
            B=self.B,
            H_kv=self.H_kv,
            S_kv=self.S_kv,
            D=self.D,
            is_trimmed=True,
        )


@dataclass
class CompressedBP3Fast:
    base_exp: torch.Tensor
    sign_exp4: torch.Tensor
    mant7: torch.Tensor
    outlier_exps: torch.Tensor
    outlier_meta: torch.Tensor
    cursor: torch.Tensor
    B: int
    H_kv: int
    S_kv: int
    D: int
    is_trimmed: bool = False

    @property
    def raw_bytes(self) -> int:
        return self.B * self.H_kv * self.S_kv * self.D * 2

    @property
    def outlier_count(self) -> int:
        return int(self.cursor.item())

    @property
    def outlier_rate(self) -> float:
        return self.outlier_count / max(1, self.B * self.H_kv * self.S_kv * self.D)

    @property
    def compressed_bytes(self) -> int:
        return (
            self.base_exp.numel() * self.base_exp.element_size()
            + self.sign_exp4.numel() * self.sign_exp4.element_size()
            + self.mant7.numel() * self.mant7.element_size()
            + self.outlier_count
            + self.outlier_meta.numel() * self.outlier_meta.element_size()
        )

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / max(1, self.compressed_bytes)

    def trimmed_clone(self) -> "CompressedBP3Fast":
        n_out = max(1, int(self.cursor.item()))
        return CompressedBP3Fast(
            base_exp=self.base_exp.clone(),
            sign_exp4=self.sign_exp4.clone(),
            mant7=self.mant7.clone(),
            outlier_exps=self.outlier_exps[:n_out].clone(),
            outlier_meta=self.outlier_meta.clone(),
            cursor=self.cursor.clone(),
            B=self.B,
            H_kv=self.H_kv,
            S_kv=self.S_kv,
            D=self.D,
            is_trimmed=True,
        )


def compress_bp4_fast_pool(kv: torch.Tensor, pool: BPScratchPool) -> CompressedBP4Fast:
    assert pool.mode == "bp4"
    kv = kv.contiguous()
    B, H_kv, S_kv, D = kv.shape
    pool.ensure_capacity(B, H_kv, S_kv)
    base_exp, raw_lo, exp4_packed, out_exps, out_meta, cursor = _C.bp4_compress_atomic_pool(
        kv,
        pool.base_exp,
        pool.t1,
        pool.t2,
        pool.outlier_exps_buf,
        pool.outlier_meta,
        pool.cursor,
    )
    return CompressedBP4Fast(
        base_exp=base_exp,
        raw_lo=raw_lo,
        exp4_packed=exp4_packed,
        outlier_exps=out_exps,
        outlier_meta=out_meta,
        cursor=cursor,
        B=B,
        H_kv=H_kv,
        S_kv=S_kv,
        D=D,
        is_trimmed=False,
    )


def decompress_bp4_fast(cbp4: CompressedBP4Fast, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    return _C.bp4_decompress_meta(
        cbp4.base_exp,
        cbp4.raw_lo,
        cbp4.exp4_packed,
        cbp4.outlier_exps,
        cbp4.outlier_meta,
        cbp4.S_kv,
        out,
    )


def compress_bp3_fast_pool(kv: torch.Tensor, pool: BPScratchPool) -> CompressedBP3Fast:
    assert pool.mode == "bp3"
    kv = kv.contiguous()
    B, H_kv, S_kv, D = kv.shape
    pool.ensure_capacity(B, H_kv, S_kv)
    base_exp, sign_exp4, mant7, out_exps, out_meta, cursor = _C.bp3_compress_atomic_pool(
        kv,
        pool.base_exp,
        pool.t1,
        pool.t2,
        pool.outlier_exps_buf,
        pool.outlier_meta,
        pool.cursor,
    )
    return CompressedBP3Fast(
        base_exp=base_exp,
        sign_exp4=sign_exp4,
        mant7=mant7,
        outlier_exps=out_exps,
        outlier_meta=out_meta,
        cursor=cursor,
        B=B,
        H_kv=H_kv,
        S_kv=S_kv,
        D=D,
        is_trimmed=False,
    )


def decompress_bp3_fast(cbp3: CompressedBP3Fast, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    return _C.bp3_decompress_meta(
        cbp3.base_exp,
        cbp3.sign_exp4,
        cbp3.mant7,
        cbp3.outlier_exps,
        cbp3.outlier_meta,
        cbp3.S_kv,
        out,
    )


def fused_bp4_fa2_v3_seq(
    q: torch.Tensor,
    ck: Union[CompressedBP4, CompressedBP4Fast],
    cv: Union[CompressedBP4, CompressedBP4Fast],
    causal: bool = True,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    assert ck.S_kv == cv.S_kv and ck.B == cv.B and ck.H_kv == cv.H_kv
    q = q.contiguous()
    if num_splits is None:
        G = q.size(1) // ck.H_kv
        num_splits = auto_num_splits_gqa(q.size(0), ck.H_kv, q.size(2), ck.S_kv, G)
    packed_meta = isinstance(ck, CompressedBP4Fast)
    assert packed_meta == isinstance(cv, CompressedBP4Fast)
    km = ck.outlier_meta if packed_meta else ck.outlier_offsets
    vm = cv.outlier_meta if packed_meta else cv.outlier_offsets
    return _C.fused_bp4_fa2_v3_seq(
        q,
        ck.base_exp, ck.raw_lo, ck.exp4_packed, ck.outlier_exps, km,
        cv.base_exp, cv.raw_lo, cv.exp4_packed, cv.outlier_exps, vm,
        ck.S_kv, packed_meta, causal, num_splits,
    )


def fused_bp4_fa2_v3_ws(
    q: torch.Tensor,
    ck: Union[CompressedBP4, CompressedBP4Fast],
    cv: Union[CompressedBP4, CompressedBP4Fast],
    causal: bool = True,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    assert ck.S_kv == cv.S_kv and ck.B == cv.B and ck.H_kv == cv.H_kv
    q = q.contiguous()
    if num_splits is None:
        G = q.size(1) // ck.H_kv
        num_splits = auto_num_splits_gqa(q.size(0), ck.H_kv, q.size(2), ck.S_kv, G)
    packed_meta = isinstance(ck, CompressedBP4Fast)
    assert packed_meta == isinstance(cv, CompressedBP4Fast)
    km = ck.outlier_meta if packed_meta else ck.outlier_offsets
    vm = cv.outlier_meta if packed_meta else cv.outlier_offsets
    return _C.fused_bp4_fa2_v3_ws(
        q,
        ck.base_exp, ck.raw_lo, ck.exp4_packed, ck.outlier_exps, km,
        cv.base_exp, cv.raw_lo, cv.exp4_packed, cv.outlier_exps, vm,
        ck.S_kv, packed_meta, causal, num_splits,
    )


def fused_bp3_fa2_v3_ws(
    q: torch.Tensor,
    ck: Union[CompressedBP3, CompressedBP3Fast],
    cv: Union[CompressedBP3, CompressedBP3Fast],
    causal: bool = True,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    assert ck.S_kv == cv.S_kv and ck.B == cv.B and ck.H_kv == cv.H_kv
    q = q.contiguous()
    if num_splits is None:
        G = q.size(1) // ck.H_kv
        num_splits = auto_num_splits_gqa(q.size(0), ck.H_kv, q.size(2), ck.S_kv, G)
    packed_meta = isinstance(ck, CompressedBP3Fast)
    assert packed_meta == isinstance(cv, CompressedBP3Fast)
    km = ck.outlier_meta if packed_meta else ck.outlier_offsets
    vm = cv.outlier_meta if packed_meta else cv.outlier_offsets
    return _C.fused_bp3_fa2_v3_ws(
        q,
        ck.base_exp, ck.sign_exp4, ck.mant7, ck.outlier_exps, km,
        cv.base_exp, cv.sign_exp4, cv.mant7, cv.outlier_exps, vm,
        ck.S_kv, packed_meta, causal, num_splits,
    )


class Asym3bScratchPool:
    """Reusable GPU workspace for V5 byte-aligned 3-bit HeadBase / PRMT-Dict compression."""

    def __init__(self, B: int, H_kv: int, S_kv: int, is_dict: bool = False, device: str = "cuda"):
        self.is_dict = bool(is_dict)
        self.device = torch.device(device)
        self.cap_bh = 0
        self.cap_wt = 0
        self.ensure_capacity(B, H_kv, S_kv)

    def ensure_capacity(self, B: int, H_kv: int, S_kv: int) -> None:
        num_tiles = (S_kv + 63) // 64
        bh = B * H_kv
        wt = bh * num_tiles * 4
        if bh <= self.cap_bh and wt <= self.cap_wt:
            return
        self.cap_bh = max(self.cap_bh, bh)
        self.cap_wt = max(self.cap_wt, wt)

        i32 = {"dtype": torch.int32, "device": self.device}
        i64 = {"dtype": torch.int64, "device": self.device}
        u8 = {"dtype": torch.uint8, "device": self.device}

        meta_cols = 2 if self.is_dict else 32
        self.head_meta = torch.empty(max(1, self.cap_bh * meta_cols), **i32)
        self.enc_lut = torch.empty(max(1, self.cap_bh * 256) if self.is_dict else 1, **u8)
        self.raw_lo = torch.empty(self.cap_wt * 4 * 32 * 4, **i32)
        self.exp3_packed = torch.empty(self.cap_wt * 2 * 3 * 32, **i32)
        self.outlier_exps_buf = torch.empty(max(1, self.cap_wt * 2048), **i32)
        self.outlier_meta = torch.empty(self.cap_wt, **i64)
        self.cursor = torch.empty(1, **i64)


@dataclass
class CompressedAsym3b:
    head_meta: torch.Tensor
    raw_lo: torch.Tensor
    exp3_packed: torch.Tensor
    outlier_exps: torch.Tensor
    outlier_meta: torch.Tensor
    cursor: torch.Tensor
    B: int
    H_kv: int
    S_kv: int
    D: int
    is_dict: bool
    is_trimmed: bool = False

    @property
    def raw_bytes(self) -> int:
        return self.B * self.H_kv * self.S_kv * self.D * 2

    @property
    def outlier_count(self) -> int:
        return int(self.cursor.item())

    @property
    def outlier_rate(self) -> float:
        return self.outlier_count / max(1, self.B * self.H_kv * self.S_kv * self.D)

    @property
    def compressed_bytes(self) -> int:
        return (
            self.head_meta.numel() * self.head_meta.element_size()
            + self.raw_lo.numel() * self.raw_lo.element_size()
            + self.exp3_packed.numel() * self.exp3_packed.element_size()
            + self.outlier_count * self.outlier_exps.element_size()
            + self.outlier_meta.numel() * self.outlier_meta.element_size()
        )

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / max(1, self.compressed_bytes)

    def trimmed_clone(self) -> "CompressedAsym3b":
        n_out = max(1, int(self.cursor.item()))
        return CompressedAsym3b(
            head_meta=self.head_meta.clone(),
            raw_lo=self.raw_lo.clone(),
            exp3_packed=self.exp3_packed.clone(),
            outlier_exps=self.outlier_exps[:n_out].clone(),
            outlier_meta=self.outlier_meta.clone(),
            cursor=self.cursor.clone(),
            B=self.B,
            H_kv=self.H_kv,
            S_kv=self.S_kv,
            D=self.D,
            is_dict=self.is_dict,
            is_trimmed=True,
        )


def calibrate_bp3_headbase(kv: torch.Tensor) -> torch.Tensor:
    return _C.asym3b_calibrate_headbase(kv.contiguous())


def calibrate_prmt_dict3b(kv: torch.Tensor):
    return _C.asym3b_calibrate_dict3b(kv.contiguous())


def compress_bp3_headbase_pool(
    kv: torch.Tensor,
    pool: Asym3bScratchPool,
    head_meta: Optional[torch.Tensor] = None,
) -> CompressedAsym3b:
    assert not pool.is_dict
    kv = kv.contiguous()
    B, H_kv, S_kv, D = kv.shape
    pool.ensure_capacity(B, H_kv, S_kv)
    calibrate = head_meta is None
    if calibrate:
        hm_arg = pool.head_meta
    else:
        hm_arg = head_meta.expand(B, H_kv, 32).contiguous() if head_meta.size(0) == 1 and B > 1 else head_meta.contiguous()
    hm, rlo, exp3, out_exps, out_meta, cursor = _C.asym3b_compress_atomic_pool(
        kv,
        False,
        calibrate,
        hm_arg,
        pool.enc_lut,
        pool.raw_lo,
        pool.exp3_packed,
        pool.outlier_exps_buf,
        pool.outlier_meta,
        pool.cursor,
    )
    return CompressedAsym3b(
        head_meta=hm,
        raw_lo=rlo,
        exp3_packed=exp3,
        outlier_exps=out_exps,
        outlier_meta=out_meta,
        cursor=cursor,
        B=B,
        H_kv=H_kv,
        S_kv=S_kv,
        D=D,
        is_dict=False,
        is_trimmed=False,
    )


def compress_prmt_dict3b_pool(
    kv: torch.Tensor,
    pool: Asym3bScratchPool,
    head_meta: Optional[torch.Tensor] = None,
    enc_lut: Optional[torch.Tensor] = None,
) -> CompressedAsym3b:
    assert pool.is_dict
    kv = kv.contiguous()
    B, H_kv, S_kv, D = kv.shape
    pool.ensure_capacity(B, H_kv, S_kv)
    calibrate = (head_meta is None) or (enc_lut is None)
    if calibrate:
        hm_arg = pool.head_meta
        lut_arg = pool.enc_lut
    else:
        hm_arg = head_meta.expand(B, H_kv, 2).contiguous() if head_meta.size(0) == 1 and B > 1 else head_meta.contiguous()
        lut_arg = enc_lut.expand(B, H_kv, 256).contiguous() if enc_lut.size(0) == 1 and B > 1 else enc_lut.contiguous()
    hm, rlo, exp3, out_exps, out_meta, cursor = _C.asym3b_compress_atomic_pool(
        kv,
        True,
        calibrate,
        hm_arg,
        lut_arg,
        pool.raw_lo,
        pool.exp3_packed,
        pool.outlier_exps_buf,
        pool.outlier_meta,
        pool.cursor,
    )
    return CompressedAsym3b(
        head_meta=hm,
        raw_lo=rlo,
        exp3_packed=exp3,
        outlier_exps=out_exps,
        outlier_meta=out_meta,
        cursor=cursor,
        B=B,
        H_kv=H_kv,
        S_kv=S_kv,
        D=D,
        is_dict=True,
        is_trimmed=False,
    )


def decompress_asym3b(c3: CompressedAsym3b, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    return _C.asym3b_decompress(
        c3.head_meta,
        c3.raw_lo,
        c3.exp3_packed,
        c3.outlier_exps,
        c3.outlier_meta,
        c3.S_kv,
        c3.is_dict,
        out,
    )


def fused_asym3b_decode_reg(
    q: torch.Tensor,
    ck: CompressedAsym3b,
    cv: CompressedAsym3b,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    assert ck.S_kv == cv.S_kv and ck.B == cv.B and ck.H_kv == cv.H_kv
    q = q.contiguous()
    if num_splits is None:
        num_splits = auto_num_splits_decode_reg(
            q.size(0),
            ck.H_kv,
            ck.S_kv,
            G=(q.size(1) // ck.H_kv),
            is_bp3=False,
        )
    return _C.fused_asym3b_decode_reg(
        q,
        ck.head_meta,
        ck.raw_lo,
        ck.exp3_packed,
        ck.outlier_exps,
        ck.outlier_meta,
        ck.is_dict,
        cv.head_meta,
        cv.raw_lo,
        cv.exp3_packed,
        cv.outlier_exps,
        cv.outlier_meta,
        cv.is_dict,
        ck.S_kv,
        num_splits,
    )


__all__ = [
    "CompressedKV",
    "CompressedU8",
    "CompressScratchPool",
    "CompressedBP4",
    "CompressedBP3",
    "ANSLayerTables",
    "ANSV4ScratchPool",
    "CompressedKVV4",
    "BPScratchPool",
    "CompressedBP4Fast",
    "CompressedBP3Fast",
    "auto_num_splits",
    "auto_num_splits_gqa",
    "auto_num_splits_decode_reg",
    "compress_kv",
    "decompress_kv",
    "compress_kv_v3",
    "decompress_kv_v3",
    "compress_kv_v3_fast",
    "compress_kv_v3_fast_pool",
    "decompress_to_paged_kv",
    "scatter_to_paged_kv",
    "uncompressed_fa2",
    "uncompressed_fa2_gqa_v3",
    "uncompressed_fa2_gqa_v3_partial",
    "fused_ans_fa2_seq",
    "fused_ans_fa2_ws",
    "fused_ans_fa2_v3_seq",
    "fused_ans_fa2_v3_ws",
    "fused_ans_fa2_v3_ws_partial",
    "online_softmax_merge",
    "compress_u8_fast",
    "compress_u8_fast_pool",
    "decompress_u8_ilp2",
    "uncompressed_decode_reg",
    "fused_rans_decode_reg",
    "compress_bp4",
    "decompress_bp4",
    "fused_bp4_decode_reg",
    "compress_bp3",
    "decompress_bp3",
    "fused_bp3_decode_reg",
    "score_bp3_pages",
    "progressive_bp3_decode_reg",
    "calibrate_ans_v4_layer",
    "compress_kv_v4_layer_pool",
    "decompress_kv_v4_layer",
    "compress_bp4_fast_pool",
    "decompress_bp4_fast",
    "compress_bp3_fast_pool",
    "decompress_bp3_fast",
    "fused_bp4_fa2_v3_seq",
    "fused_bp4_fa2_v3_ws",
    "fused_bp3_fa2_v3_ws",
    "Asym3bScratchPool",
    "CompressedAsym3b",
    "calibrate_bp3_headbase",
    "calibrate_prmt_dict3b",
    "compress_bp3_headbase_pool",
    "compress_prmt_dict3b_pool",
    "decompress_asym3b",
    "fused_asym3b_decode_reg",
]

import argparse
import gc
import glob
import heapq
import json
import os
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

CANDIDATE_MODELS: List[Tuple[str, str]] = [
    ("/publicdata/huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct", "Llama-3-8B-Instruct"),
    ("/publicdata/huggingface.co/Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct"),
    ("/dataset_rc_llmrl/base_models_for_ft/qwen3_8b_base", "Qwen3-8B-Base"),
    ("/dataset_rc_llmrl/base_models_for_ft/qwen2_5_7b_base", "Qwen2.5-7B-Base"),
    ("/dataset_rc_llmrl/base_models_for_ft/qwen2_5_3b_base", "Qwen2.5-3B-Base"),
]


def discover_models(max_models: int = 2) -> List[Tuple[str, str]]:
    print("=== CHECKING MODEL DIRECTORIES ===")
    for mount in ("/publicdata", "/dataset_rc_llmrl"):
        if os.path.isdir(mount):
            print(f"[mount OK] {mount}: {sorted(os.listdir(mount))[:12]}")
        else:
            print(f"[mount MISSING] {mount}")

    found: List[Tuple[str, str]] = []
    for path, name in CANDIDATE_MODELS:
        has_dir = os.path.isdir(path)
        has_cfg = os.path.isfile(os.path.join(path, "config.json"))
        has_weights = (
            len(glob.glob(os.path.join(path, "*.safetensors"))) > 0
            or len(glob.glob(os.path.join(path, "*.bin"))) > 0
        )
        print(f"  candidate {name:22s}: dir={has_dir} cfg={has_cfg} weights={has_weights} ({path})")
        if has_dir and has_cfg and has_weights and len(found) < max_models:
            found.append((path, name))
    return found


def build_real_code_prompt(tokenizer: Any, seq_len: int) -> torch.Tensor:
    code_root = Path("/code")
    files: List[Path] = []
    for sub in ("csrc", "ans_fa2", "bench", "tests"):
        d = code_root / sub
        if d.is_dir():
            files.extend(sorted(p for p in d.iterdir() if p.is_file() and p.suffix in (".cu", ".cuh", ".py")))
    chunks: List[str] = []
    total_chars = 0
    for p in files:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        chunks.append(f"// FILE: {p.name}\n{txt}")
        total_chars += len(txt)
        if total_chars > seq_len * 10:
            break
    if not chunks:
        chunks = [
            "Lossless KV-cache compression combines entropy coding with fused GPU attention kernels. " * 256
        ]
    corpus = "\n\n".join(chunks)
    enc = tokenizer(corpus, return_tensors="pt", add_special_tokens=False)
    ids = enc["input_ids"][0]
    if ids.numel() < seq_len:
        reps = (seq_len + ids.numel() - 1) // max(1, ids.numel())
        ids = ids.repeat(reps)
    return ids[:seq_len].unsqueeze(0).to(device="cuda", dtype=torch.long)


def extract_past_kv(pkv: Any, num_layers: int) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    k_list: List[torch.Tensor] = []
    v_list: List[torch.Tensor] = []
    for l in range(num_layers):
        if hasattr(pkv, "layers"):
            layer_obj = pkv.layers[l]
            k_t = layer_obj.keys
            v_t = layer_obj.values
        elif hasattr(pkv, "key_cache"):
            k_t = pkv.key_cache[l]
            v_t = pkv.value_cache[l]
        else:
            k_t, v_t = pkv[l][0], pkv[l][1]
        k_list.append(k_t[0].detach().to(dtype=torch.bfloat16, device="cpu").contiguous())
        v_list.append(v_t[0].detach().to(dtype=torch.bfloat16, device="cpu").contiguous())
    return k_list, v_list


def capture_real_kv_caches(model_path: str, seq_len: int) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=True,
            attn_implementation="sdpa",
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=True,
        )
    model.eval()

    cfg = model.config
    H_q = int(cfg.num_attention_heads)
    H_kv = int(getattr(cfg, "num_key_value_heads", H_q))
    D = int(getattr(cfg, "head_dim", None) or (cfg.hidden_size // H_q))
    num_layers = int(cfg.num_hidden_layers)

    input_ids = build_real_code_prompt(tokenizer, seq_len)

    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers")
    k_pre_list: List[Optional[torch.Tensor]] = [None] * num_layers
    hooks = []
    used_k_norm = False

    def make_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            t = out.detach() if torch.is_tensor(out) else out[0].detach()
            if t.dim() == 4:
                if t.shape[1] == seq_len and t.shape[2] == H_kv and t.shape[3] == D:
                    t = t.permute(0, 2, 1, 3)
                elif t.shape[1] == H_kv and t.shape[2] == seq_len and t.shape[3] == D:
                    pass
                else:
                    return
                k_pre_list[layer_idx] = t[0].to(dtype=torch.bfloat16, device="cpu").contiguous()
            elif t.dim() == 3 and t.shape[1] == seq_len and t.shape[2] == H_kv * D:
                t = t.view(t.shape[0], seq_len, H_kv, D).permute(0, 2, 1, 3)
                k_pre_list[layer_idx] = t[0].to(dtype=torch.bfloat16, device="cpu").contiguous()
            elif t.dim() == 2 and t.shape[0] == seq_len * H_kv and t.shape[1] == D:
                t = t.view(1, seq_len, H_kv, D).permute(0, 2, 1, 3)
                k_pre_list[layer_idx] = t[0].to(dtype=torch.bfloat16, device="cpu").contiguous()

        return _hook

    for l, layer in enumerate(layers):
        attn = layer.self_attn
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            used_k_norm = True
            hooks.append(attn.k_norm.register_forward_hook(make_hook(l)))
        elif hasattr(attn, "k_proj") and attn.k_proj is not None:
            hooks.append(attn.k_proj.register_forward_hook(make_hook(l)))

    with torch.no_grad():
        outputs = model(input_ids=input_ids, use_cache=True)
    for h in hooks:
        h.remove()

    k_post_list, v_list = extract_past_kv(outputs.past_key_values, num_layers)
    for l in range(num_layers):
        assert k_post_list[l].shape == (H_kv, seq_len, D), f"unexpected K shape {k_post_list[l].shape}"
        assert v_list[l].shape == (H_kv, seq_len, D), f"unexpected V shape {v_list[l].shape}"
        if k_pre_list[l] is not None:
            assert k_pre_list[l].shape == (H_kv, seq_len, D), f"unexpected K_pre shape {k_pre_list[l].shape}"

    del outputs, model, input_ids
    gc.collect()
    torch.cuda.empty_cache()
    elapsed = time.time() - t0
    print(
        f"Captured {num_layers} layers (H_q={H_q}, H_kv={H_kv}, S={seq_len}, D={D}, "
        f"has_k_norm={used_k_norm}, k_pre_captured={sum(x is not None for x in k_pre_list)}) in {elapsed:.1f}s"
    )
    return {
        "H_q": H_q,
        "H_kv": H_kv,
        "S": seq_len,
        "D": D,
        "num_layers": num_layers,
        "has_k_norm": used_k_norm,
        "k_post": k_post_list,
        "k_pre": k_pre_list,
        "v": v_list,
    }


def entropy_1d(vals: torch.Tensor, minlength: int) -> Tuple[float, torch.Tensor]:
    counts = torch.bincount(vals.reshape(-1).to(torch.int64), minlength=minlength)
    nz = counts[counts > 0].double()
    p = nz / float(vals.numel())
    h = float(-(p * torch.log2(p)).sum().item())
    return h, counts


def cond_entropy_rows(hist_2d: torch.Tensor) -> float:
    row_totals = hist_2d.sum(dim=-1, keepdim=True).double()
    total = float(hist_2d.sum().item())
    nz = hist_2d > 0
    p_cond = (hist_2d.double() / row_totals.clamp_min(1.0))[nz]
    cnts = hist_2d.double()[nz]
    return float(-(cnts * torch.log2(p_cond)).sum().item() / total)


def huffman_total_bits(counts_1d: List[int]) -> int:
    nz = [int(c) for c in counts_1d if c > 0]
    if len(nz) == 0:
        return 0
    if len(nz) == 1:
        return nz[0]
    heap = [(c, i) for i, c in enumerate(nz)]
    heapq.heapify(heap)
    nid = len(nz)
    total_bits = 0
    while len(heap) > 1:
        c1, _ = heapq.heappop(heap)
        c2, _ = heapq.heappop(heap)
        s = c1 + c2
        total_bits += s
        heapq.heappush(heap, (s, nid))
        nid += 1
    return total_bits


def sliding_window_outliers(hist_flat: torch.Tensor, width: int) -> int:
    # hist_flat: [G, 256] integer counts of values in 0..255
    csum = torch.cumsum(hist_flat, dim=-1)
    zeros = torch.zeros((hist_flat.size(0), width), device=hist_flat.device, dtype=csum.dtype)
    csum_shifted = torch.cat([zeros, csum[:, :-width]], dim=-1)
    win_sum = csum - csum_shifted
    best_in, _ = win_sum.max(dim=-1)
    return int((hist_flat.sum() - best_in.sum()).item())


def compute_head_hist(sym: torch.Tensor, H_kv: int) -> torch.Tensor:
    h_idx = torch.arange(H_kv, device=sym.device, dtype=torch.int32).view(H_kv, 1, 1) * 256 + sym
    return torch.bincount(h_idx.reshape(-1).to(torch.int64), minlength=H_kv * 256).view(H_kv, 256)


def eval_per_head_dict_family(
    sym: torch.Tensor,
    hist_h: torch.Tensor,
    H_kv: int,
    num_tiles: int,
    D: int,
    dict_overhead_per_head: int,
    prefix: str,
) -> Tuple[Dict[str, int], Dict[str, float]]:
    # Sort symbols per head descending by frequency
    N = sym.numel()
    num_wt = H_kv * num_tiles * 4
    sorted_cnt, sorted_sym = torch.sort(hist_h, dim=-1, descending=True)
    ranks_h = torch.empty((H_kv, 256), device=sym.device, dtype=torch.int32)
    ranks_h.scatter_(
        1,
        sorted_sym,
        torch.arange(256, device=sym.device, dtype=torch.int32).view(1, 256).expand(H_kv, 256),
    )

    elem_rank = ranks_h.gather(1, sym.reshape(H_kv, -1).to(torch.int64)).reshape(
        H_kv, num_tiles, 4, 16, D
    )

    # Top-K exact counts globally & per warp-tile
    top1 = float(sorted_cnt[:, :1].sum().item()) / N
    top3 = float(sorted_cnt[:, :3].sum().item()) / N
    top7 = float(sorted_cnt[:, :7].sum().item()) / N
    top15 = float(sorted_cnt[:, :15].sum().item()) / N

    out_wt_1b = (elem_rank >= 1).sum(dim=(-2, -1)).reshape(-1)  # [num_wt]
    out_wt_2b = (elem_rank >= 3).sum(dim=(-2, -1)).reshape(-1)  # [num_wt]
    out_wt_3b = (elem_rank >= 7).sum(dim=(-2, -1)).reshape(-1)
    out_wt_4b = (elem_rank >= 15).sum(dim=(-2, -1)).reshape(-1)

    out_cnt_2b = int(out_wt_2b.sum().item())
    out_cnt_3b = int(out_wt_3b.sum().item())
    out_cnt_4b = int(out_wt_4b.sum().item())
    out_cnt_8 = int((elem_rank >= 8).sum().item())
    out_cnt_18 = int((elem_rank >= 18).sum().item())

    raw_lo_bytes = N
    meta_wt = num_wt * 8

    # 3b dict (7 entries + 1 escape)
    b_dict3b = (
        raw_lo_bytes
        + (N * 3 + 7) // 8
        + out_cnt_3b
        + H_kv * (dict_overhead_per_head + 8)
        + meta_wt
    )
    # 2b dict (3 entries + 1 escape)
    b_dict2b = (
        raw_lo_bytes
        + (N * 2 + 7) // 8
        + out_cnt_2b
        + H_kv * (dict_overhead_per_head + 4)
        + meta_wt
    )
    # 4b dict (15 entries + 1 escape)
    b_dict4b = (
        raw_lo_bytes
        + (N * 4 + 7) // 8
        + out_cnt_4b
        + H_kv * (dict_overhead_per_head + 16)
        + meta_wt
    )
    # VLC 1b/3b: 1-bit bitmap for Top-1, ranks 1..7 in aligned 3b secondary stream per warp-tile, rest in 8b tertiary
    sec1b_bytes_wt = ((out_wt_1b * 3 + 31) // 32) * 4
    b_vlc_1b3b = (
        raw_lo_bytes
        + (N + 7) // 8
        + int(sec1b_bytes_wt.sum().item())
        + out_cnt_8
        + H_kv * (dict_overhead_per_head + 8)
        + num_wt * 16
    )
    # VLC 2b/4b: Top-3 in 2b, ranks 3..17 in aligned 4b secondary stream per warp-tile, rest in 8b tertiary
    sec_bytes_wt = ((out_wt_2b + 7) // 8) * 4
    b_vlc_2b4b = (
        raw_lo_bytes
        + (N * 2 + 7) // 8
        + int(sec_bytes_wt.sum().item())
        + out_cnt_18
        + H_kv * (dict_overhead_per_head + 20)
        + num_wt * 16
    )
    # Adaptive_WT_234: per 16x128 warp-tile choose min bytes among {2b, 3b, 4b}, storing 2b mode in unused high bits of meta_wt
    wt_elems = 16 * D  # 2048
    bytes_wt_2 = wt_elems + (wt_elems * 2) // 8 + out_wt_2b
    bytes_wt_3 = wt_elems + (wt_elems * 3) // 8 + out_wt_3b
    bytes_wt_4 = wt_elems + (wt_elems * 4) // 8 + out_wt_4b
    best_wt = torch.minimum(bytes_wt_2, torch.minimum(bytes_wt_3, bytes_wt_4))
    b_adapt_wt = int(best_wt.sum().item()) + H_kv * (dict_overhead_per_head + 16) + meta_wt

    bytes_dict = {
        f"{prefix}_Dict3b": b_dict3b,
        f"{prefix}_Dict2b_8bEsc": b_dict2b,
        f"{prefix}_Dict4b": b_dict4b,
        f"{prefix}_VLC_1b3b": b_vlc_1b3b,
        f"{prefix}_VLC_2b4b": b_vlc_2b4b,
        f"{prefix}_AdaptWT_234": b_adapt_wt,
    }
    cov_dict = {
        f"{prefix}_top1": top1,
        f"{prefix}_top3": top3,
        f"{prefix}_top7": top7,
        f"{prefix}_top15": top15,
    }
    return bytes_dict, cov_dict


def analyze_tensor_layer(
    x_cpu: torch.Tensor,
    do_zlib: bool = False,
) -> Dict[str, Any]:
    x = x_cpu.to(device="cuda", dtype=torch.bfloat16)
    H_kv, S, D = x.shape
    assert S % 64 == 0
    N = x.numel()
    raw_bytes = N * 2
    num_tiles = S // 64
    num_wt = H_kv * num_tiles * 4

    u16 = x.view(torch.uint16).to(torch.int32)
    sign = (u16 >> 15) & 1
    exp8 = (u16 >> 7) & 0xFF
    mant7 = u16 & 0x7F
    raw_lo = (mant7 << 1) | sign
    hi_byte = (u16 >> 8) & 0xFF
    lo_byte = u16 & 0xFF
    ord_u16 = torch.where((u16 & 0x8000) == 0, u16 | 0x8000, (~u16) & 0xFFFF)

    # 1. Exact Information-Theoretic Entropies
    h_exp8_layer, hist_exp_layer = entropy_1d(exp8, 256)
    h_raw_lo, _ = entropy_1d(raw_lo, 256)
    h_hi_byte, _ = entropy_1d(hi_byte, 256)
    h_lo_byte, _ = entropy_1d(lo_byte, 256)
    h_u16, _ = entropy_1d(u16, 65536)

    hist_exp_head = compute_head_hist(exp8, H_kv)
    h_exp8_head = cond_entropy_rows(hist_exp_head)

    hist_hi_head = compute_head_hist(hi_byte, H_kv)

    # Per-head per-channel histogram [H_kv, D, 256]
    hc_idx = (
        torch.arange(H_kv, device="cuda", dtype=torch.int32).view(H_kv, 1, 1) * D
        + torch.arange(D, device="cuda", dtype=torch.int32).view(1, 1, D)
    ) * 256 + exp8
    hist_hc = torch.bincount(hc_idx.reshape(-1).to(torch.int64), minlength=H_kv * D * 256).view(H_kv, D, 256)
    h_exp8_ch = cond_entropy_rows(hist_hc.reshape(-1, 256))

    # Cross-token correlation metrics (along S)
    d_exp = (exp8[:, 1:, :] - exp8[:, :-1, :]) & 0xFF
    h_delta_exp, _ = entropy_1d(d_exp, 256)
    xor_raw_lo = raw_lo[:, 1:, :] ^ raw_lo[:, :-1, :]
    h_xor_raw_lo, _ = entropy_1d(xor_raw_lo, 256)
    xor_u16 = u16[:, 1:, :] ^ u16[:, :-1, :]
    h_xor_u16, _ = entropy_1d(xor_u16, 65536)
    ord_delta = (ord_u16[:, 1:, :] - ord_u16[:, :-1, :]) & 0xFFFF
    h_ord_delta_u16, _ = entropy_1d(ord_delta, 65536)

    zlib_res = None
    if do_zlib:
        raw_cpu = x_cpu.contiguous().view(torch.uint8).numpy().tobytes()
        exp_cpu = exp8.to(torch.uint8).cpu().numpy().tobytes()
        rlo_cpu = raw_lo.to(torch.uint8).cpu().numpy().tobytes()
        ord_d_cpu = ord_delta.to(torch.int16).cpu().view(torch.uint8).numpy().tobytes()
        z_raw = len(zlib.compress(raw_cpu, level=6))
        z_split = len(zlib.compress(exp_cpu, level=6)) + len(zlib.compress(rlo_cpu, level=6))
        z_ord_d = len(zlib.compress(ord_d_cpu, level=6)) + H_kv * D * 2
        zlib_res = {
            "zlib_raw": raw_bytes / z_raw,
            "zlib_split_planes": raw_bytes / z_split,
            "zlib_ord_delta": raw_bytes / z_ord_d,
        }

    # 2. Sliding-window Channel-Base codecs (BP4 / BP3 / BP2)
    # Per-tile histogram [H_kv * num_tiles * D, 256]
    exp_tiles = exp8.reshape(H_kv, num_tiles, 64, D).permute(0, 1, 3, 2)  # [H_kv, num_tiles, D, 64]
    htd_idx = (
        torch.arange(H_kv * num_tiles * D, device="cuda", dtype=torch.int32).view(H_kv, num_tiles, D, 1) * 256
        + exp_tiles
    )
    hist_htd = torch.bincount(
        htd_idx.reshape(-1).to(torch.int64), minlength=H_kv * num_tiles * D * 256
    ).view(H_kv * num_tiles * D, 256)

    out_bp4_tile = sliding_window_outliers(hist_htd, 15)
    out_bp3_tile = sliding_window_outliers(hist_htd, 7)
    del hist_htd, htd_idx
    hist_hc_flat = hist_hc.reshape(H_kv * D, 256)
    out_bp3_head = sliding_window_outliers(hist_hc_flat, 7)
    out_bp2_head = sliding_window_outliers(hist_hc_flat, 3)

    meta_wt = num_wt * 8
    tile_base_bytes = H_kv * num_tiles * D
    head_base_bytes = H_kv * D

    codec_bytes: Dict[str, int] = {}
    codec_bytes["BP4_TileBase"] = N + (N * 4 + 7) // 8 + out_bp4_tile + tile_base_bytes + meta_wt
    codec_bytes["BP3_TileBase"] = N + (N * 3 + 7) // 8 + out_bp3_tile + tile_base_bytes + meta_wt
    codec_bytes["BP3_HeadBase_SWAR"] = N + (N * 3 + 7) // 8 + out_bp3_head + head_base_bytes + meta_wt
    codec_bytes["BP2_HeadBase_SWAR"] = N + (N * 2 + 7) // 8 + out_bp2_head + head_base_bytes + meta_wt

    # 3. PRMT Dictionary Codecs: Raw Head, Channel-Mode Sub, Channel-Mode XOR
    b_head, cov_head = eval_per_head_dict_family(
        exp8, hist_exp_head, H_kv, num_tiles, D, dict_overhead_per_head=0, prefix="HeadRaw"
    )
    codec_bytes["SplitZip_4b_Head"] = b_head["HeadRaw_Dict4b"]
    codec_bytes["PRMT_Dict3b_Head"] = b_head["HeadRaw_Dict3b"]
    codec_bytes["PRMT_Dict2b_Head_8bEsc"] = b_head["HeadRaw_Dict2b_8bEsc"]
    codec_bytes["PRMT_VLC_1b3b_Head"] = b_head["HeadRaw_VLC_1b3b"]
    codec_bytes["PRMT_VLC_2b4b_Head"] = b_head["HeadRaw_VLC_2b4b"]

    mode_hc = hist_hc.argmax(dim=-1).to(torch.int32)  # [H_kv, D]
    delta_sub = (mode_hc.unsqueeze(1) - exp8) & 0xFF
    hist_sub_head = compute_head_hist(delta_sub, H_kv)
    b_sub, cov_sub = eval_per_head_dict_family(
        delta_sub, hist_sub_head, H_kv, num_tiles, D, dict_overhead_per_head=D, prefix="ChSub"
    )
    codec_bytes["PRMT_Dict3b_ChBase"] = b_sub["ChSub_Dict3b"]
    codec_bytes["PRMT_Dict2b_ChBase_8bEsc"] = b_sub["ChSub_Dict2b_8bEsc"]
    codec_bytes["PRMT_VLC_1b3b_ChBase"] = b_sub["ChSub_VLC_1b3b"]
    codec_bytes["PRMT_VLC_2b4b_ChBase"] = b_sub["ChSub_VLC_2b4b"]
    codec_bytes["Adaptive_WT_234_ChBase"] = b_sub["ChSub_AdaptWT_234"]

    delta_xor = exp8 ^ mode_hc.unsqueeze(1)
    hist_xor_head = compute_head_hist(delta_xor, H_kv)
    b_xor, cov_xor = eval_per_head_dict_family(
        delta_xor, hist_xor_head, H_kv, num_tiles, D, dict_overhead_per_head=D, prefix="ChXOR"
    )
    codec_bytes["PRMT_Dict3b_ChXOR"] = b_xor["ChXOR_Dict3b"]
    codec_bytes["PRMT_VLC_1b3b_ChXOR"] = b_xor["ChXOR_VLC_1b3b"]
    codec_bytes["PRMT_VLC_2b4b_ChXOR"] = b_xor["ChXOR_VLC_2b4b"]
    codec_bytes["Adaptive_WT_234_ChXOR"] = b_xor["ChXOR_AdaptWT_234"]

    # 4. LoomKV (per-head 3b code over IEEE/BF16 high byte + raw low byte)
    b_loom, _ = eval_per_head_dict_family(
        hi_byte, hist_hi_head, H_kv, num_tiles, D, dict_overhead_per_head=0, prefix="Loom"
    )
    codec_bytes["LoomKV_HiByte_3b"] = b_loom["Loom_Dict3b"]

    # 5. GAAC (per-head channel mode + 8-token groups selecting min bit-width in {0,1,2,3,4,8} + 3b grp hdr)
    s_diff = exp8 - mode_hc.unsqueeze(1)
    zz = torch.where(s_diff >= 0, 2 * s_diff, -2 * s_diff - 1)
    m_grp = zz.reshape(H_kv, S // 8, 8, D).amax(dim=2)
    bw_grp = torch.full_like(m_grp, 8)
    bw_grp = torch.where(m_grp <= 15, torch.tensor(4, device="cuda", dtype=bw_grp.dtype), bw_grp)
    bw_grp = torch.where(m_grp <= 7, torch.tensor(3, device="cuda", dtype=bw_grp.dtype), bw_grp)
    bw_grp = torch.where(m_grp <= 3, torch.tensor(2, device="cuda", dtype=bw_grp.dtype), bw_grp)
    bw_grp = torch.where(m_grp <= 1, torch.tensor(1, device="cuda", dtype=bw_grp.dtype), bw_grp)
    bw_grp = torch.where(m_grp == 0, torch.tensor(0, device="cuda", dtype=bw_grp.dtype), bw_grp)
    gaac_exp_bits = int((bw_grp.to(torch.int64) * 8 + 3).sum().item())
    codec_bytes["GAAC_G8_Adaptive"] = (gaac_exp_bits + N * 8 + H_kv * D * 8 + 7) // 8

    # 6. DFloat11 Canonical Huffman (per-layer and per-head)
    huff_layer_bits = huffman_total_bits(hist_exp_layer.cpu().tolist())
    huff_head_bits = sum(huffman_total_bits(row) for row in hist_exp_head.cpu().tolist())
    codec_bytes["DFloat11_Huff_Layer_Raw"] = (huff_layer_bits + N * 8 + 256 * 8 + 7) // 8
    codec_bytes["DFloat11_Huff_Layer"] = (huff_layer_bits + N * 8 + 256 * 8 + num_wt * 64 + 7) // 8
    codec_bytes["DFloat11_Huff_Head"] = (huff_head_bits + N * 8 + H_kv * 256 * 8 + num_wt * 64 + 7) // 8

    # Layer-level PRMT dicts (single dict shared across all heads in the layer: 8B or 20B total)
    _, sorted_layer_sym = torch.sort(hist_exp_layer, descending=True)
    ranks_layer = torch.empty(256, device="cuda", dtype=torch.int32)
    ranks_layer.scatter_(0, sorted_layer_sym, torch.arange(256, device="cuda", dtype=torch.int32))
    elem_rank_layer = ranks_layer.gather(0, exp8.reshape(-1).to(torch.int64)).reshape(num_wt, 16 * D)
    out_wt_layer_2b = (elem_rank_layer >= 3).sum(dim=-1)
    out_cnt_layer_3b = int((elem_rank_layer >= 7).sum().item())
    out_cnt_layer_18 = int((elem_rank_layer >= 18).sum().item())
    sec_bytes_layer = int((((out_wt_layer_2b + 7) // 8) * 4).sum().item())
    codec_bytes["PRMT_Dict3b_Layer"] = N + (N * 3 + 7) // 8 + out_cnt_layer_3b + 8 + meta_wt
    codec_bytes["PRMT_VLC_2b4b_Layer"] = (
        N + (N * 2 + 7) // 8 + sec_bytes_layer + out_cnt_layer_18 + 20 + num_wt * 16
    )

    static_meta_bytes: Dict[str, int] = {
        "BP4_TileBase": 0,
        "BP3_TileBase": 0,
        "BP3_HeadBase_SWAR": head_base_bytes,
        "BP2_HeadBase_SWAR": head_base_bytes,
        "SplitZip_4b_Head": H_kv * 16,
        "PRMT_Dict3b_Head": H_kv * 8,
        "PRMT_Dict2b_Head_8bEsc": H_kv * 4,
        "PRMT_VLC_1b3b_Head": H_kv * 8,
        "PRMT_VLC_2b4b_Head": H_kv * 20,
        "PRMT_Dict3b_ChBase": H_kv * (D + 8),
        "PRMT_Dict2b_ChBase_8bEsc": H_kv * (D + 4),
        "PRMT_VLC_1b3b_ChBase": H_kv * (D + 8),
        "PRMT_VLC_2b4b_ChBase": H_kv * (D + 20),
        "Adaptive_WT_234_ChBase": H_kv * (D + 16),
        "PRMT_Dict3b_ChXOR": H_kv * (D + 8),
        "PRMT_VLC_1b3b_ChXOR": H_kv * (D + 8),
        "PRMT_VLC_2b4b_ChXOR": H_kv * (D + 20),
        "Adaptive_WT_234_ChXOR": H_kv * (D + 16),
        "LoomKV_HiByte_3b": H_kv * 8,
        "GAAC_G8_Adaptive": H_kv * D,
        "DFloat11_Huff_Layer_Raw": 256,
        "DFloat11_Huff_Layer": 256,
        "DFloat11_Huff_Head": H_kv * 256,
        "PRMT_Dict3b_Layer": 8,
        "PRMT_VLC_2b4b_Layer": 20,
    }

    coverage = {}
    coverage.update(cov_head)
    coverage.update(cov_sub)
    coverage.update(cov_xor)

    entropies = {
        "H_exp8_layer": h_exp8_layer,
        "H_exp8_head": h_exp8_head,
        "H_exp8_channel": h_exp8_ch,
        "H_raw_lo": h_raw_lo,
        "H_hi_byte": h_hi_byte,
        "H_lo_byte": h_lo_byte,
        "H_u16_indep": h_u16,
        "ceiling_indep": 16.0 / max(1e-6, h_u16),
        "ceiling_exp_only_with_raw8": 16.0 / (h_exp8_head + 8.0),
        "H_delta_exp_tok": h_delta_exp,
        "H_xor_raw_lo_tok": h_xor_raw_lo,
        "H_xor_u16_tok": h_xor_u16,
        "H_ord_delta_u16_tok": h_ord_delta_u16,
        "ceiling_tok_ord_delta": 16.0 / max(1e-6, h_ord_delta_u16),
    }

    del x, u16, sign, exp8, mant7, raw_lo, hi_byte, lo_byte, ord_u16
    return {
        "raw_bytes": raw_bytes,
        "entropies": entropies,
        "codec_bytes": codec_bytes,
        "static_meta_bytes": static_meta_bytes,
        "coverage": coverage,
        "zlib": zlib_res,
    }


def evaluate_captured_kv(
    model_name: str,
    model_path: str,
    cap: Dict[str, Any],
) -> Dict[str, Any]:
    L = cap["num_layers"]
    H_q, H_kv, S, D = cap["H_q"], cap["H_kv"], cap["S"], cap["D"]
    has_k_norm = cap["has_k_norm"]
    rep_layers = sorted({0, L // 3, (2 * L) // 3, L - 1})

    # Try importing CUDA kernels for empirical cross-check
    ans_mod = None
    pool_v4 = None
    pool_bp4 = None
    pool_bp3 = None
    try:
        import ans_fa2

        ans_mod = ans_fa2
        pool_v4 = ans_fa2.ANSV4ScratchPool(1, H_kv, S, prob_bits=10)
        pool_bp4 = ans_fa2.BPScratchPool(1, H_kv, S, mode="bp4")
        pool_bp3 = ans_fa2.BPScratchPool(1, H_kv, S, mode="bp3")
        print("Loaded ans_fa2 CUDA extension for live kernel lossless cross-check.")
    except Exception as exc:
        print(f"WARNING: ans_fa2 unavailable for CUDA cross-check: {exc}")

    kind_map = {
        "K_post": cap["k_post"],
        "V": cap["v"],
    }
    if all(x is not None for x in cap["k_pre"]):
        kind_map["K_pre"] = cap["k_pre"]  # type: ignore

    results_by_kind: Dict[str, Dict[str, Any]] = {}
    cuda_crosscheck: Dict[str, List[Dict[str, Any]]] = {}

    for kind, tensor_list in kind_map.items():
        total_raw = 0
        sum_bytes: Dict[str, int] = {}
        sum_static_meta: Dict[str, int] = {}
        sum_ent: Dict[str, float] = {}
        sum_cov: Dict[str, float] = {}
        zlib_layers: List[Dict[str, float]] = []
        xlayer_ord_hs: List[float] = []

        for l in range(L):
            do_z = l in rep_layers
            res = analyze_tensor_layer(tensor_list[l], do_zlib=do_z)
            total_raw += res["raw_bytes"]
            for k_c, val in res["codec_bytes"].items():
                sum_bytes[k_c] = sum_bytes.get(k_c, 0) + val
            for k_s, val in res["static_meta_bytes"].items():
                sum_static_meta[k_s] = sum_static_meta.get(k_s, 0) + val
            for k_e, val in res["entropies"].items():
                sum_ent[k_e] = sum_ent.get(k_e, 0.0) + val
            for k_v, val in res["coverage"].items():
                sum_cov[k_v] = sum_cov.get(k_v, 0.0) + val
            if res["zlib"] is not None:
                zlib_layers.append(res["zlib"])

            # Cross-layer monotonic residual check on rep layers > 0
            if l > 0 and l in rep_layers:
                u_cur = tensor_list[l].to("cuda").view(torch.uint16).to(torch.int32)
                u_prv = tensor_list[l - 1].to("cuda").view(torch.uint16).to(torch.int32)
                o_cur = torch.where((u_cur & 0x8000) == 0, u_cur | 0x8000, (~u_cur) & 0xFFFF)
                o_prv = torch.where((u_prv & 0x8000) == 0, u_prv | 0x8000, (~u_prv) & 0xFFFF)
                hx, _ = entropy_1d((o_cur - o_prv) & 0xFFFF, 65536)
                xlayer_ord_hs.append(hx)
                del u_cur, u_prv, o_cur, o_prv

            if ans_mod is not None and D == 128 and l in rep_layers and kind in ("K_post", "V"):
                kv_b = tensor_list[l].unsqueeze(0).to(device="cuda", dtype=torch.bfloat16).contiguous()
                ck_v4 = ans_mod.compress_kv_v4_layer_pool(kv_b, pool_v4, prob_bits=10)
                dec_v4 = ans_mod.decompress_kv_v4_layer(ck_v4)
                assert torch.equal(dec_v4, kv_b), f"rANS v4 mismatch layer {l} {kind}"

                ck_bp4 = ans_mod.compress_bp4_fast_pool(kv_b, pool_bp4)
                dec_bp4 = ans_mod.decompress_bp4_fast(ck_bp4)
                assert torch.equal(dec_bp4, kv_b), f"BP4 mismatch layer {l} {kind}"

                ck_bp3 = ans_mod.compress_bp3_fast_pool(kv_b, pool_bp3)
                dec_bp3 = ans_mod.decompress_bp3_fast(ck_bp3)
                assert torch.equal(dec_bp3, kv_b), f"BP3 mismatch layer {l} {kind}"

                cuda_crosscheck.setdefault(kind, []).append(
                    {
                        "layer": l,
                        "rANS_v4_10b": round(ck_v4.compression_ratio, 4),
                        "CUDA_BP4_Fast": round(ck_bp4.compression_ratio, 4),
                        "CUDA_BP4_out_pct": round(ck_bp4.outlier_rate * 100.0, 3),
                        "CUDA_BP3_Fast": round(ck_bp3.compression_ratio, 4),
                        "CUDA_BP3_out_pct": round(ck_bp3.outlier_rate * 100.0, 3),
                    }
                )
                del kv_b, dec_v4, dec_bp4, dec_bp3

        mean_ent = {k_e: round(v / L, 4) for k_e, v in sum_ent.items()}
        if xlayer_ord_hs:
            hx_m = sum(xlayer_ord_hs) / len(xlayer_ord_hs)
            mean_ent["H_xlayer_ord_delta_u16"] = round(hx_m, 4)
            mean_ent["ceiling_xlayer_ord_delta"] = round(16.0 / max(1e-6, hx_m), 4)

        mean_cov = {k_v: round(v * 100.0 / L, 2) for k_v, v in sum_cov.items()}
        codec_ratios = {k_c: round(total_raw / max(1, b), 4) for k_c, b in sum_bytes.items()}
        scale_4k = 4096.0 / float(S)
        raw_4k = total_raw * scale_4k
        codec_ratios_4k = {
            k_c: round(raw_4k / max(1.0, (b - sum_static_meta[k_c]) * scale_4k + sum_static_meta[k_c]), 4)
            for k_c, b in sum_bytes.items()
        }
        mean_zlib = {}
        if zlib_layers:
            for zk in zlib_layers[0].keys():
                mean_zlib[zk] = round(sum(z[zk] for z in zlib_layers) / len(zlib_layers), 4)

        results_by_kind[kind] = {
            "total_raw_bytes": total_raw,
            "entropies": mean_ent,
            "coverage_pct": mean_cov,
            "codec_bytes": sum_bytes,
            "static_meta_bytes": sum_static_meta,
            "codec_ratios": codec_ratios,
            "codec_ratios_4k": codec_ratios_4k,
            "zlib_mean": mean_zlib,
        }

    # Combined Post-RoPE KV (K_post + V) ratios & CUDA rANS/BP3/BP4 means
    kv_comb_raw = results_by_kind["K_post"]["total_raw_bytes"] + results_by_kind["V"]["total_raw_bytes"]
    kv_comb_ratios = {}
    kv_comb_ratios_4k = {}
    scale_4k = 4096.0 / float(S)
    for k_c in results_by_kind["K_post"]["codec_bytes"].keys():
        b_tot = results_by_kind["K_post"]["codec_bytes"][k_c] + results_by_kind["V"]["codec_bytes"][k_c]
        s_tot = (
            results_by_kind["K_post"]["static_meta_bytes"][k_c]
            + results_by_kind["V"]["static_meta_bytes"][k_c]
        )
        kv_comb_ratios[k_c] = round(kv_comb_raw / max(1, b_tot), 4)
        kv_comb_ratios_4k[k_c] = round(
            (kv_comb_raw * scale_4k) / max(1.0, (b_tot - s_tot) * scale_4k + s_tot), 4
        )

    cuda_means = {}
    if "K_post" in cuda_crosscheck and "V" in cuda_crosscheck:
        for metric in ("rANS_v4_10b", "CUDA_BP4_Fast", "CUDA_BP3_Fast"):
            vals_k = [r[metric] for r in cuda_crosscheck["K_post"]]
            vals_v = [r[metric] for r in cuda_crosscheck["V"]]
            mk = sum(vals_k) / len(vals_k)
            mv = sum(vals_v) / len(vals_v)
            cuda_means[metric] = {
                "K_post": round(mk, 4),
                "V": round(mv, 4),
                "KV_harmonic": round(2.0 / (1.0 / mk + 1.0 / mv), 4),
            }

    # Print concise report
    print(f"\n--- {model_name} Entropy & Theoretical Limits (L={L}, H_kv={H_kv}, S={S}, D={D}) ---")
    for kind in results_by_kind:
        e = results_by_kind[kind]["entropies"]
        c = results_by_kind[kind]["coverage_pct"]
        z = results_by_kind[kind]["zlib_mean"]
        print(
            f"  {kind:6s} | H(exp_layer)={e['H_exp8_layer']:.2f}b H(exp_head)={e['H_exp8_head']:.2f}b "
            f"H(exp_ch)={e['H_exp8_channel']:.2f}b H(raw_lo)={e['H_raw_lo']:.2f}b | "
            f"IndepCeil={e['ceiling_indep']:.3f}x | TokDeltaH={e['H_ord_delta_u16_tok']:.2f}b "
            f"(Ceil={e['ceiling_tok_ord_delta']:.3f}x) | "
            f"XLayerH={e.get('H_xlayer_ord_delta_u16', 0):.2f}b | "
            f"zlib(raw/split/d)={z.get('zlib_raw',0):.2f}/{z.get('zlib_split_planes',0):.2f}/{z.get('zlib_ord_delta',0):.2f}x"
        )
        print(
            f"         | TopK HeadRaw: T1={c['HeadRaw_top1']:.1f}% T3={c['HeadRaw_top3']:.1f}% "
            f"T7={c['HeadRaw_top7']:.1f}% T15={c['HeadRaw_top15']:.1f}% | "
            f"ChSub: T1={c['ChSub_top1']:.1f}% T3={c['ChSub_top3']:.1f}% T7={c['ChSub_top7']:.1f}% T15={c['ChSub_top15']:.1f}% | "
            f"ChXOR: T3={c['ChXOR_top3']:.1f}% T7={c['ChXOR_top7']:.1f}%"
        )

    print(f"\n--- {model_name} Exact Lossless Codec Ratios (S={S} actual | S->4096 asympt) ---")
    for cname in sorted(kv_comb_ratios.keys(), key=lambda x: kv_comb_ratios[x], reverse=True):
        rk = results_by_kind["K_post"]["codec_ratios"][cname]
        rv = results_by_kind["V"]["codec_ratios"][cname]
        rkv = kv_comb_ratios[cname]
        rkv_4k = kv_comb_ratios_4k[cname]
        rk_pre = results_by_kind["K_pre"]["codec_ratios"][cname] if "K_pre" in results_by_kind else None
        pre_s = f" | K_pre={rk_pre:.3f}x" if rk_pre is not None else ""
        print(
            f"  {cname:25s}: KV={rkv:.3f}x (4K={rkv_4k:.3f}x)  [K={rk:.3f}x, V={rv:.3f}x{pre_s}]"
        )

    if cuda_means:
        print(f"\n--- {model_name} Actual CUDA Kernel Cross-Check (4 Rep Layers, torch.equal OK) ---")
        for m, vals in cuda_means.items():
            print(f"  {m:16s}: KV={vals['KV_harmonic']:.3f}x (K_post={vals['K_post']:.3f}x, V={vals['V']:.3f}x)")

    return {
        "model_name": model_name,
        "model_path": model_path,
        "config": {"H_q": H_q, "H_kv": H_kv, "S": S, "D": D, "num_layers": L, "has_k_norm": has_k_norm},
        "by_kind": results_by_kind,
        "kv_combined_ratios": kv_comb_ratios,
        "kv_combined_ratios_4k": kv_comb_ratios_4k,
        "cuda_crosscheck_layers": cuda_crosscheck,
        "cuda_crosscheck_means": cuda_means,
    }


def analyze_model(model_path: str, model_name: str, seq_len: int) -> Dict[str, Any]:
    print("\n" + "=" * 100)
    print(f"ANALYZING REAL LLM: {model_name} ({model_path}, S={seq_len})")
    print("=" * 100)

    cap = capture_real_kv_caches(model_path, seq_len)
    res = evaluate_captured_kv(model_name, model_path, cap)
    del cap
    gc.collect()
    torch.cuda.empty_cache()
    return res


def analyze_kv_chunk(chunk_path: str) -> Dict[str, Any]:
    print("\n" + "=" * 100)
    print(f"ANALYZING REAL SAVED KV CHUNK: {chunk_path}")
    print("=" * 100)
    d = torch.load(chunk_path, map_location="cpu", weights_only=False)
    kv = d["kv_2ltd"] if isinstance(d, dict) and "kv_2ltd" in d else d
    assert kv.dim() == 4 and kv.shape[0] == 2, f"Expected [2, L, S, H_kv*D], got {tuple(kv.shape)}"
    assert kv.dtype == torch.bfloat16, f"Expected bfloat16, got {kv.dtype}"
    L, S, HD = int(kv.shape[1]), int(kv.shape[2]), int(kv.shape[3])
    D = 128
    assert HD % D == 0 and S % 64 == 0, f"Unexpected shape {tuple(kv.shape)}"
    H_kv = HD // D
    k_post = [kv[0, l].view(S, H_kv, D).permute(1, 0, 2).contiguous() for l in range(L)]
    v_list = [kv[1, l].view(S, H_kv, D).permute(1, 0, 2).contiguous() for l in range(L)]
    cap = {
        "H_q": H_kv,
        "H_kv": H_kv,
        "S": S,
        "D": D,
        "num_layers": L,
        "has_k_norm": False,
        "k_post": k_post,
        "k_pre": [None] * L,
        "v": v_list,
    }
    name = f"Qwen3-8B_RealKV_S{S}" if L == 36 and H_kv == 8 else f"RealChunk_{Path(chunk_path).stem}"
    res = evaluate_captured_kv(name, chunk_path, cap)
    del d, kv, k_post, v_list, cap
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kv-chunk", type=str, default=None)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--max-models", type=int, default=2)
    parser.add_argument("--json-out", type=str, default="/tmp/real_kv_codec_study.json")
    args = parser.parse_args()

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    report: Dict[str, Any] = {
        "gpu": gpu_name,
        "seq_len": args.seq_len,
        "models": [],
        "errors": [],
    }

    if args.kv_chunk and os.path.isfile(args.kv_chunk):
        try:
            report["models"].append(analyze_kv_chunk(args.kv_chunk))
        except Exception as exc:
            print(f"WARNING: failed analyzing chunk {args.kv_chunk}: {exc!r}")
            report["errors"].append({"model_name": "kv_chunk", "model_path": args.kv_chunk, "error": repr(exc)})

    models = discover_models(max_models=args.max_models)
    for path, name in models:
        try:
            res = analyze_model(path, name, args.seq_len)
            report["models"].append(res)
        except Exception as exc:
            print(f"WARNING: failed analyzing {name} ({path}): {exc!r}")
            report["errors"].append({"model_name": name, "model_path": path, "error": repr(exc)})
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not report["models"]:
        raise RuntimeError(f"No usable chunk or HF checkpoints succeeded: {report['errors']}")

    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete JSON study to {out_path}")


if __name__ == "__main__":
    main()

import torch
import os
import glob
import argparse
import numpy as np
import csv
from typing import Optional, List, Dict


DEFAULT_NUM_HEADS = 8
DEFAULT_NUM_CHANNELS = 128

DTYPE_MAP = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp8_e4m3fn": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
}


def _format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024 or unit == "TB":
            return f"{size:.2f}{unit}"
        size /= 1024
    return f"{size:.2f}TB"


def _load_kv_chunk(path: str, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    print(f"Loading {path}...")
    item = torch.load(path, map_location="cpu")
    if "kv_2ltd" in item:
        kv = item["kv_2ltd"]
    else:
        kv = item
    if not kv.is_contiguous():
        kv = kv.contiguous()
    # Convert to target dtype if specified
    if dtype is not None and kv.dtype != dtype:
        kv = kv.to(dtype)
    return kv


def check_dimension_matching(
    total_dim: int, 
    num_heads: Optional[int], 
    num_channels: Optional[int]
) -> None:
    """校验维度匹配性：D必须能被num_heads整除，d_head必须能被num_channels整除"""
    if num_heads is None:
        if num_channels is not None:
            raise ValueError("指定num_channels时必须同时指定num_heads")
        return
    
    if total_dim % num_heads != 0:
        raise ValueError(
            f"维度不匹配：总特征维度 D={total_dim} 无法被 num_heads={num_heads} 整除 "
            f"(D % num_heads = {total_dim % num_heads})"
        )
    d_head = total_dim // num_heads
    
    if num_channels is not None:
        if d_head % num_channels != 0:
            raise ValueError(
                f"维度不匹配：每个头的维度 d_head={d_head} (D/num_heads = {total_dim}/{num_heads}) "
                f"无法被 num_channels={num_channels} 整除 (d_head % num_channels = {d_head % num_channels})"
            )
        channel_dim = d_head // num_channels
        if num_heads * num_channels > total_dim:
            print(f"⚠️ 警告：num_heads * num_channels = {num_heads * num_channels} > 总维度 D={total_dim}")
        print(
            f"✅ 维度校验通过：\n"
            f"  总维度 D={total_dim} = num_heads({num_heads}) × d_head({d_head})\n"
            f"  头维度 d_head={d_head} = num_channels({num_channels}) × channel_dim({channel_dim})"
        )
    else:
        print(f"✅ 维度校验通过：总维度 D={total_dim} = num_heads({num_heads}) × d_head({d_head})")


def estimate_entropy(tensor: torch.Tensor, bins=1000) -> float:
    """Estimates Shannon entropy of the tensor values.

    For 1-byte types (FP8, uint8): exact bincount on 256-symbol byte alphabet.
    For 2-byte types (FP16, BF16): exact bincount on 65536-symbol uint16 alphabet.
    For 4-byte types (FP32): histogram binning on float values.

    NOTE: For compression ratio prediction, the entropy must match the symbol
    alphabet that the compressor sees. ANS operates on raw bytes, so FP8 entropy
    must be computed on the byte representation, not on histc of float values.
    Using histc on FP8 float values gives ~3-4 bits (wrong) because FP8 has
    non-uniform value spacing — many distinct byte patterns near zero get merged
    into one uniform-width bin.
    """
    if tensor.element_size() == 1:
        # FP8 (E4M3, E5M2) or uint8: exact bincount on 256-symbol alphabet
        t_uint8 = tensor.reshape(-1).view(torch.uint8)
        counts = torch.bincount(t_uint8.long(), minlength=256)
        probs = counts.float() / counts.sum()
        probs = probs[probs > 0]
        entropy = -torch.sum(probs * torch.log2(probs))
        return entropy.item()
    elif tensor.element_size() == 2:
        # FP16, BF16: exact bincount on 65536-symbol alphabet
        t_int = tensor.reshape(-1).view(torch.uint16).float()
        counts = torch.bincount(t_int.long(), minlength=65536)
        probs = counts.float() / counts.sum()
        probs = probs[probs > 0]
        entropy = -torch.sum(probs * torch.log2(probs))
        return entropy.item()
    else:
        # FP32 and others: histogram binning on float values
        t = tensor.float().view(-1)
        hist = torch.histc(t, bins=bins, min=t.min(), max=t.max())
        probs = hist / hist.sum()
        probs = probs[probs > 0]
        entropy = -torch.sum(probs * torch.log2(probs))
        return entropy.item()


def split_dimension(tensor: torch.Tensor, dim: int, num_splits: int) -> List[torch.Tensor]:
    """将指定维度拆分为num_splits个等分的子张量，确保拆分后tensor连续"""
    split_size = tensor.shape[dim] // num_splits
    if tensor.shape[dim] % num_splits != 0:
        raise ValueError(f"维度 {dim} 大小 {tensor.shape[dim]} 无法均分为 {num_splits} 份")
    split_tensors = torch.split(tensor, split_size, dim=dim)
    return [t.contiguous() for t in split_tensors]


def _merge_chunks(tensors: List[torch.Tensor]) -> torch.Tensor:
    if not tensors:
        raise ValueError("No tensors to merge")
    base = tensors[0]
    for t in tensors[1:]:
        if t.shape[0] != base.shape[0] or t.shape[2] != base.shape[2]:
            raise ValueError(f"Incompatible shapes for merge: {base.shape} vs {t.shape}")
    return torch.cat(tensors, dim=1).contiguous()


def analyze_tensor_custom(
    name: str,
    tensor: torch.Tensor,
    chunk_id: str,
    cache_type: str,
    num_heads: Optional[int],
    num_channels: Optional[int],
    split_layer: bool,
    split_head: bool,
    split_channel: bool,
    split_token: bool,
    token_split_size: Optional[int],
    token_mode: str,
    verbose: bool,
    analysis_label: str
) -> Dict[str, float]:
    L, T, D = tensor.shape
    if verbose:
        print(f"\n=== Analysis for {name} (Shape: L={L}, T={T}, D={D}) ===")

    if split_head or split_channel:
        check_dimension_matching(D, num_heads, num_channels if split_channel else None)

    method_stats: Dict[str, Dict] = {}
    method_order: List[str] = []
    total_entropy_sum = 0.0
    total_units = 0
    total_unit_bytes_sum = 0
    method_agg: Dict[str, Dict[str, float]] = {}

    def record_stat(method_key: str, method_label: str, unit_bytes: int, entropy: float) -> None:
        if method_key not in method_stats:
            method_stats[method_key] = {
                "label": method_label,
                "unit_bytes": unit_bytes,
                "entropies": []
            }
            method_order.append(method_key)
        method_stats[method_key]["entropies"].append(entropy)
        nonlocal total_entropy_sum, total_units, total_unit_bytes_sum
        total_entropy_sum += float(entropy)
        total_units += 1
        total_unit_bytes_sum += int(unit_bytes)
        if method_key not in method_agg:
            method_agg[method_key] = {
                "entropy_sum": 0.0,
                "unit_count": 0.0,
                "unit_bytes_sum": 0.0
            }
        method_agg[method_key]["entropy_sum"] += float(entropy)
        method_agg[method_key]["unit_count"] += 1.0
        method_agg[method_key]["unit_bytes_sum"] += float(unit_bytes)

    tensor_with_head = None
    d_head = None
    if split_head or split_channel:
        d_head = D // num_heads
        tensor_with_head = tensor.view(L, T, num_heads, d_head).contiguous()

    if split_layer:
        if verbose:
            print("\n--- Layer-wise Stats ---")
        for layer_idx in range(L):
            layer_data = tensor[layer_idx].contiguous()
            row_layer = analyze_base(
                data=layer_data,
                chunk_id=chunk_id,
                cache_type=cache_type,
                layer_idx=layer_idx,
                token_mode=token_mode,
                prefix=f"Layer {layer_idx} (Whole)" if verbose else ""
            )
            record_stat(
                method_key="layer_whole",
                method_label="Layer-wise (whole layer)",
                unit_bytes=layer_data.numel() * layer_data.element_size(),
                entropy=row_layer["Entropy"]
            )

            if split_head:
                head_data = tensor_with_head[layer_idx].contiguous()
                if verbose:
                    print(f"\nLayer {layer_idx} - Head-wise Stats:")
                for head_idx in range(num_heads):
                    head_data_single = head_data[:, head_idx, :].contiguous()
                    row_head = analyze_base(
                        data=head_data_single,
                        chunk_id=chunk_id,
                        cache_type=cache_type,
                        layer_idx=layer_idx,
                        head_idx=head_idx,
                        token_mode=token_mode,
                        prefix=f"Layer {layer_idx} > Head {head_idx}" if verbose else ""
                    )
                    record_stat(
                        method_key="head",
                        method_label="Head-wise",
                        unit_bytes=head_data_single.numel() * head_data_single.element_size(),
                        entropy=row_head["Entropy"]
                    )

                    if split_channel:
                        channel_data_list = split_dimension(head_data_single, dim=1, num_splits=num_channels)
                        if verbose:
                            print(f"Layer {layer_idx} > Head {head_idx} - Channel-wise Stats:")
                        for channel_idx, channel_data in enumerate(channel_data_list):
                            row_channel = analyze_base(
                                data=channel_data,
                                chunk_id=chunk_id,
                                cache_type=cache_type,
                                layer_idx=layer_idx,
                                head_idx=head_idx,
                                channel_idx=channel_idx,
                                token_mode=token_mode,
                                prefix=(
                                    f"Layer {layer_idx} > Head {head_idx} > Channel {channel_idx}"
                                    if verbose else ""
                                )
                            )
                            record_stat(
                                method_key="channel",
                                method_label="Channel-wise",
                                unit_bytes=channel_data.numel() * channel_data.element_size(),
                                entropy=row_channel["Entropy"]
                            )

            if split_token and token_mode == "per-layer":
                split_size = token_split_size or 1
                if split_size <= 0:
                    raise ValueError(f"Invalid token_split_size: {split_size}")
                if verbose:
                    print(
                        f"\nLayer {layer_idx} - Token-wise Stats (per-layer | size={split_size})"
                    )
                for start in range(0, T, split_size):
                    token_data = layer_data[start:start + split_size].contiguous()
                    if token_data.shape[0] < split_size:
                        continue
                    row_token = analyze_base(
                        data=token_data,
                        chunk_id=chunk_id,
                        cache_type=cache_type,
                        layer_idx=layer_idx,
                        head_idx=-1,
                        channel_idx=-1,
                        token_idx=start,
                        token_mode=token_mode,
                        prefix=""
                    )
                    record_stat(
                        method_key=f"token_per_layer_{split_size}",
                        method_label=f"Token-wise (per-layer, size={split_size})",
                        unit_bytes=token_data.numel() * token_data.element_size(),
                        entropy=row_token["Entropy"]
                    )

    if not split_layer and (split_head or split_channel):
        if verbose:
            print("\n--- Head-wise Stats (layers merged) ---")
        for head_idx in range(num_heads):
            head_data_merged = tensor_with_head[:, :, head_idx, :].contiguous()
            row_head = analyze_base(
                data=head_data_merged,
                chunk_id=chunk_id,
                cache_type=cache_type,
                layer_idx=-1,
                head_idx=head_idx,
                token_mode=token_mode,
                prefix=f"Head {head_idx} (layers merged)" if verbose else ""
            )
            record_stat(
                method_key="head",
                method_label="Head-wise (layers merged)",
                unit_bytes=head_data_merged.numel() * head_data_merged.element_size(),
                entropy=row_head["Entropy"]
            )

            if split_channel:
                channel_data_list = split_dimension(head_data_merged, dim=2, num_splits=num_channels)
                if verbose:
                    print(f"Head {head_idx} - Channel-wise Stats (layers merged):")
                for channel_idx, channel_data in enumerate(channel_data_list):
                    row_channel = analyze_base(
                        data=channel_data,
                        chunk_id=chunk_id,
                        cache_type=cache_type,
                        layer_idx=-1,
                        head_idx=head_idx,
                        channel_idx=channel_idx,
                        token_mode=token_mode,
                        prefix=(
                            f"Head {head_idx} > Channel {channel_idx} (layers merged)"
                            if verbose else ""
                        )
                    )
                    record_stat(
                        method_key="channel",
                        method_label="Channel-wise (layers merged)",
                        unit_bytes=channel_data.numel() * channel_data.element_size(),
                        entropy=row_channel["Entropy"]
                    )

    if split_token and token_mode == "merged-layer":
        split_size = token_split_size or 1
        if split_size <= 0:
            raise ValueError(f"Invalid token_split_size: {split_size}")
        if verbose:
            print(
                "\n--- Token-wise Stats (merged-layer | all layers merged | "
                f"size={split_size}) ---"
            )
        tensor_merged = tensor.permute(1, 0, 2).contiguous()
        for start in range(0, T, split_size):
            token_merged_data = tensor_merged[start:start + split_size].contiguous()
            if token_merged_data.shape[0] < split_size:
                continue
            row_token_merged = analyze_base(
                data=token_merged_data,
                chunk_id=chunk_id,
                cache_type=cache_type,
                layer_idx=-2,
                head_idx=-1,
                channel_idx=-1,
                token_idx=start,
                token_mode=token_mode,
                prefix=""
            )
            record_stat(
                method_key=f"token_merged_layer_{split_size}",
                method_label=f"Token-wise (merged-layer, size={split_size})",
                unit_bytes=token_merged_data.numel() * token_merged_data.element_size(),
                entropy=row_token_merged["Entropy"]
            )

    row_global = analyze_base(
        data=tensor.contiguous(),
        chunk_id=chunk_id,
        cache_type=cache_type,
        layer_idx=-1,
        token_mode=token_mode,
        prefix="Global (Whole)" if verbose else ""
    )
    record_stat(
        method_key="global",
        method_label="Global",
        unit_bytes=tensor.numel() * tensor.element_size(),
        entropy=row_global["Entropy"]
    )

    if method_stats:
        print(f"\n--- Summary: {analysis_label} | {cache_type} | {chunk_id} ---")
        for key in method_order:
            stat = method_stats[key]
            avg_entropy = float(np.mean(stat["entropies"]))
            unit_bytes = int(stat["unit_bytes"])
            unit_label = f"{unit_bytes} bytes ({_format_bytes(unit_bytes)})"
            print(f"{stat['label']} | Granularity: {unit_label} | Avg Entropy: {avg_entropy:.4f}")

    return {
        "entropy_sum": total_entropy_sum,
        "unit_count": float(total_units),
        "unit_bytes_sum": float(total_unit_bytes_sum),
        "methods": method_agg
    }


def analyze_base(
    data: torch.Tensor,
    chunk_id: str,
    cache_type: str,
    layer_idx: int = -1,
    head_idx: int = -1,
    channel_idx: int = -1,
    token_idx: int = -1,
    token_mode: str = "",
    prefix: str = ""
) -> Dict:
    """基础分析函数：新增token_mode字段标记拆分模式"""
    mu = data.float().mean().item()
    sigma = data.float().std().item()
    mn = data.float().min().item()
    mx = data.float().max().item()
    ent = estimate_entropy(data)
    
    row = {
        "Chunk": chunk_id,
        "Type": cache_type,
        "Layer": layer_idx,
        "Head": head_idx,
        "Channel": channel_idx,
        "Token": token_idx,
        "Token_Mode": token_mode,  # 标记是per-layer还是merged-layer
        "Mean": mu,
        "Std": sigma,
        "Min": mn,
        "Max": mx,
        "Entropy": ent
    }
    if prefix:
        print(f"{prefix} | Mean: {mu:.2e} | Std: {sigma:.2e} | Entropy: {ent:.4f}")
    return row




def main():
    parser = argparse.ArgumentParser(description="Analyze K vs V cache distribution (support 2 token split modes)")
    parser.add_argument("--input-root", required=True, help="Root path of KV chunk files")
    parser.add_argument("--limit-chunks", type=int, default=1, help="Limit number of chunks to analyze")
    parser.add_argument("--num-heads", type=int, default=None, help="Number of attention heads (split D into H heads)")
    parser.add_argument("--num-channels", type=int, default=None, help="Number of channels (split head dimension into C channels)")
    parser.add_argument(
        "--token-split-sizes",
        type=str,
        default="1,2,4,8,16,32,64,128",
        help="Comma-separated token split sizes for split_token cases"
    )
    parser.add_argument(
        "--dtypes",
        type=str,
        default="fp32,fp16,bf16,fp8_e4m3fn,fp8_e5m2",
        help="Comma-separated dtypes to analyze. Choices: " + ", ".join(DTYPE_MAP.keys())
    )
    parser.add_argument("--mode", choices=["run-all"], default="run-all",
                        help="run-all outputs all requested combinations")
    args = parser.parse_args()

    # Parse and validate dtypes
    dtype_names = [x.strip() for x in args.dtypes.split(",") if x.strip()]
    if not dtype_names:
        print("Error: No valid dtypes specified")
        return
    invalid_dtypes = [d for d in dtype_names if d not in DTYPE_MAP]
    if invalid_dtypes:
        print(f"Error: Invalid dtypes {invalid_dtypes}. Choose from: {', '.join(DTYPE_MAP.keys())}")
        return
    dtypes_to_analyze = [DTYPE_MAP[d] for d in dtype_names]
    print(f"\n===== Analyzing dtypes: {', '.join(dtype_names)} =====")

    # 加载文件
    files = sorted(glob.glob(os.path.join(args.input_root, "*", "chunk_*.pt")))
    if not files:
        files = sorted(glob.glob(os.path.join(args.input_root, "chunk_*.pt")))
    files = files[:args.limit_chunks]
    if not files:
        print("No KV chunk files found!")
        return

    num_heads = args.num_heads if args.num_heads is not None else DEFAULT_NUM_HEADS
    num_channels = args.num_channels if args.num_channels is not None else DEFAULT_NUM_CHANNELS

    # 对每种dtype进行分析
    for target_dtype, dtype_name in zip(dtypes_to_analyze, dtype_names):
        print(f"\n\n{'='*80}")
        print(f"{'='*80}")
        print(f"Analyzing Data Type: {dtype_name} ({target_dtype})")
        print(f"{'='*80}")
        print(f"{'='*80}\n")

        loaded_chunks: List[Dict[str, torch.Tensor]] = []
        for fpath in files:
            parent_dir = os.path.basename(os.path.dirname(fpath))
            filename = os.path.basename(fpath)
            chunk_id = f"{parent_dir}/{filename}"
            print(f"\n===== Loading Chunk: {chunk_id} (dtype: {dtype_name}) =====")
            try:
                kv_chunk = _load_kv_chunk(fpath, dtype=target_dtype)  # [2, L, T, D]
            except Exception as e:
                print(f"Failed to load {fpath}: {e}")
                continue
            if kv_chunk.ndim != 4 or kv_chunk.shape[0] != 2:
                print(f"Skipping {fpath}: unexpected shape {kv_chunk.shape} (expected [2, L, T, D])")
                continue
            loaded_chunks.append({
                "chunk_id": chunk_id,
                "k": kv_chunk[0].contiguous(),
                "v": kv_chunk[1].contiguous()
            })

        if not loaded_chunks:
            print(f"No KV chunk files loaded for dtype {dtype_name}!")
            continue

        token_split_sizes = [
            int(x) for x in args.token_split_sizes.split(",") if x.strip()
        ]
        if not token_split_sizes:
            token_split_sizes = [1]
        case_totals: Dict[str, Dict[str, float]] = {}
        case_kv_totals: Dict[str, Dict[str, float]] = {}

    def _accumulate_case(case_name: str, agg: Dict[str, float], method_key: str,
                         cache_type: str, kv_mode: str) -> None:
        if case_name not in case_totals:
            case_totals[case_name] = {"entropy_sum": 0.0, "unit_count": 0.0, "unit_bytes_sum": 0.0}
        method_agg = agg.get("methods", {}).get(method_key, None)
        if method_agg is None or method_agg["unit_count"] == 0:
            return
        case_totals[case_name]["entropy_sum"] += method_agg["entropy_sum"]
        case_totals[case_name]["unit_count"] += method_agg["unit_count"]
        case_totals[case_name]["unit_bytes_sum"] += method_agg["unit_bytes_sum"]

        if kv_mode == "split" and cache_type in ("K", "V"):
            if case_name not in case_kv_totals:
                case_kv_totals[case_name] = {
                    "K": {"entropy_sum": 0.0, "unit_count": 0.0},
                    "V": {"entropy_sum": 0.0, "unit_count": 0.0}
                }
            case_kv_totals[case_name][cache_type]["entropy_sum"] += method_agg["entropy_sum"]
            case_kv_totals[case_name][cache_type]["unit_count"] += method_agg["unit_count"]

    def run_case_on_chunk(chunk_id: str, k_cache: torch.Tensor, v_cache: torch.Tensor, case_name: str,
                          kv_mode: str, split_layer: bool, split_head: bool, split_channel: bool,
                          split_token: bool, token_mode: str, token_split_size: Optional[int],
                          summary_method_key: str) -> None:
        print(f"\n===== Case: {case_name} =====")
        if kv_mode == "combined":
            kv_combined = torch.cat([k_cache, v_cache], dim=2).contiguous()
            agg = analyze_tensor_custom(
                name="KV Combined",
                tensor=kv_combined,
                chunk_id=chunk_id,
                cache_type="KV",
                num_heads=num_heads if split_head or split_channel else None,
                num_channels=num_channels if split_channel else None,
                split_layer=split_layer,
                split_head=split_head,
                split_channel=split_channel,
                split_token=split_token,
                token_split_size=token_split_size,
                token_mode=token_mode,
                verbose=False,
                analysis_label=case_name
            )
            _accumulate_case(case_name, agg, summary_method_key, "KV", kv_mode)
            return

        agg_k = analyze_tensor_custom(
            name="K Cache",
            tensor=k_cache,
            chunk_id=chunk_id,
            cache_type="K",
            num_heads=num_heads if split_head or split_channel else None,
            num_channels=num_channels if split_channel else None,
            split_layer=split_layer,
            split_head=split_head,
            split_channel=split_channel,
            split_token=split_token,
            token_split_size=token_split_size,
            token_mode=token_mode,
            verbose=False,
            analysis_label=case_name
        )
        _accumulate_case(case_name, agg_k, summary_method_key, "K", kv_mode)
        agg_v = analyze_tensor_custom(
            name="V Cache",
            tensor=v_cache,
            chunk_id=chunk_id,
            cache_type="V",
            num_heads=num_heads if split_head or split_channel else None,
            num_channels=num_channels if split_channel else None,
            split_layer=split_layer,
            split_head=split_head,
            split_channel=split_channel,
            split_token=split_token,
            token_split_size=token_split_size,
            token_mode=token_mode,
            verbose=False,
            analysis_label=case_name
        )
        _accumulate_case(case_name, agg_v, summary_method_key, "V", kv_mode)

    def run_case_chunk_split(case_name: str, kv_mode: str, split_layer: bool, split_head: bool,
                             split_channel: bool, split_token: bool, token_mode: str,
                             token_split_size: Optional[int], summary_method_key: str) -> None:
        for item in loaded_chunks:
            run_case_on_chunk(
                chunk_id=item["chunk_id"],
                k_cache=item["k"],
                v_cache=item["v"],
                case_name=case_name,
                kv_mode=kv_mode,
                split_layer=split_layer,
                split_head=split_head,
                split_channel=split_channel,
                split_token=split_token,
                token_mode=token_mode,
                token_split_size=token_split_size,
                summary_method_key=summary_method_key
            )

    def run_case_chunk_merged(case_name: str, kv_mode: str, split_layer: bool, split_head: bool,
                              split_channel: bool, split_token: bool, token_mode: str,
                              token_split_size: Optional[int], summary_method_key: str) -> None:
        k_merged = _merge_chunks([item["k"] for item in loaded_chunks])
        v_merged = _merge_chunks([item["v"] for item in loaded_chunks])
        run_case_on_chunk(
            chunk_id="ALL_CHUNKS",
            k_cache=k_merged,
            v_cache=v_merged,
            case_name=case_name,
            kv_mode=kv_mode,
            split_layer=split_layer,
            split_head=split_head,
            split_channel=split_channel,
            split_token=split_token,
            token_mode=token_mode,
            token_split_size=token_split_size,
            summary_method_key=summary_method_key
        )

    run_case_chunk_split(
        case_name="1.chunk_split_other_merged",
        kv_mode="combined",
        split_layer=False,
        split_head=False,
        split_channel=False,
        split_token=False,
        token_mode="per-layer",
        token_split_size=None,
        summary_method_key="global"
    )
    run_case_chunk_split(
        case_name="2.chunk_split_kv_split",
        kv_mode="split",
        split_layer=False,
        split_head=False,
        split_channel=False,
        split_token=False,
        token_mode="per-layer",
        token_split_size=None,
        summary_method_key="global"
    )
    run_case_chunk_split(
        case_name="3.chunk_split_kv_split_layer",
        kv_mode="split",
        split_layer=True,
        split_head=False,
        split_channel=False,
        split_token=False,
        token_mode="per-layer",
        token_split_size=None,
        summary_method_key="layer_whole"
    )
    run_case_chunk_split(
        case_name="4.chunk_split_kv_split_layer_head",
        kv_mode="split",
        split_layer=True,
        split_head=True,
        split_channel=False,
        split_token=False,
        token_mode="per-layer",
        token_split_size=None,
        summary_method_key="head"
    )
    run_case_chunk_split(
        case_name="5.chunk_split_kv_split_head",
        kv_mode="split",
        split_layer=False,
        split_head=True,
        split_channel=False,
        split_token=False,
        token_mode="per-layer",
        token_split_size=None,
        summary_method_key="head"
    )
    for split_size in token_split_sizes:
        run_case_chunk_split(
            case_name=f"6.chunk_split_token.size_{split_size}",
            kv_mode="combined",
            split_layer=False,
            split_head=False,
            split_channel=False,
            split_token=True,
            token_mode="merged-layer",
            token_split_size=split_size,
            summary_method_key=f"token_merged_layer_{split_size}"
        )
        run_case_chunk_split(
            case_name=f"7.chunk_split_token_kv_split.size_{split_size}",
            kv_mode="split",
            split_layer=False,
            split_head=False,
            split_channel=False,
            split_token=True,
            token_mode="merged-layer",
            token_split_size=split_size,
            summary_method_key=f"token_merged_layer_{split_size}"
        )
        run_case_chunk_split(
            case_name=f"7.1.chunk_split_token_kv_split_layer.size_{split_size}",
            kv_mode="split",
            split_layer=True,
            split_head=False,
            split_channel=False,
            split_token=True,
            token_mode="per-layer",
            token_split_size=split_size,
            summary_method_key=f"token_per_layer_{split_size}"
        )
    run_case_chunk_merged(
        case_name="8.chunk_merged_kv_split_layer_head",
        kv_mode="split",
        split_layer=True,
        split_head=True,
        split_channel=False,
        split_token=False,
        token_mode="per-layer",
        token_split_size=None,
        summary_method_key="head"
    )
    run_case_chunk_merged(
        case_name="9.chunk_merged_kv_split_layer_head_channel",
        kv_mode="split",
        split_layer=True,
        split_head=True,
        split_channel=True,
        split_token=False,
        token_mode="per-layer",
        token_split_size=None,
        summary_method_key="channel"
    )
    run_case_chunk_merged(
        case_name="10.chunk_merged_kv_split_head_channel",
        kv_mode="split",
        split_layer=False,
        split_head=True,
        split_channel=True,
        split_token=False,
        token_mode="per-layer",
        token_split_size=None,
        summary_method_key="channel"
    )

    if case_totals:
        print("\n===== Overall Case Summary (avg entropy & granularity) =====")
        for case_name, totals in case_totals.items():
            if totals["unit_count"] == 0:
                continue
            avg_entropy = totals["entropy_sum"] / totals["unit_count"]
            avg_unit_bytes = totals["unit_bytes_sum"] / totals["unit_count"]
            unit_label = f"{int(avg_unit_bytes)} bytes ({_format_bytes(int(avg_unit_bytes))})"
            extra = ""
            if case_name in case_kv_totals:
                k_tot = case_kv_totals[case_name]["K"]
                v_tot = case_kv_totals[case_name]["V"]
                k_avg = k_tot["entropy_sum"] / k_tot["unit_count"] if k_tot["unit_count"] else 0.0
                v_avg = v_tot["entropy_sum"] / v_tot["unit_count"] if v_tot["unit_count"] else 0.0
                extra = f" | K Avg Entropy: {k_avg:.4f} | V Avg Entropy: {v_avg:.4f}"
            print(f"{case_name} | Avg Granularity: {unit_label} | Avg Entropy: {avg_entropy:.4f}{extra}")


if __name__ == "__main__":
    main()
    
# python entropy_analysis.py   --input-root /home/jzcai/CompressTransformer/SimBench/raw_kvcache/wikitext/ 
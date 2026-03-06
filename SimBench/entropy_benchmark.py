import argparse
import glob
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


DEFAULT_NUM_HEADS = 8
DEFAULT_NUM_CHANNELS = 128
DEFAULT_MAX_BATCH_UNITS = 4096
GLOBAL_MAX_BATCH_UNITS = DEFAULT_MAX_BATCH_UNITS

FP8_DTYPES = tuple(
    dtype
    for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    )
    if dtype is not None
)


def _is_fp8_dtype(dtype: torch.dtype) -> bool:
    return dtype in FP8_DTYPES


def _format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024 or unit == "TB":
            return f"{size:.2f}{unit}"
        size /= 1024
    return f"{size:.2f}TB"


def _load_kv_chunk(path: str) -> torch.Tensor:
    print(f"Loading {path}...")
    item = torch.load(path, map_location="cpu")
    if isinstance(item, dict) and "kv_2ltd" in item:
        kv = item["kv_2ltd"]
    else:
        kv = item
    if not kv.is_contiguous():
        kv = kv.contiguous()
    return kv


def load_dietgpu_library() -> None:
    lib_path = os.path.join(
        "/home/jzcai/dietgpu", "build", "lib", "libdietgpu.so"
    )
    lib_path = os.path.abspath(lib_path)
    torch.ops.load_library(lib_path)


def check_dimension_matching(
    total_dim: int, num_heads: Optional[int], num_channels: Optional[int]
) -> None:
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
    if num_channels is not None and d_head % num_channels != 0:
        raise ValueError(
            f"维度不匹配：每个头的维度 d_head={d_head} (D/num_heads = {total_dim}/{num_heads}) "
            f"无法被 num_channels={num_channels} 整除 (d_head % num_channels = {d_head % num_channels})"
        )


def split_dimension(tensor: torch.Tensor, dim: int, num_splits: int) -> List[torch.Tensor]:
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


def _flatten_to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    return tensor.reshape(-1).contiguous().to(device)


def _build_units(
    tensor: torch.Tensor,
    num_heads: Optional[int],
    num_channels: Optional[int],
    split_layer: bool,
    split_head: bool,
    split_channel: bool,
    split_token: bool,
    token_mode: str,
    token_split_size: Optional[int],
) -> List[torch.Tensor]:
    L, T, D = tensor.shape
    units: List[torch.Tensor] = []

    tensor_with_head = None
    d_head = None
    if split_head or split_channel:
        check_dimension_matching(D, num_heads, num_channels if split_channel else None)
        d_head = D // num_heads
        tensor_with_head = tensor.view(L, T, num_heads, d_head).contiguous()

    if split_layer:
        for layer_idx in range(L):
            layer_data = tensor[layer_idx].contiguous()

            if split_head:
                head_data = tensor_with_head[layer_idx].contiguous()
                for head_idx in range(num_heads):
                    head_data_single = head_data[:, head_idx, :].contiguous()

                    if split_channel:
                        channel_data_list = split_dimension(
                            head_data_single, dim=1, num_splits=num_channels
                        )
                        units.extend(channel_data_list)
                    else:
                        units.append(head_data_single)
            elif split_token and token_mode == "per-layer":
                split_size = token_split_size or 1
                if split_size <= 0:
                    raise ValueError(f"Invalid token_split_size: {split_size}")
                for start in range(0, T, split_size):
                    token_data = layer_data[start : start + split_size].contiguous()
                    if token_data.shape[0] < split_size:
                        continue
                    units.append(token_data)
            else:
                units.append(layer_data)

    if not split_layer and (split_head or split_channel):
        for head_idx in range(num_heads):
            head_data_merged = tensor_with_head[:, :, head_idx, :].contiguous()
            if split_channel:
                channel_data_list = split_dimension(
                    head_data_merged, dim=2, num_splits=num_channels
                )
                units.extend(channel_data_list)
            else:
                units.append(head_data_merged)

    if split_token and token_mode == "merged-layer":
        split_size = token_split_size or 1
        if split_size <= 0:
            raise ValueError(f"Invalid token_split_size: {split_size}")
        tensor_merged = tensor.permute(1, 0, 2).contiguous()
        for start in range(0, T, split_size):
            token_merged_data = tensor_merged[start : start + split_size].contiguous()
            if token_merged_data.shape[0] < split_size:
                continue
            units.append(token_merged_data)

    if not units:
        units.append(tensor.contiguous())

    return units


def build_case_tensors(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_mode: str,
    num_heads: Optional[int],
    num_channels: Optional[int],
    split_layer: bool,
    split_head: bool,
    split_channel: bool,
    split_token: bool,
    token_mode: str,
    token_split_size: Optional[int],
) -> List[torch.Tensor]:
    if kv_mode == "combined":
        kv_combined = torch.cat([k_cache, v_cache], dim=2).contiguous()
        return _build_units(
            kv_combined,
            num_heads=num_heads if split_head or split_channel else None,
            num_channels=num_channels if split_channel else None,
            split_layer=split_layer,
            split_head=split_head,
            split_channel=split_channel,
            split_token=split_token,
            token_mode=token_mode,
            token_split_size=token_split_size,
        )

    units = []
    units.extend(
        _build_units(
            k_cache,
            num_heads=num_heads if split_head or split_channel else None,
            num_channels=num_channels if split_channel else None,
            split_layer=split_layer,
            split_head=split_head,
            split_channel=split_channel,
            split_token=split_token,
            token_mode=token_mode,
            token_split_size=token_split_size,
        )
    )
    units.extend(
        _build_units(
            v_cache,
            num_heads=num_heads if split_head or split_channel else None,
            num_channels=num_channels if split_channel else None,
            split_layer=split_layer,
            split_head=split_head,
            split_channel=split_channel,
            split_token=split_token,
            token_mode=token_mode,
            token_split_size=token_split_size,
        )
    )
    return units


def calc_comp_ratio(input_ts: List[torch.Tensor], out_sizes: torch.Tensor) -> Tuple[int, int, float]:
    total_input_size = 0
    total_comp_size = 0
    for tensor, size in zip(input_ts, out_sizes):
        total_input_size += tensor.numel() * tensor.element_size()
        total_comp_size += int(size.item())
    return total_input_size, total_comp_size, total_comp_size / total_input_size


def _sub_batch_list(ts: List[torch.Tensor], max_batch: int) -> List[List[torch.Tensor]]:
    if max_batch <= 0 or len(ts) <= max_batch:
        return [ts]
    return [ts[i : i + max_batch] for i in range(0, len(ts), max_batch)]


def _resolve_codec_for_tensors(ts: List[torch.Tensor], codec: str) -> str:
    """Resolve effective codec: for FP8 data, float codec causes expansion,
    so auto-downgrade to 'any' (raw byte ANS) unless explicitly overridden."""
    if codec != "float":
        return codec
    for tensor in ts:
        if _is_fp8_dtype(tensor.dtype):
            return "any"
    return codec


def benchmark(
    ts: List[torch.Tensor],
    codec: str,
    num_runs: int,
    warmup: int,
    temp_mem_bytes: int,
    max_batch_units: int,
) -> Tuple[float, float, int, int]:
    if not ts:
        return 0.0, 0.0, 0, 0

    # Auto-resolve codec: FP8 data should use 'any' codec because DietGPU's
    # float codec splits each 1-byte FP8 into 2 bytes (comp+nonComp),
    # causing ~1.4x expansion instead of compression.
    codec = _resolve_codec_for_tensors(ts, codec)

    sub_batches = _sub_batch_list(ts, max_batch_units)

    total_comp_time = 0.0
    total_decomp_time = 0.0
    total_size = 0
    comp_size = 0

    use_float_codec = codec == "float"
    if use_float_codec:
        for tensor in ts:
            if not torch.is_floating_point(tensor):
                raise TypeError("Float codec requires floating point tensors")

    for sub_ts in sub_batches:
        temp_mem = torch.empty([temp_mem_bytes], dtype=torch.uint8, device=sub_ts[0].device)
        sub_comp_time = 0.0
        sub_decomp_time = 0.0
        sub_total_size = 0
        sub_comp_size = 0

        for i in range(warmup + num_runs):
            rows, cols = (
                torch.ops.dietgpu.max_float_compressed_output_size(sub_ts)
                if use_float_codec
                else torch.ops.dietgpu.max_any_compressed_output_size(sub_ts)
            )

            comp = torch.empty([rows, cols], dtype=torch.uint8, device=sub_ts[0].device)
            sizes = torch.zeros([len(sub_ts)], dtype=torch.int, device=sub_ts[0].device)

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            comp, sizes, _ = torch.ops.dietgpu.compress_data(
                use_float_codec, sub_ts, False, temp_mem, comp, sizes
            )
            end.record()
            torch.cuda.synchronize()
            if i >= warmup:
                sub_comp_time += start.elapsed_time(end)

            sub_total_size, sub_comp_size, _ = calc_comp_ratio(sub_ts, sizes)

            out_ts = [torch.empty_like(tensor) for tensor in sub_ts]
            comp_ts = [*comp]

            out_status = torch.empty([len(sub_ts)], dtype=torch.uint8, device=sub_ts[0].device)
            out_sizes = torch.empty([len(sub_ts)], dtype=torch.int32, device=sub_ts[0].device)

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            torch.ops.dietgpu.decompress_data(
                use_float_codec, comp_ts, out_ts, False, temp_mem, out_status, out_sizes
            )
            end.record()
            torch.cuda.synchronize()
            if i >= warmup:
                sub_decomp_time += start.elapsed_time(end)

        total_comp_time += sub_comp_time / num_runs
        total_decomp_time += sub_decomp_time / num_runs
        total_size += sub_total_size
        comp_size += sub_comp_size

    return total_comp_time, total_decomp_time, total_size, comp_size


def _chunk_batches(items: List[Dict[str, torch.Tensor]], batch_size: int) -> List[List[Dict[str, torch.Tensor]]]:
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def run_case_batches(
    case_name: str,
    loaded_chunks: List[Dict[str, torch.Tensor]],
    kv_mode: str,
    split_layer: bool,
    split_head: bool,
    split_channel: bool,
    split_token: bool,
    token_mode: str,
    token_split_size: Optional[int],
    num_heads: int,
    num_channels: int,
    device: torch.device,
    codec: str,
    num_runs: int,
    warmup: int,
    temp_mem_bytes: int,
    merge_chunks: bool,
    limit_chunks: int,
    max_batch_units: Optional[int] = None,
) -> Dict[str, float]:
    batches = _chunk_batches(loaded_chunks, limit_chunks)

    total_comp_time = 0.0
    total_decomp_time = 0.0
    total_input_size = 0
    total_comp_size = 0
    total_unit_bytes = 0
    total_units = 0

    for batch in batches:
        if merge_chunks:
            k_merged = _merge_chunks([item["k"] for item in batch])
            v_merged = _merge_chunks([item["v"] for item in batch])
            units = build_case_tensors(
                k_cache=k_merged,
                v_cache=v_merged,
                kv_mode=kv_mode,
                num_heads=num_heads if split_head or split_channel else None,
                num_channels=num_channels if split_channel else None,
                split_layer=split_layer,
                split_head=split_head,
                split_channel=split_channel,
                split_token=split_token,
                token_mode=token_mode,
                token_split_size=token_split_size,
            )
        else:
            units = []
            for item in batch:
                units.extend(
                    build_case_tensors(
                        k_cache=item["k"],
                        v_cache=item["v"],
                        kv_mode=kv_mode,
                        num_heads=num_heads if split_head or split_channel else None,
                        num_channels=num_channels if split_channel else None,
                        split_layer=split_layer,
                        split_head=split_head,
                        split_channel=split_channel,
                        split_token=split_token,
                        token_mode=token_mode,
                        token_split_size=token_split_size,
                    )
                )

        unit_sizes = [u.numel() * u.element_size() for u in units]
        total_unit_bytes += sum(unit_sizes)
        total_units += len(unit_sizes)

        ts = [_flatten_to_device(u, device) for u in units]
        effective_max_batch_units = (
            max_batch_units if max_batch_units is not None else GLOBAL_MAX_BATCH_UNITS
        )
        comp_time, decomp_time, input_size, comp_size = benchmark(
            ts=ts,
            codec=codec,
            num_runs=num_runs,
            warmup=warmup,
            temp_mem_bytes=temp_mem_bytes,
            max_batch_units=effective_max_batch_units,
        )

        total_comp_time += comp_time
        total_decomp_time += decomp_time
        total_input_size += input_size
        total_comp_size += comp_size

    avg_unit_bytes = total_unit_bytes / total_units if total_units else 0
    comp_bw = (total_input_size / 1e9) / (total_comp_time * 1e-3) if total_comp_time > 0 else 0.0
    decomp_bw = (total_input_size / 1e9) / (total_decomp_time * 1e-3) if total_decomp_time > 0 else 0.0

    ratio = total_comp_size / total_input_size if total_input_size else 0.0
    return {
        "case": case_name,
        "avg_unit_bytes": avg_unit_bytes,
        "comp_time_ms": total_comp_time / len(batches) if batches else 0.0,
        "decomp_time_ms": total_decomp_time / len(batches) if batches else 0.0,
        "comp_bw_gbps": comp_bw,
        "decomp_bw_gbps": decomp_bw,
        "ratio": ratio,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark compression ratio/speed for entropy analysis cases"
    )
    parser.add_argument("--input-root", required=True, help="Root path of KV chunk files")
    parser.add_argument("--num-chunks", type=int, default=8, help="Total number of chunks to test")
    parser.add_argument(
        "--limit-chunks",
        type=int,
        default=8,
        help="Concurrent chunks per batch (num-chunks/limit-chunks batches)",
    )
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--num-channels", type=int, default=None)
    parser.add_argument(
        "--token-split-sizes",
        type=str,
        default="1,2,4,8,16,32,64,128",
        help="Comma-separated token split sizes for split_token cases",
    )
    parser.add_argument("--codec", choices=["any", "float"], default="float")
    parser.add_argument(
        "--allow-fp8",
        action="store_true",
        help="Allow benchmarking fp8 KV cache without dtype conversion",
    )
    parser.add_argument("--num-runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--temp-mem-bytes",
        type=int,
        default=384 * 1024 * 1024,
        help="Temporary GPU buffer size in bytes",
    )
    parser.add_argument(
        "--max-batch-units",
        type=int,
        default=DEFAULT_MAX_BATCH_UNITS,
        help="Max units per DietGPU call (sub-batch to avoid OOM)",
    )
    args = parser.parse_args()

    if args.limit_chunks <= 0:
        raise ValueError("limit-chunks must be >= 1")
    if args.num_chunks <= 0:
        raise ValueError("num-chunks must be >= 1")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")

    global GLOBAL_MAX_BATCH_UNITS
    GLOBAL_MAX_BATCH_UNITS = args.max_batch_units

    device = torch.device(args.device)
    load_dietgpu_library()

    files = sorted(glob.glob(os.path.join(args.input_root, "*", "chunk_*.pt")))
    if not files:
        files = sorted(glob.glob(os.path.join(args.input_root, "chunk_*.pt")))
    files = files[: args.num_chunks]
    if not files:
        raise FileNotFoundError("No KV chunk files found")

    num_heads = args.num_heads if args.num_heads is not None else DEFAULT_NUM_HEADS
    num_channels = args.num_channels if args.num_channels is not None else DEFAULT_NUM_CHANNELS

    token_split_sizes = [int(x) for x in args.token_split_sizes.split(",") if x.strip()]
    if not token_split_sizes:
        token_split_sizes = [1]

    loaded_chunks: List[Dict[str, torch.Tensor]] = []
    _fp8_warned = False
    for fpath in files:
        parent_dir = os.path.basename(os.path.dirname(fpath))
        filename = os.path.basename(fpath)
        chunk_id = f"{parent_dir}/{filename}"
        print(f"\n===== Loading Chunk: {chunk_id} =====")
        kv_chunk = _load_kv_chunk(fpath)
        if _is_fp8_dtype(kv_chunk.dtype) and not args.allow_fp8:
            raise RuntimeError(
                "Detected fp8 KV cache in benchmark input. "
                "Please re-run with --allow-fp8 to benchmark fp8 KV cache."
            )
        if _is_fp8_dtype(kv_chunk.dtype) and args.codec == "float" and not _fp8_warned:
            print(
                f"\n*** WARNING: FP8 ({kv_chunk.dtype}) data detected with float codec. "
                f"DietGPU float codec splits 1-byte FP8 into 2 bytes (comp+nonComp), "
                f"causing ~1.4x expansion. Auto-switching to 'any' (raw byte ANS) codec "
                f"for accurate compression ratios. ***\n"
            )
            _fp8_warned = True
        if kv_chunk.ndim != 4 or kv_chunk.shape[0] != 2:
            print(f"Skipping {fpath}: unexpected shape {kv_chunk.shape} (expected [2, L, T, D])")
            continue
        loaded_chunks.append(
            {
                "chunk_id": chunk_id,
                "k": kv_chunk[0].contiguous(),
                "v": kv_chunk[1].contiguous(),
            }
        )

    if not loaded_chunks:
        raise RuntimeError("No KV chunk files loaded")

    results: List[Dict[str, float]] = []

    results.append(
        run_case_batches(
            case_name="1.chunk_split_other_merged",
            loaded_chunks=loaded_chunks,
            kv_mode="combined",
            split_layer=False,
            split_head=False,
            split_channel=False,
            split_token=False,
            token_mode="per-layer",
            token_split_size=None,
            num_heads=num_heads,
            num_channels=num_channels,
            device=device,
            codec=args.codec,
            num_runs=args.num_runs,
            warmup=args.warmup,
            temp_mem_bytes=args.temp_mem_bytes,
            merge_chunks=False,
            limit_chunks=args.limit_chunks,
        )
    )
    results.append(
        run_case_batches(
            case_name="2.chunk_split_kv_split",
            loaded_chunks=loaded_chunks,
            kv_mode="split",
            split_layer=False,
            split_head=False,
            split_channel=False,
            split_token=False,
            token_mode="per-layer",
            token_split_size=None,
            num_heads=num_heads,
            num_channels=num_channels,
            device=device,
            codec=args.codec,
            num_runs=args.num_runs,
            warmup=args.warmup,
            temp_mem_bytes=args.temp_mem_bytes,
            merge_chunks=False,
            limit_chunks=args.limit_chunks,
        )
    )
    results.append(
        run_case_batches(
            case_name="3.chunk_split_kv_split_layer",
            loaded_chunks=loaded_chunks,
            kv_mode="split",
            split_layer=True,
            split_head=False,
            split_channel=False,
            split_token=False,
            token_mode="per-layer",
            token_split_size=None,
            num_heads=num_heads,
            num_channels=num_channels,
            device=device,
            codec=args.codec,
            num_runs=args.num_runs,
            warmup=args.warmup,
            temp_mem_bytes=args.temp_mem_bytes,
            merge_chunks=False,
            limit_chunks=args.limit_chunks,
        )
    )
    # results.append(
    #     run_case_batches(
    #         case_name="4.chunk_split_kv_split_layer_head",
    #         loaded_chunks=loaded_chunks,
    #         kv_mode="split",
    #         split_layer=True,
    #         split_head=True,
    #         split_channel=False,
    #         split_token=False,
    #         token_mode="per-layer",
    #         token_split_size=None,
    #         num_heads=num_heads,
    #         num_channels=num_channels,
    #         device=device,
    #         codec=args.codec,
    #         num_runs=args.num_runs,
    #         warmup=args.warmup,
    #         temp_mem_bytes=args.temp_mem_bytes,
    #         merge_chunks=False,
    #         limit_chunks=args.limit_chunks,
    #     )
    # )
    results.append(
        run_case_batches(
            case_name="5.chunk_split_kv_split_head",
            loaded_chunks=loaded_chunks,
            kv_mode="split",
            split_layer=False,
            split_head=True,
            split_channel=False,
            split_token=False,
            token_mode="per-layer",
            token_split_size=None,
            num_heads=num_heads,
            num_channels=num_channels,
            device=device,
            codec=args.codec,
            num_runs=args.num_runs,
            warmup=args.warmup,
            temp_mem_bytes=args.temp_mem_bytes,
            merge_chunks=False,
            limit_chunks=args.limit_chunks,
        )
    )

    for split_size in token_split_sizes:
        results.append(
            run_case_batches(
                case_name=f"6.chunk_split_token.size_{split_size}",
                loaded_chunks=loaded_chunks,
                kv_mode="combined",
                split_layer=False,
                split_head=False,
                split_channel=False,
                split_token=True,
                token_mode="merged-layer",
                token_split_size=split_size,
                num_heads=num_heads,
                num_channels=num_channels,
                device=device,
                codec=args.codec,
                num_runs=args.num_runs,
                warmup=args.warmup,
                temp_mem_bytes=args.temp_mem_bytes,
                merge_chunks=False,
                limit_chunks=args.limit_chunks,
            )
        )
        results.append(
            run_case_batches(
                case_name=f"7.chunk_split_token_kv_split.size_{split_size}",
                loaded_chunks=loaded_chunks,
                kv_mode="split",
                split_layer=False,
                split_head=False,
                split_channel=False,
                split_token=True,
                token_mode="merged-layer",
                token_split_size=split_size,
                num_heads=num_heads,
                num_channels=num_channels,
                device=device,
                codec=args.codec,
                num_runs=args.num_runs,
                warmup=args.warmup,
                temp_mem_bytes=args.temp_mem_bytes,
                merge_chunks=False,
                limit_chunks=args.limit_chunks,
            )
        )
        results.append(
            run_case_batches(
                case_name=f"7.1.chunk_split_token_kv_split_layer.size_{split_size}",
                loaded_chunks=loaded_chunks,
                kv_mode="split",
                split_layer=True,
                split_head=False,
                split_channel=False,
                split_token=True,
                token_mode="per-layer",
                token_split_size=split_size,
                num_heads=num_heads,
                num_channels=num_channels,
                device=device,
                codec=args.codec,
                num_runs=args.num_runs,
                warmup=args.warmup,
                temp_mem_bytes=args.temp_mem_bytes,
                merge_chunks=False,
                limit_chunks=args.limit_chunks,
            )
        )

    results.append(
        run_case_batches(
            case_name="8.chunk_merged_kv_split_layer_head",
            loaded_chunks=loaded_chunks,
            kv_mode="split",
            split_layer=True,
            split_head=True,
            split_channel=False,
            split_token=False,
            token_mode="per-layer",
            token_split_size=None,
            num_heads=num_heads,
            num_channels=num_channels,
            device=device,
            codec=args.codec,
            num_runs=args.num_runs,
            warmup=args.warmup,
            temp_mem_bytes=args.temp_mem_bytes,
            merge_chunks=True,
            limit_chunks=args.limit_chunks,
        )
    )
    results.append(
        run_case_batches(
            case_name="9.chunk_merged_kv_split_layer_head_channel",
            loaded_chunks=loaded_chunks,
            kv_mode="split",
            split_layer=True,
            split_head=True,
            split_channel=True,
            split_token=False,
            token_mode="per-layer",
            token_split_size=None,
            num_heads=num_heads,
            num_channels=num_channels,
            device=device,
            codec=args.codec,
            num_runs=args.num_runs,
            warmup=args.warmup,
            temp_mem_bytes=args.temp_mem_bytes,
            merge_chunks=True,
            limit_chunks=args.limit_chunks,
        )
    )
    results.append(
        run_case_batches(
            case_name="10.chunk_merged_kv_split_head_channel",
            loaded_chunks=loaded_chunks,
            kv_mode="split",
            split_layer=False,
            split_head=True,
            split_channel=True,
            split_token=False,
            token_mode="per-layer",
            token_split_size=None,
            num_heads=num_heads,
            num_channels=num_channels,
            device=device,
            codec=args.codec,
            num_runs=args.num_runs,
            warmup=args.warmup,
            temp_mem_bytes=args.temp_mem_bytes,
            merge_chunks=True,
            limit_chunks=args.limit_chunks,
        )
    )

    print("\n===== Compression Summary (avg over batches) =====")
    for row in results:
        unit_label = f"{int(row['avg_unit_bytes'])} bytes ({_format_bytes(int(row['avg_unit_bytes']))})"
        print(
            f"{row['case']} | Avg Granularity: {unit_label} | "
            f"Ratio: {row['ratio']:.4f}x | "
            f"Comp: {row['comp_time_ms']:.3f} ms, {row['comp_bw_gbps']:.2f} GB/s | "
            f"Decomp: {row['decomp_time_ms']:.3f} ms, {row['decomp_bw_gbps']:.2f} GB/s"
        )


if __name__ == "__main__":
    main()

import os
from typing import List, Optional, Tuple

import torch


def load_dietgpu_ops() -> None:
    if hasattr(torch.ops, "dietgpu") and hasattr(torch.ops.dietgpu, "compress_data_simple"):
        return
    lib_path = os.environ.get("DIETGPU_LIB_PATH", "/home/jzcai/CompressTransformer/dietgpu/build/lib/libdietgpu.so")
    torch.ops.load_library(lib_path)


def split_kv_groups(
    chunk: torch.Tensor,
    layer_group_size: int,
    kv_separate: bool,
) -> List[torch.Tensor]:
    if chunk.ndim == 4 and chunk.shape[0] == 2:
        num_layers = chunk.shape[1]
    elif chunk.ndim == 3:
        num_layers = chunk.shape[0]
    else:
        num_layers = chunk.shape[0]

    group_size = max(1, int(layer_group_size)) if layer_group_size > 0 else num_layers
    groups: List[torch.Tensor] = []

    if kv_separate:
        if chunk.ndim == 4 and chunk.shape[0] == 2:
            for kv_idx in range(2):
                for layer_start in range(0, num_layers, group_size):
                    layer_end = min(layer_start + group_size, num_layers)
                    groups.append(chunk[kv_idx, layer_start:layer_end].contiguous())
        else:
            for layer_start in range(0, num_layers, group_size):
                layer_end = min(layer_start + group_size, num_layers)
                groups.append(chunk[layer_start:layer_end].contiguous())
    else:
        if chunk.ndim == 4 and chunk.shape[0] == 2:
            for layer_start in range(0, num_layers, group_size):
                layer_end = min(layer_start + group_size, num_layers)
                groups.append(chunk[:, layer_start:layer_end].contiguous())
        else:
            for layer_start in range(0, num_layers, group_size):
                layer_end = min(layer_start + group_size, num_layers)
                groups.append(chunk[layer_start:layer_end].contiguous())
    return groups


def compress_dietgpu(
    chunk: torch.Tensor,
    layer_group_size: int,
    kv_separate: bool,
    temp_mem: torch.Tensor | None = None,
    use_compress_data: bool = False,
    sync_result: bool = True,
    temp_output_buf: torch.Tensor | None = None,
) -> Tuple[List[torch.Tensor], int]:
    load_dietgpu_ops()
    groups = split_kv_groups(chunk, layer_group_size, kv_separate)
    return compress_dietgpu_groups(
        groups,
        temp_mem=temp_mem,
        use_compress_data=use_compress_data,
        sync_result=sync_result,
        temp_output_buf=temp_output_buf,
    )


def _is_float_dtype(groups: List[torch.Tensor]) -> bool:
    """Determine if tensors should use float ANS path or byte ANS path."""
    dtype = groups[0].dtype
    # fp8 types are NOT float in DietGPU's sense — they use byte ANS
    if "float8" in str(dtype):
        return False
    # bf16, fp16, fp32 use float ANS
    if dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        return True
    return False


def compress_dietgpu_groups(
    groups: List[torch.Tensor],
    temp_mem: torch.Tensor | None = None,
    use_compress_data: bool = False,
    sync_result: bool = True,
    temp_output_buf: torch.Tensor | None = None,
) -> Tuple[List[torch.Tensor], int]:
    load_dietgpu_ops()
    is_float = _is_float_dtype(groups)

    if use_compress_data and temp_mem is not None:
        if is_float:
            rows, cols = torch.ops.dietgpu.max_float_compressed_output_size(groups)
        else:
            rows, cols = torch.ops.dietgpu.max_any_compressed_output_size(groups)
        if temp_output_buf is None or temp_output_buf.numel() < rows * cols:
            comp = torch.empty([rows, cols], dtype=torch.uint8, device=groups[0].device)
        else:
            comp = temp_output_buf.view(-1)[: rows * cols].view(rows, cols)

        sizes = torch.empty([len(groups)], dtype=torch.int, device=groups[0].device)
        comp, sizes, _ = torch.ops.dietgpu.compress_data(is_float, groups, False, temp_mem, comp, sizes)

        if not sync_result:
            return (comp, sizes), 0

        sizes_cpu = sizes.cpu()
        comp_list: List[torch.Tensor] = []
        comp_bytes = 0
        for i, size in enumerate(sizes_cpu.tolist()):
            size = int(size)
            comp_list.append(comp[i, :size])
            comp_bytes += size
        return comp_list, comp_bytes

    compressed = torch.ops.dietgpu.compress_data_simple(
        compress_as_float=is_float,
        ts_in=groups,
        checksum=False,
    )
    comp_list = list(compressed)
    comp_bytes = sum(t.numel() for t in comp_list)
    return comp_list, comp_bytes


def decompress_dietgpu(groups: List[torch.Tensor], compress_as_float: bool = True) -> List[torch.Tensor]:
    load_dietgpu_ops()
    result = torch.ops.dietgpu.decompress_data_simple(
        compress_as_float=compress_as_float,
        ts_in=groups,
        checksum=False,
    )
    return list(result)


__all__ = [
    "load_dietgpu_ops",
    "split_kv_groups",
    "compress_dietgpu",
    "compress_dietgpu_groups",
    "decompress_dietgpu",
]

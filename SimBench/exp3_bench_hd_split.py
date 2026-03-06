#!/usr/bin/env python3
"""
Experiment 3: Head/Channel dimension splitting benchmark for CompactKV.

Tests 4 splitting strategies on qwen3_bf16 (num_heads=8, head_dim=128, D=1024):
  1. per-head:               split D into 8 heads of 128 channels
  2. per-channel:            split D into groups of C channels (e.g. 128)
  3. per-head + per-layer:   per-head split + per-layer split
  4. per-channel + per-layer: per-channel split + per-layer split

Data is loaded with token-dimension chunking (--chunk-size controls T per chunk).
Batch dimension is along token chunks (--batch-size controls how many chunks
are compressed together).

To avoid generating excessive tiny tensors that crash DietGPU, we cap the
number of tensors per compress_data call via --max-tensors-in-flight (default 128).
"""

import argparse
import glob
import itertools
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from abc import ABC, abstractmethod


# ---------------------------------------------------------------------------
# DietGPU loader
# ---------------------------------------------------------------------------

def load_dietgpu_library() -> None:
    lib_path = os.environ.get(
        "DIETGPU_LIB_PATH", "/home/jzcai/dietgpu/build/lib/libdietgpu.so"
    )
    if torch.cuda.is_available():
        try:
            torch.zeros(1).cuda()
        except:
            pass
    if hasattr(torch.ops, "dietgpu") and hasattr(torch.ops.dietgpu, "compress_data"):
        return
    if os.path.exists(lib_path):
        try:
            torch.ops.load_library(lib_path)
        except Exception as e:
            print(f"Failed to load dietgpu lib: {e}")
    else:
        print(f"Warning: DietGPU library not found at {lib_path}")


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

_HAS_PRINTED_SHAPE = False


class L2CacheFlusher:
    def __init__(self, device: torch.device, flush_mb: int = 128):
        self.device = device
        self.flush_bytes = max(0, int(flush_mb)) * 1024 * 1024
        self._buf: Optional[torch.Tensor] = None

    def flush(self) -> None:
        if self.flush_bytes <= 0 or self.device.type != "cuda":
            return
        needed_el = self.flush_bytes
        if self._buf is None or self._buf.numel() < needed_el:
            self._buf = torch.empty(needed_el, dtype=torch.uint8, device=self.device)
        self._buf.zero_()
        torch.cuda.synchronize(self.device)


def analyze_tensor_shape(tensor: torch.Tensor, name: str = "tensor") -> None:
    shape = tensor.shape
    dtype = tensor.dtype
    print(f"[{name}] Shape: {shape} | Dtype: {dtype}")
    if len(shape) == 4 and shape[0] == 2:
        print(f"  > Dim 0 (size=2): KV pair")
        print(f"  > Dim 1 (size={shape[1]}): Layers (L)")
        print(f"  > Dim 2 (size={shape[2]}): Tokens (T)")
        print(f"  > Dim 3 (size={shape[3]}): Hidden (D = num_heads * head_dim)")


def load_kv_chunk(path: str, device: torch.device) -> torch.Tensor:
    global _HAS_PRINTED_SHAPE
    item = torch.load(path, map_location="cpu")
    if isinstance(item, dict) and "kv_2ltd" in item:
        kv = item["kv_2ltd"]
    else:
        kv = item
    if not _HAS_PRINTED_SHAPE:
        analyze_tensor_shape(kv, f"Sample Chunk: {os.path.basename(path)}")
        _HAS_PRINTED_SHAPE = True
    if not kv.is_contiguous():
        kv = kv.contiguous()
    return kv.to(device)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

class BenchmarkResult:
    def __init__(
        self,
        name: str,
        original_bytes: int,
        compressed_bytes: int,
        comp_time_ms: float,
        decomp_time_ms: float,
    ):
        self.name = name
        self.original_bytes = original_bytes
        self.compressed_bytes = compressed_bytes
        self.comp_time_ms = comp_time_ms
        self.decomp_time_ms = decomp_time_ms

    @property
    def compression_ratio(self) -> float:
        if self.compressed_bytes == 0:
            return 0.0
        return self.original_bytes / self.compressed_bytes

    @property
    def comp_throughput_gbps(self) -> float:
        if self.comp_time_ms <= 0:
            return 0.0
        return (self.original_bytes / 1e9) / (self.comp_time_ms / 1000.0)

    @property
    def decomp_throughput_gbps(self) -> float:
        if self.decomp_time_ms <= 0:
            return 0.0
        return (self.original_bytes / 1e9) / (self.decomp_time_ms / 1000.0)

    def __str__(self):
        return (
            f"{self.name:<55} | "
            f"Ratio: {self.compression_ratio:7.4g}x | "
            f"Comp: {self.comp_throughput_gbps:7.4g} GB/s | "
            f"Decomp: {self.decomp_throughput_gbps:7.4g} GB/s"
        )


# ---------------------------------------------------------------------------
# Compressor base
# ---------------------------------------------------------------------------

class Compressor(ABC):
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def compress_batch(
        self, tensors: List[torch.Tensor]
    ) -> Tuple[Any, float]:
        pass

    @abstractmethod
    def decompress_batch(
        self,
        compressed_data: Any,
        original_shapes: List[torch.Size],
        dtype: torch.dtype,
    ) -> Tuple[List[torch.Tensor], float]:
        pass


# ---------------------------------------------------------------------------
# DietGPU base compressor (with pre-allocation)
# ---------------------------------------------------------------------------

class DietGPUCompressor(Compressor):
    def __init__(self, name: str = "DietGPU", max_tensors_in_flight: int = 128):
        super().__init__(name)
        self.temp_mem = None
        self.max_out_mem = None
        self.sizes_mem = None
        self._decomp_out_cache: Dict = {}
        self.max_tensors_in_flight = max_tensors_in_flight

    def _ensure_temp_mem(self, device, tensors: List[torch.Tensor]):
        rows = len(tensors)
        is_float = "float" in str(tensors[0].dtype) and "float8" not in str(tensors[0].dtype)

        # 1. Compute temp bytes
        try:
            needed = torch.ops.dietgpu.compute_temp_bytes(is_float, tensors)
            target = int(needed * 1.5)
        except Exception:
            total_bytes = sum(t.numel() * t.element_size() for t in tensors)
            target = int(total_bytes * 3) + (64 << 20)

        target = max(target, 64 << 20)
        if self.temp_mem is None or self.temp_mem.numel() < target:
            self.temp_mem = torch.empty(target, dtype=torch.uint8, device=device)

        # 2. Output buffer
        try:
            if is_float:
                r, c = torch.ops.dietgpu.max_float_compressed_output_size(tensors)
            else:
                r, c = torch.ops.dietgpu.max_any_compressed_output_size(tensors)
            cols = int(c * 1.5) + 8192
            cols = (cols + 4095) // 4096 * 4096
        except Exception:
            max_el = max(t.numel() * t.element_size() for t in tensors)
            cols = int(max_el * 3.5) + 256 * 1024
            cols = (cols + 4095) // 4096 * 4096

        required_out_el = rows * cols
        if self.max_out_mem is None or self.max_out_mem.numel() < required_out_el:
            self.max_out_mem = torch.empty(required_out_el, dtype=torch.uint8, device=device)

        # 3. Sizes buffer
        if self.sizes_mem is None or self.sizes_mem.numel() < rows:
            self.sizes_mem = torch.empty(rows + 1024, dtype=torch.int32, device=device)

        return rows, cols

    def _get_decomp_outputs(
        self, shapes: List[torch.Size], dtype: torch.dtype, device
    ) -> List[torch.Tensor]:
        n = len(shapes)
        numel = shapes[0].numel() if shapes else 0
        cache_key = (n, numel, dtype)
        if cache_key in self._decomp_out_cache:
            cached = self._decomp_out_cache[cache_key]
            if len(cached) == n and cached[0].shape == shapes[0]:
                return cached
        outs = [torch.empty(s.numel(), dtype=dtype, device=device) for s in shapes]
        self._decomp_out_cache[cache_key] = outs
        return outs

    def _compress_sub_batch(
        self, tensors: List[torch.Tensor], is_float: bool
    ) -> Tuple[List[torch.Tensor], float]:
        """Compress a sub-batch that fits within max_tensors_in_flight."""
        rows, cols = self._ensure_temp_mem(tensors[0].device, tensors)
        n = len(tensors)
        out_buf_view = self.max_out_mem.view(-1)[: rows * cols].view(rows, cols)
        sizes_buf_view = self.sizes_mem[:n]

        torch.cuda.synchronize()
        start = time.perf_counter()

        torch.ops.dietgpu.compress_data(
            is_float, tensors, False, self.temp_mem, out_buf_view, sizes_buf_view
        )

        torch.cuda.synchronize()
        end = time.perf_counter()

        results = []
        sizes_cpu = sizes_buf_view.cpu()
        for i in range(n):
            s_val = int(sizes_cpu[i].item())
            results.append(out_buf_view[i, :s_val].clone())

        return results, (end - start) * 1000.0

    def _split_kv_separate(self, tensor: torch.Tensor) -> List[torch.Tensor]:
        """Split [2, L, T, D] into K=[L,T,D] and V=[L,T,D] for separate compression."""
        if tensor.dim() == 4 and tensor.shape[0] == 2:
            return [tensor[0].contiguous(), tensor[1].contiguous()]
        return [tensor]

    def compress_batch(
        self, tensors: List[torch.Tensor]
    ) -> Tuple[Any, float]:
        if not tensors:
            return ([], []), 0.0

        # Split KV and flatten
        flat_inputs: List[torch.Tensor] = []
        metadata: List[dict] = []
        for t in tensors:
            parts = self._split_kv_separate(t)
            flat_inputs.extend(parts)
            metadata.append({"n_parts": len(parts), "shape": t.shape})

        if not flat_inputs:
            return ([], metadata), 0.0

        is_float = "float" in str(flat_inputs[0].dtype) and "float8" not in str(flat_inputs[0].dtype)
        max_flight = self.max_tensors_in_flight

        # Sub-batch to stay within max_tensors_in_flight
        all_results = []
        total_time = 0.0
        for base in range(0, len(flat_inputs), max_flight):
            sub = flat_inputs[base : base + max_flight]
            try:
                res, t_ms = self._compress_sub_batch(sub, is_float)
                all_results.extend(res)
                total_time += t_ms
            except Exception as e:
                print(f"DietGPU compress error (sub-batch {base}): {e}")
                return ([], metadata), 0.0

        return (all_results, metadata), total_time

    def _decompress_sub_batch(
        self,
        compressed_data: List[torch.Tensor],
        shapes: List[torch.Size],
        dtype: torch.dtype,
        device,
        is_float: bool,
    ) -> Tuple[List[torch.Tensor], float]:
        out_tensors = self._get_decomp_outputs(shapes, dtype, device)

        torch.cuda.synchronize()
        start = time.perf_counter()

        torch.ops.dietgpu.decompress_data(
            is_float, compressed_data, out_tensors, False, self.temp_mem
        )

        torch.cuda.synchronize()
        end = time.perf_counter()

        final_res = [t.view(s) for t, s in zip(out_tensors, shapes)]
        return final_res, (end - start) * 1000.0

    def decompress_batch(
        self,
        compressed_data: Any,
        original_shapes: List[torch.Size],
        dtype: torch.dtype,
    ) -> Tuple[List[torch.Tensor], float]:
        if not compressed_data:
            return [], 0.0
        c_results, metadata = compressed_data
        if not c_results:
            return [], 0.0

        # Compute flat decompressed shapes from metadata
        flat_shapes: List[torch.Size] = []
        for m in metadata:
            shape = m["shape"]
            n_parts = m["n_parts"]
            if n_parts == 2 and len(shape) == 4 and shape[0] == 2:
                # K and V each are [L, T, D]
                part_shape = torch.Size([shape[1], shape[2], shape[3]])
                flat_shapes.append(part_shape)
                flat_shapes.append(part_shape)
            else:
                flat_shapes.append(torch.Size(shape))

        is_float = "float" in str(dtype) and "float8" not in str(dtype)
        device = c_results[0].device
        max_flight = self.max_tensors_in_flight

        all_results = []
        total_time = 0.0
        for base in range(0, len(c_results), max_flight):
            sub_c = c_results[base : base + max_flight]
            sub_s = flat_shapes[base : base + max_flight]
            try:
                res, t_ms = self._decompress_sub_batch(sub_c, sub_s, dtype, device, is_float)
                all_results.extend(res)
                total_time += t_ms
            except Exception as e:
                print(f"DietGPU decompress error (sub-batch {base}): {e}")
                return [], 0.0

        # Reconstruct original tensors from flat parts
        final = []
        idx = 0
        for m in metadata:
            shape = m["shape"]
            n_parts = m["n_parts"]
            if n_parts == 2 and len(shape) == 4 and shape[0] == 2:
                k_part = all_results[idx].view(shape[1], shape[2], shape[3])
                v_part = all_results[idx + 1].view(shape[1], shape[2], shape[3])
                out = torch.stack([k_part, v_part], dim=0)  # [2, L, T, D]
                final.append(out)
                idx += 2
            else:
                final.append(all_results[idx].view(shape))
                idx += 1

        return final, total_time


# ---------------------------------------------------------------------------
# CompactKV with Head/Channel splitting
# ---------------------------------------------------------------------------

class CompactKVHDCompressor(DietGPUCompressor):
    """
    CompactKV compressor with head (H) and channel (C) dimension splitting.

    split_mode:
        "per_head"    : D → num_heads groups of head_dim channels
        "per_channel" : D → groups of channel_group_size channels

    layer_split:
        True  → each layer is a separate compression unit (layer_group_size=1)
        False → all layers merged into one unit (layer_group_size=-1)
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        split_mode: str,
        layer_split: bool,
        channel_group_size: int = 128,
        max_tensors_in_flight: int = 128,
    ):
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.split_mode = split_mode
        self.layer_split = layer_split
        self.channel_group_size = channel_group_size

        # Build descriptive name
        D = num_heads * head_dim
        parts = ["CompactKV"]
        if split_mode == "per_head":
            parts.append(f"H{num_heads}")
        elif split_mode == "per_channel":
            parts.append(f"C{channel_group_size}")
        else:
            raise ValueError(f"Unknown split_mode: {split_mode}")

        if layer_split:
            parts.append("L1")
        else:
            parts.append("Lall")

        super().__init__("_".join(parts), max_tensors_in_flight=max_tensors_in_flight)

    def _split_hidden_dim(self, tensor_3d: torch.Tensor) -> List[torch.Tensor]:
        """Split a [L, T, D] or [T, D] tensor along the hidden dimension."""
        D = tensor_3d.shape[-1]

        if self.split_mode == "per_head":
            # D → [num_heads, head_dim]
            n_splits = self.num_heads
            split_size = self.head_dim
        elif self.split_mode == "per_channel":
            split_size = self.channel_group_size
            n_splits = (D + split_size - 1) // split_size
        else:
            return [tensor_3d]

        if D % split_size != 0:
            print(
                f"Warning: D={D} not divisible by split_size={split_size}, "
                f"skipping head/channel split"
            )
            return [tensor_3d]

        # Reshape [..., D] → [..., n_splits, split_size] and unbind
        orig_shape = list(tensor_3d.shape)
        new_shape = orig_shape[:-1] + [n_splits, split_size]
        reshaped = tensor_3d.reshape(new_shape)
        dim_to_split = len(new_shape) - 2
        chunks = torch.unbind(reshaped, dim=dim_to_split)
        return [c.contiguous() for c in chunks]

    def _split_tensor(self, kv_half: torch.Tensor) -> List[torch.Tensor]:
        """
        Split a single K or V tensor [L, T, D] into compression units.
        Returns a flat list of contiguous tensors.
        """
        L, T, D = kv_half.shape
        units = []

        if self.layer_split:
            # Per-layer: iterate over L
            for l_idx in range(L):
                layer_tensor = kv_half[l_idx]  # [T, D]
                h_chunks = self._split_hidden_dim(layer_tensor)
                units.extend(h_chunks)
        else:
            # All layers as one unit: [L, T, D]
            h_chunks = self._split_hidden_dim(kv_half)
            units.extend(h_chunks)

        return units

    def compress_batch(
        self, tensors: List[torch.Tensor]
    ) -> Tuple[Any, float]:
        if not tensors:
            return ([], []), 0.0

        flat_inputs: List[torch.Tensor] = []
        metadata: List[dict] = []

        for t in tensors:
            if t.dim() == 4 and t.shape[0] == 2:
                k, v = t[0], t[1]  # each [L, T, D]
                k_units = self._split_tensor(k)
                v_units = self._split_tensor(v)
                flat_inputs.extend(k_units)
                flat_inputs.extend(v_units)
                metadata.append(
                    {
                        "k_count": len(k_units),
                        "v_count": len(v_units),
                        "shape": t.shape,
                    }
                )
            else:
                flat_inputs.append(t.contiguous())
                metadata.append(
                    {
                        "k_count": 0,
                        "v_count": 0,
                        "count": 1,
                        "shape": t.shape,
                    }
                )

        if not flat_inputs:
            return ([], metadata), 0.0

        # Check minimum tensor size — DietGPU can fail on very small tensors
        min_bytes = min(t.numel() * t.element_size() for t in flat_inputs)
        max_bytes = max(t.numel() * t.element_size() for t in flat_inputs)
        if min_bytes < 8192:  # 8KB threshold per user spec
            print(
                f"  SKIP {self.name}: smallest unit is {min_bytes} bytes "
                f"(< 8KB threshold). Total units: {len(flat_inputs)}, "
                f"example shape: {flat_inputs[0].shape}"
            )
            return ([], metadata), 0.0

        print(
            f"  {self.name}: {len(flat_inputs)} units, "
            f"unit shape: {flat_inputs[0].shape}, "
            f"min={min_bytes/1024:.1f}KB, max={max_bytes/1024:.1f}KB"
        )

        # Compress flat units directly (bypass base compress_batch which does its own KV split)
        is_float = "float" in str(flat_inputs[0].dtype) and "float8" not in str(flat_inputs[0].dtype)
        max_flight = self.max_tensors_in_flight
        all_results: List[torch.Tensor] = []
        total_time = 0.0
        for base in range(0, len(flat_inputs), max_flight):
            sub = flat_inputs[base : base + max_flight]
            try:
                res, t_ms = self._compress_sub_batch(sub, is_float)
                all_results.extend(res)
                total_time += t_ms
            except Exception as e:
                print(f"CompactKV compress error (sub-batch {base}): {e}")
                return ([], metadata), 0.0

        return (all_results, metadata), total_time

    def decompress_batch(
        self,
        compressed_data: Any,
        original_shapes: List[torch.Size],
        dtype: torch.dtype,
    ) -> Tuple[List[torch.Tensor], float]:
        if not compressed_data:
            return [], 0.0
        c_results, metadata = compressed_data
        if not c_results:
            return [], 0.0

        # Compute expected decompressed shapes for each flat unit
        flat_shapes = self._compute_flat_unit_shapes(metadata)

        # Decompress flat units using DietGPU (handles sub-batching)
        is_float = "float" in str(dtype) and "float8" not in str(dtype)
        device = c_results[0].device
        max_flight = self.max_tensors_in_flight

        all_decomp: List[torch.Tensor] = []
        total_time = 0.0
        for base in range(0, len(c_results), max_flight):
            sub_c = c_results[base : base + max_flight]
            sub_s = flat_shapes[base : base + max_flight]
            try:
                res, t_ms = self._decompress_sub_batch(sub_c, sub_s, dtype, device, is_float)
                all_decomp.extend(res)
                total_time += t_ms
            except Exception as e:
                print(f"CompactKV decompress error (sub-batch {base}): {e}")
                return [], 0.0

        # Reconstruct original [2, L, T, D] tensors from decompressed units
        final = []
        idx = 0
        for m in metadata:
            shape = m["shape"]
            if len(shape) == 4 and shape[0] == 2:
                L, T, D = shape[1], shape[2], shape[3]
                k_units_n = m["k_count"]
                v_units_n = m["v_count"]
                k_units = all_decomp[idx : idx + k_units_n]
                idx += k_units_n
                v_units = all_decomp[idx : idx + v_units_n]
                idx += v_units_n
                k_half = self._reconstruct_half(k_units, L, T, D)
                v_half = self._reconstruct_half(v_units, L, T, D)
                out = torch.stack([k_half, v_half], dim=0)  # [2, L, T, D]
                final.append(out)
            else:
                count = m.get("count", 1)
                parts = all_decomp[idx : idx + count]
                idx += count
                # Just concatenate for non-KV tensors
                cat = torch.cat([p.view(-1) for p in parts], dim=0)
                final.append(cat.view(shape))
        return final, total_time

    def _reconstruct_half(
        self, units: List[torch.Tensor], L: int, T: int, D: int
    ) -> torch.Tensor:
        """Reconstruct [L, T, D] from split units."""
        if self.split_mode == "per_head":
            split_size = self.head_dim
        elif self.split_mode == "per_channel":
            split_size = self.channel_group_size
        else:
            split_size = D
        n_d_splits = D // split_size

        if self.layer_split:
            # units: L * n_d_splits tensors, each [T, split_size] or [T*split_size]
            layers = []
            idx = 0
            for l in range(L):
                parts = []
                for d in range(n_d_splits):
                    parts.append(units[idx].view(T, split_size))
                    idx += 1
                # Concatenate along D: [T, split_size] * n_d_splits → [T, D]
                layer = torch.cat(parts, dim=-1)  # [T, D]
                layers.append(layer)
            return torch.stack(layers, dim=0)  # [L, T, D]
        else:
            # units: n_d_splits tensors, each [L, T, split_size] or [L*T*split_size]
            parts = []
            for d in range(n_d_splits):
                parts.append(units[d].view(L, T, split_size))
            return torch.cat(parts, dim=-1)  # [L, T, D]

    def _compute_flat_unit_shapes(self, metadata: List[dict]) -> List[torch.Size]:
        shapes = []
        for m in metadata:
            shape = m["shape"]
            if len(shape) == 4 and shape[0] == 2:
                L, T, D = shape[1], shape[2], shape[3]
                unit_shapes = self._get_unit_shapes(L, T, D)
                shapes.extend(unit_shapes)  # K
                shapes.extend(unit_shapes)  # V
            else:
                numel = 1
                for s in shape:
                    numel *= s
                shapes.append(torch.Size([numel]))
        return shapes

    def _get_unit_shapes(self, L: int, T: int, D: int) -> List[torch.Size]:
        """Compute shapes of compression units after splitting."""
        if self.split_mode == "per_head":
            split_size = self.head_dim
        elif self.split_mode == "per_channel":
            split_size = self.channel_group_size
        else:
            split_size = D

        n_d_splits = D // split_size if D % split_size == 0 else 1

        shapes = []
        if self.layer_split:
            for _ in range(L):
                for _ in range(n_d_splits):
                    shapes.append(torch.Size([T, split_size]))
        else:
            for _ in range(n_d_splits):
                shapes.append(torch.Size([L, T, split_size]))
        return shapes


# ---------------------------------------------------------------------------
# Compressed size helper
# ---------------------------------------------------------------------------

def calculate_compressed_size(c_data: Any) -> int:
    if isinstance(c_data, torch.Tensor):
        return c_data.numel() * c_data.element_size()
    elif isinstance(c_data, (list, tuple)):
        return sum(calculate_compressed_size(item) for item in c_data)
    elif isinstance(c_data, dict):
        return sum(calculate_compressed_size(v) for v in c_data.values())
    return 0


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment(
    args, compressor: Compressor, file_paths: List[str]
) -> Optional[BenchmarkResult]:
    device = torch.device("cuda:0")

    # Load chunks on CPU, slicing along T
    chunks_cpu: List[torch.Tensor] = []
    for f in file_paths:
        if len(chunks_cpu) >= args.limit_chunks:
            break
        try:
            kv = load_kv_chunk(f, torch.device("cpu"))
            if len(kv.shape) == 4:
                T = kv.shape[2]
                for i in range(0, T, args.chunk_size):
                    end = min(i + args.chunk_size, T)
                    if end == i:
                        continue
                    sub = kv[:, :, i:end, :].contiguous()
                    chunks_cpu.append(sub)
                    if len(chunks_cpu) >= args.limit_chunks:
                        break
            else:
                chunks_cpu.append(kv)
        except Exception as e:
            print(f"Error loading {f}: {e}")

    if not chunks_cpu:
        return None

    # Move all to GPU
    chunks_gpu = [c.to(device) for c in chunks_cpu]
    del chunks_cpu
    torch.cuda.synchronize()

    l2_flusher = L2CacheFlusher(device=device, flush_mb=args.flush_l2_mb)

    total_comp_time = 0.0
    total_decomp_time = 0.0
    total_orig_bytes = 0
    total_comp_bytes = 0
    bs = args.batch_size

    # --- Data integrity verification ---
    # Compress + decompress a batch and check the data matches the original.
    try:
        v_batch = chunks_gpu[: min(bs, len(chunks_gpu))]
        v_data, _ = compressor.compress_batch(v_batch)
        v_out, _ = compressor.decompress_batch(
            v_data, [x.shape for x in v_batch], v_batch[0].dtype
        )
        if v_out:
            mismatch = False
            for idx_v, (orig, dec) in enumerate(zip(v_batch, v_out)):
                if orig.shape != dec.shape:
                    print(
                        f"  VERIFY FAIL [{compressor.name}] chunk {idx_v}: "
                        f"shape mismatch {orig.shape} vs {dec.shape}"
                    )
                    mismatch = True
                    continue
                if not torch.equal(orig, dec):
                    diff = (orig.float() - dec.float()).abs()
                    max_diff = diff.max().item()
                    n_diff = (diff > 0).sum().item()
                    print(
                        f"  VERIFY FAIL [{compressor.name}] chunk {idx_v}: "
                        f"{n_diff}/{orig.numel()} elements differ, max_diff={max_diff:.6f}"
                    )
                    mismatch = True
            if not mismatch:
                print(f"  VERIFY OK [{compressor.name}]: compress→decompress lossless ✓")
        del v_data, v_out
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"  VERIFY ERROR [{compressor.name}]: {e}")

    # Warmup
    try:
        w_batch = chunks_gpu[: min(bs, len(chunks_gpu))]
        l2_flusher.flush()
        w_res, _ = compressor.compress_batch(w_batch)
        l2_flusher.flush()
        compressor.decompress_batch(w_res, [x.shape for x in w_batch], w_batch[0].dtype)
        del w_res
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"Warmup failed for {compressor.name}: {e}") 

    for i in range(0, len(chunks_gpu), bs):
        batch_gpu = chunks_gpu[i : i + bs]
        l2_flusher.flush()

        c_data, c_time = compressor.compress_batch(batch_gpu)
        orig_bytes = sum(t.numel() * t.element_size() for t in batch_gpu)
        comp_bytes = calculate_compressed_size(c_data)

        l2_flusher.flush()
        _, d_time = compressor.decompress_batch(
            c_data, [t.shape for t in batch_gpu], batch_gpu[0].dtype
        )

        total_comp_time += c_time
        total_decomp_time += d_time
        total_orig_bytes += orig_bytes
        total_comp_bytes += comp_bytes

        del c_data

    return BenchmarkResult(
        compressor.name,
        total_orig_bytes,
        total_comp_bytes,
        total_comp_time,
        total_decomp_time,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Exp3: Head/Channel dimension splitting benchmark"
    )
    parser.add_argument(
        "--data-root",
        default="raw_kvcache/qwen3_bf16",
        help="Folder containing chunk_*.pt files",
    )
    parser.add_argument(
        "--chunk-sizes", type=int, nargs="+", default=[2048, 256, 512],
        help="Token chunk sizes along T to test (multiple values supported)",
    )
    parser.add_argument(
        "--limit-chunks", type=int, default=64, help="Total chunks to benchmark"
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size (token chunks)")
    parser.add_argument(
        "--flush-l2-mb",
        type=int,
        default=128,
        help="Flush this many MB on GPU before each timed phase (0 disables)",
    )
    parser.add_argument(
        "--num-heads", type=int, default=8, help="Number of KV heads in the model"
    )
    parser.add_argument(
        "--head-dim", type=int, default=128, help="Head dimension size"
    )
    parser.add_argument(
        "--channel-group-size",
        type=int,
        default=8,
        help="Channel group size for per-channel split (default 8 to differ from per-head)",
    )
    parser.add_argument(
        "--max-tensors-in-flight",
        type=int,
        default=128,
        help="Max tensors per DietGPU compress_data call to avoid OOM/crash",
    )
    parser.add_argument(
        "--modes",
        type=str,
        default="baseline,per_head,per_channel,per_head+layer,per_channel+layer",
        help="Comma-separated split modes to test (include 'baseline' for no-split)",
    )

    args = parser.parse_args()
    load_dietgpu_library()

    files = sorted(glob.glob(os.path.join(args.data_root, "*", "chunk_*.pt")))
    if not files:
        files = sorted(glob.glob(os.path.join(args.data_root, "chunk_*.pt")))
    if not files:
        print(f"No .pt files found in {args.data_root}")
        return

    # Parse modes
    requested_modes = [m.strip() for m in args.modes.split(",")]

    # Build configurations: (split_mode, layer_split)
    mode_map = {
        "baseline": (None, False),
        "per_head": ("per_head", False),
        "per_channel": ("per_channel", False),
        "per_head+layer": ("per_head", True),
        "per_channel+layer": ("per_channel", True),
    }

    configs = []
    for mode_name in requested_modes:
        if mode_name not in mode_map:
            print(f"Unknown mode: {mode_name}, skipping")
            continue
        split_mode, layer_split = mode_map[mode_name]
        configs.append((mode_name, split_mode, layer_split))

    D = args.num_heads * args.head_dim
    print(f"{'=' * 100}")
    print(f"Dataset: {args.data_root}")
    print(f"Chunk sizes (T): {args.chunk_sizes}")
    print(f"Batch size: {args.batch_size}")
    print(f"num_heads={args.num_heads}, head_dim={args.head_dim}, D={D}")
    print(f"channel_group_size={args.channel_group_size}")
    print(f"max_tensors_in_flight={args.max_tensors_in_flight}")
    print(f"Modes: {[c[0] for c in configs]}")
    print(f"{'=' * 100}")

    # Print expected unit shapes for each mode+chunk_size combo
    print(f"\n{'=' * 100}")
    print("EXPECTED UNIT SHAPES (per K or V half):")
    for cs in args.chunk_sizes:
        for mode_name, split_mode, layer_split in configs:
            if split_mode is None:
                shape_str = f"[{cs}, {D}]" if not layer_split else f"[{cs}, {D}]"
                n_units = 1
                unit_bytes = cs * D * 2  # bf16
                print(f"  T={cs:>4d} | {mode_name:<20s} | 1 unit/layer, shape [{cs}, {D}], {unit_bytes/1024:.1f} KB")
            elif split_mode == "per_head":
                ss = args.head_dim
                ng = args.num_heads
                if layer_split:
                    n_units = 36 * ng
                    unit_bytes = cs * ss * 2
                    print(f"  T={cs:>4d} | {mode_name:<20s} | {n_units} units (36L x {ng}H), shape [{cs}, {ss}], {unit_bytes/1024:.1f} KB")
                else:
                    n_units = ng
                    unit_bytes = 36 * cs * ss * 2
                    print(f"  T={cs:>4d} | {mode_name:<20s} | {n_units} units, shape [36, {cs}, {ss}], {unit_bytes/1024:.1f} KB")
            elif split_mode == "per_channel":
                ss = args.channel_group_size
                ng = D // ss
                if layer_split:
                    n_units = 36 * ng
                    unit_bytes = cs * ss * 2
                    print(f"  T={cs:>4d} | {mode_name:<20s} | {n_units} units (36L x {ng}C), shape [{cs}, {ss}], {unit_bytes/1024:.1f} KB")
                else:
                    n_units = ng
                    unit_bytes = 36 * cs * ss * 2
                    print(f"  T={cs:>4d} | {mode_name:<20s} | {n_units} units, shape [36, {cs}, {ss}], {unit_bytes/1024:.1f} KB")
    print(f"{'=' * 100}")

    all_results: List[Tuple[int, BenchmarkResult]] = []
    for chunk_size in args.chunk_sizes:
        args.chunk_size = chunk_size
        print(f"\n{'#' * 100}")
        print(f"### T = {chunk_size}")
        print(f"{'#' * 100}")

        for mode_name, split_mode, layer_split in configs:
            print(f"\n--- T={chunk_size} | {mode_name} ---")

            if split_mode is None:
                # Baseline DietGPU — no splitting, KV separate
                compressor = DietGPUCompressor(
                    name=f"DietGPU_baseline_T{chunk_size}",
                    max_tensors_in_flight=args.max_tensors_in_flight,
                )
            else:
                compressor = CompactKVHDCompressor(
                    num_heads=args.num_heads,
                    head_dim=args.head_dim,
                    split_mode=split_mode,
                    layer_split=layer_split,
                    channel_group_size=args.channel_group_size,
                    max_tensors_in_flight=args.max_tensors_in_flight,
                )

            res = run_experiment(args, compressor, files)
            if res:
                print(res)
                all_results.append((chunk_size, res))
            else:
                print(f"  No result for {mode_name}")
            torch.cuda.empty_cache()

    # Summary
    print(f"\n{'=' * 100}")
    print("SUMMARY")
    print(f"{'=' * 100}")
    header = f"{'T':>5s} | {'Name':<55s} | {'Ratio':>8s} | {'Comp GB/s':>10s} | {'Decomp GB/s':>11s}"
    print(header)
    print("-" * len(header))
    for cs, r in all_results:
        print(
            f"{cs:>5d} | {r.name:<55s} | "
            f"{r.compression_ratio:8.4f}x | "
            f"{r.comp_throughput_gbps:10.4f} | "
            f"{r.decomp_throughput_gbps:11.4f}"
        )


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.cuda.init()
    else:
        print("CUDA not available")
        exit(1)
    main()

# Example usage:
# python exp3_bench_hd_split.py \
#   --data-root raw_kvcache/qwen3_bf16 \
#   --chunk-sizes 2048 256 512 \
#   --batch-size 4 \
#   --num-heads 8 --head-dim 128 \
#   --channel-group-size 8 \
#   --max-tensors-in-flight 128 \
#   --modes baseline,per_head,per_channel,per_head+layer,per_channel+layer

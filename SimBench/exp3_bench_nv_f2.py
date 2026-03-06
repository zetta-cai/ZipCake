import argparse
import glob
import os
import time
import itertools
import torch
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any

# ==========================================
# Setup & Imports
# ==========================================

# Try to import nvcomp
try:
    import nvidia.nvcomp as nvcomp
    NVCOMP_AVAILABLE = True
except ImportError:
    try: 
        import nvcomp_compressor
        if nvcomp_compressor._NVCOMP_AVAILABLE:
            nvcomp = nvcomp_compressor._nvcomp
            NVCOMP_AVAILABLE = True
        else:
            NVCOMP_AVAILABLE = False
    except ImportError:
        NVCOMP_AVAILABLE = False
        print("Warning: nvcomp not found.")

def _format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024 or unit == "TB":
            return f"{size:.2f}{unit}"
        size /= 1024
    return f"{size:.2f}TB"

_HAS_PRINTED_SHAPE = False
def analyze_tensor_shape(tensor: torch.Tensor, name: str = "tensor") -> None:
    shape = tensor.shape
    dtype = tensor.dtype
    print(f"[{name}] Shape: {shape} | Dtype: {dtype}")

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

def calculate_compressed_size(c_data: Any) -> int:
    if isinstance(c_data, torch.Tensor):
        return c_data.numel() * c_data.element_size()
    elif isinstance(c_data, (list, tuple)):
        return sum(calculate_compressed_size(item) for item in c_data)
    elif isinstance(c_data, bytes):
        return len(c_data)
    # nvcomp specific checks
    elif hasattr(c_data, 'size') and not callable(c_data.size):
        return c_data.size
    elif hasattr(c_data, 'nbytes'):
        return c_data.nbytes
    return 0

# ==========================================
# Base Classes
# ==========================================

class BenchmarkResult:
    def __init__(self, name: str, original_bytes: int, compressed_bytes: int, comp_time_ms: float, decomp_time_ms: float):
        self.name = name
        self.original_bytes = original_bytes
        self.compressed_bytes = compressed_bytes
        self.comp_time_ms = comp_time_ms
        self.decomp_time_ms = decomp_time_ms

    @property
    def compression_ratio(self) -> float:
        if self.compressed_bytes == 0: return 0.0
        return self.original_bytes / self.compressed_bytes
    
    @property
    def comp_throughput_gbps(self) -> float:
        if self.comp_time_ms <= 0: return 0.0
        return (self.original_bytes / 1e9) / (self.comp_time_ms / 1000.0)

    @property
    def decomp_throughput_gbps(self) -> float:
        if self.decomp_time_ms <= 0: return 0.0
        return (self.original_bytes / 1e9) / (self.decomp_time_ms / 1000.0)
    
    def __str__(self):
        return (f"{self.name:<45} | "
                f"Ratio: {self.compression_ratio:6.2f}x | "
                f"Comp: {self.comp_throughput_gbps:6.2f} GB/s | "
                f"Decomp: {self.decomp_throughput_gbps:6.2f} GB/s")

class Compressor(ABC):
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def compress_batch(self, tensors: List[torch.Tensor]) -> Tuple[Any, float]:
        pass

    @abstractmethod
    def decompress_batch(self, compressed_data: Any, original_shapes: List[torch.Size], dtype: torch.dtype) -> Tuple[List[torch.Tensor], float]:
        pass

# ==========================================
# DietGPU / CompactKV Helpers
# ==========================================

def load_dietgpu_library() -> None:
    lib_path = os.environ.get("DIETGPU_LIB_PATH", "/home/jzcai/dietgpu/build/lib/libdietgpu.so")
    if torch.cuda.is_available():
        try: torch.zeros(1).cuda()
        except: pass

    if hasattr(torch.ops, "dietgpu") and hasattr(torch.ops.dietgpu, "compress_data"):
        return

    if os.path.exists(lib_path):
        try:
             torch.ops.load_library(lib_path)
        except Exception as e:
             print(f"Failed to load dietgpu lib: {e}")
    else:
        print(f"Warning: DietGPU library not found at {lib_path}")

class DietGPUCompressor(Compressor):
    def __init__(self, name="DietGPU"):
        super().__init__(name)
        self.temp_mem = None
        self.max_out_mem = None
        self.sizes_mem = None
        self.temp_mem_size_bytes = 1536 * 1024 * 1024 # 1.5GB default

    def _ensure_temp_mem(self, device, required_bytes: int, tensors: List[torch.Tensor] = None):
        target = max(self.temp_mem_size_bytes, int(required_bytes * 3.5))
        if self.temp_mem is None or self.temp_mem.numel() < target:
             self.temp_mem = torch.empty(target, dtype=torch.uint8, device=device)
        
        rows = len(tensors) if tensors else 1
        cols = 0
        if tensors:
             try:
                 is_float = "float" in str(tensors[0].dtype) and "float8" not in str(tensors[0].dtype)
                 if is_float:
                     r, c = torch.ops.dietgpu.max_float_compressed_output_size(tensors)
                 else:
                     r, c = torch.ops.dietgpu.max_any_compressed_output_size(tensors)
                 cols = int(c * 3.5) + 65536
                 cols = (cols + 4095) // 4096 * 4096
             except Exception:
                 max_el = max(t.numel() * t.element_size() for t in tensors)
                 cols = int(max_el * 3.5) + 256 * 1024 
                 cols = (cols + 4095) // 4096 * 4096
        else:
             cols = 1024*1024
             
        required_out_el = rows * cols
        if self.max_out_mem is None or self.max_out_mem.numel() < required_out_el:
             self.max_out_mem = torch.empty(required_out_el, dtype=torch.uint8, device=device)

        if self.sizes_mem is None or self.sizes_mem.numel() < rows:
             self.sizes_mem = torch.empty(rows + 1024, dtype=torch.int32, device=device)

        return rows, cols

    def compress_batch(self, tensors: List[torch.Tensor]) -> Tuple[Any, float]:
        if not tensors: return [], 0.0
        
        # Determine device from first tensor
        dev = tensors[0].device
        
        # Safety: Clone inputs to ensure they are contiguous, aligned, and owned by us
        # This prevents issues with slices of larger tensors or memory reused by others
        try:
            tensors_cloned = [t.clone().contiguous() for t in tensors]
        except Exception as e:
            print(f"CompactKV clone failed: {e}")
            return [], 0.0

        try:
            # Debug info
            # print(f"DEBUG: Processing {len(tensors_cloned)} tensors on {dev}")
            # print(f"DEBUG: Shapes example: {tensors_cloned[0].shape}, Dtype: {tensors_cloned[0].dtype}")

            required_bytes = sum(t.numel() * t.element_size() for t in tensors_cloned)
            
            # Use Cloned tensors for sizing
            rows, cols = self._ensure_temp_mem(dev, required_bytes, tensors_cloned)
            
            # Triple check buffer size vs requirement
            if self.max_out_mem.numel() < rows * cols:
                print(f"CRITICAL: Output buffer too small! {self.max_out_mem.numel()} < {rows}*{cols}")
                return [], 0.0

            torch.cuda.synchronize()
            start = time.perf_counter()
            
            is_float = "float" in str(tensors_cloned[0].dtype) and "float8" not in str(tensors_cloned[0].dtype)
            
            # View
            out_buf_view = self.max_out_mem.view(-1)[:rows*cols].view(rows, cols)
            sizes_buf_view = self.sizes_mem[:len(tensors_cloned)]
            
            # Call DietGPU
            torch.ops.dietgpu.compress_data(
                is_float,
                tensors_cloned,
                False, # no checksum
                self.temp_mem,
                out_buf_view,
                sizes_buf_view
            )

            torch.cuda.synchronize()
            end = time.perf_counter()
            
            results = []
            sizes_cpu = sizes_buf_view.cpu()
            for i, s in enumerate(sizes_cpu):
                s_val = int(s.item())
                # Copy out result 
                results.append(out_buf_view[i, :s_val].clone())
            
            return results, (end - start) * 1000.0
        except Exception as e:
            print(f"DietGPU Error during compress: {e}")
            import traceback
            traceback.print_exc()
            return [], 0.0

    def decompress_batch(self, compressed_data: Any, original_shapes: List[torch.Size], dtype: torch.dtype) -> Tuple[List[torch.Tensor], float]:
        if not compressed_data: return [], 0.0
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            is_float = "float" in str(dtype) and "float8" not in str(dtype)
            res = torch.ops.dietgpu.decompress_data_simple(is_float, compressed_data, False)
            torch.cuda.synchronize()
            end = time.perf_counter()
            # Reshape needed? The simple API returns decoded tensors.
            # We trust DietGPU output shape matches original if not flattened?
            # Actually dietgpu usually returns 1D tensors unless we reshape.
            # But the caller of decompress_batch expects a list of tensors.
            final_res = [t.view(s) for t, s in zip(res, original_shapes)]
            return final_res, (end - start) * 1000.0
        except Exception as e:
            print(f"DietGPU Decomp Error: {e}")
            return [], 0.0

class CompactKVCompressor(DietGPUCompressor):
    def __init__(self, layer_group_size: int = 1, token_split_size: int = -1, head_split_dims: Optional[Tuple[int, int]] = None, kv_mode: str = "separate"):
        self.layer_group_size = layer_group_size
        self.token_split_size = token_split_size
        self.head_split_dims = head_split_dims
        self.kv_mode = kv_mode
        
        name_parts = ["CompactKV"]
        if layer_group_size == -1: name_parts.append("L_all")
        else: name_parts.append(f"L_{layer_group_size}")
        if token_split_size == -1: name_parts.append("T_all")
        else: name_parts.append(f"T_{token_split_size}")
        if head_split_dims:
            H, C = head_split_dims
            if H > 0: name_parts.append(f"H_{H}")
            if C > 0: name_parts.append(f"C_{C}")
        name_parts.append(f"KV_{kv_mode}")
        super().__init__("_".join(name_parts))

    def _split_tensor(self, tensor: torch.Tensor) -> List[torch.Tensor]:
        # Helper to split tensor similar to NvcompTunedCompressor
        units = [tensor]
        if tensor.dim() == 3: # [L, T, D]
            L, T, D = tensor.shape
            if self.layer_group_size >= 1:
                new_units = []
                for t in units:
                    for l_start in range(0, L, self.layer_group_size):
                        sub_l = t[l_start : min(l_start + self.layer_group_size, L)]
                        new_units.append(sub_l.contiguous())
                units = new_units
        
        if self.token_split_size > 0:
            new_units = []
            for t in units:
                t_dim = 1 if t.dim() == 3 else (-1)
                if t_dim >= 0 and t.shape[t_dim] > self.token_split_size:
                    T_len = t.shape[t_dim]
                    for t_start in range(0, T_len, self.token_split_size):
                       sl = [slice(None)] * t.dim()
                       sl[t_dim] = slice(t_start, min(t_start + self.token_split_size, T_len))
                       new_units.append(t[tuple(sl)].contiguous())
                else:
                    new_units.append(t)
            units = new_units
            
        # Head split omitted for brevity if not used in requested params
        return units

    def compress_batch(self, tensors: List[torch.Tensor]) -> Tuple[Any, float]:
        if not tensors: return [], 0.0
        flat_inputs = []
        flat_shapes = []
        for t in tensors:
            if t.dim() == 4 and t.shape[0] == 2:
                if self.kv_mode == "separate":
                    k, v = t[0], t[1]
                    k_units = self._split_tensor(k)
                    v_units = self._split_tensor(v)
                    flat_inputs.extend(k_units)
                    flat_inputs.extend(v_units)
                    flat_shapes.extend([u.shape for u in k_units])
                    flat_shapes.extend([u.shape for u in v_units])
                else:
                    # combined logic
                    k, v = t[0], t[1] 
                    kv_combined = torch.cat([k, v], dim=-1).contiguous()
                    units = self._split_tensor(kv_combined)
                    flat_inputs.extend(units)
                    flat_shapes.extend([u.shape for u in units])
            else:
                units = self._split_tensor(t)
                flat_inputs.extend(units)
                flat_shapes.extend([u.shape for u in units])
        
        c_res, c_time = super().compress_batch(flat_inputs)
        return (c_res, flat_shapes), c_time
        
        # Use safer simple API to avoid illegal memory access in preallocated path
        try:
            is_float = "float" in str(flat_inputs[0].dtype) and "float8" not in str(flat_inputs[0].dtype)
            torch.cuda.synchronize()
            start = time.perf_counter()
            c_res = torch.ops.dietgpu.compress_data_simple(is_float, flat_inputs, False)
            torch.cuda.synchronize()
            end = time.perf_counter()
            return (list(c_res), metadata), (end - start) * 1000.0
        except Exception as e:
            print(f"CompactKV Error during compress: {e}")
            return [], 0.0

    def decompress_batch(self, compressed_data: Any, original_shapes: List[torch.Size], dtype: torch.dtype) -> Tuple[List[torch.Tensor], float]:
        if not compressed_data: return [], 0.0
        if isinstance(compressed_data, tuple) and len(compressed_data) == 2:
            c_res, flat_shapes = compressed_data
        else:
            c_res, flat_shapes = compressed_data, []

        if not c_res:
            return [], 0.0

        is_float = "float" in str(dtype) and "float8" not in str(dtype)

        device = None
        if isinstance(c_res, (list, tuple)) and c_res:
            device = c_res[0].device
        elif isinstance(c_res, torch.Tensor):
            device = c_res.device
        else:
            device = torch.device("cuda:0")

        # Pre-allocate output buffers to avoid StackDeviceMemory overflow
        if not flat_shapes:
            return [], 0.0

        element_size = torch.tensor([], dtype=dtype).element_size()
        required_bytes = int(sum(int(np.prod(s)) * element_size for s in flat_shapes))
        target = max(self.temp_mem_size_bytes, int(required_bytes * 2.0))
        if self.temp_mem is None or self.temp_mem.numel() < target:
            self.temp_mem = torch.empty(target, dtype=torch.uint8, device=device)

        ts_out = [torch.empty(s, dtype=dtype, device=device) for s in flat_shapes]

        torch.cuda.synchronize()
        start = time.perf_counter()
        torch.ops.dietgpu.decompress_data(
            is_float,
            c_res,
            ts_out,
            False,
            self.temp_mem
        )
        torch.cuda.synchronize()
        end = time.perf_counter()

        # Reconstruction logic skipped for benchmark throughput measurement
        return ts_out, (end - start) * 1000.0

# ==========================================
# Nvcomp Tuned Compressor
# ==========================================

class NvcompTunedCompressor(Compressor):
    def __init__(self, 
                 algorithm: str = "ans",
                 layer_group_size: int = 1, 
                 token_split_size: int = -1, 
                 head_split_dims: Optional[Tuple[int, int]] = None,
                 kv_mode: str = "separate"):
        """
        Adapts the CompactKV splitting logic to Nvcomp.
        algorithm: 'ans', 'gdeflate', 'lz4', 'snappy', 'zstd', 'bitcomp', 'cascaded'
        """
        
        self.layer_group_size = layer_group_size
        self.token_split_size = token_split_size
        self.head_split_dims = head_split_dims
        self.kv_mode = kv_mode
        self.algorithm_name = algorithm.lower()
        
        # Construct name
        name_parts = [f"Nvcomp_{self.algorithm_name.upper()}"]
        if layer_group_size == -1: name_parts.append("L_all")
        else: name_parts.append(f"L_{layer_group_size}")
        
        if token_split_size == -1: name_parts.append("T_all")
        else: name_parts.append(f"T_{token_split_size}")
        
        if head_split_dims:
            H, C = head_split_dims
            if H > 0: name_parts.append(f"H_{H}")
            if C > 0: name_parts.append(f"C_{C}")
            
        name_parts.append(f"KV_{kv_mode}")
        name_parts.append("BATCH")
        
        super().__init__("_".join(name_parts))
        
        self.codec = None
        if NVCOMP_AVAILABLE:
            try:
                # Map names to nvcomp constants if needed or just pass string
                # e.g. ANS, GDeflate, LZ4, Snappy, Bitcomp, Zstd, Cascaded
                algo_map = {
                    "ans": "ANS", "gdeflate": "GDeflate", "lz4": "LZ4", "snappy": "Snappy",
                    "zstd": "Zstd", "bitcomp": "Bitcomp", "cascaded": "Cascaded"
                }
                algo_str = algo_map.get(self.algorithm_name, "ANS")
                
                # User requested explicit type setting to <f2 (Float16)
                # According to nvcomp binding documentation, data_type should be an array-protocol string
                # e.g. "|u1" for uint8, "<f2" for float16.
                
                self.options = {}
                # Force <f2 for all algos that support it (ANS, LZ4, Bitcomp, Cascaded)
                # to ensure we benchmark 16-bit compression mode.
                self.options["data_type"] = "<f2"
                
                # Add logging of options *before* creating Codec
                print(f"Initializing Codec {algo_str} with options: {self.options}")
                
                # The python binding's __init__ takes **kwargs.
                # It does not list an 'options' parameter.
                # So we should unpack self.options into kwargs.
                self.codec = nvcomp.Codec(algorithm=algo_str, **self.options)
                
            except Exception as e:
                print(f"Error init nvcomp codec: {e}")
                self.codec = None
        else:
            self.codec = None


    def _split_tensor(self, tensor: torch.Tensor) -> List[torch.Tensor]:
        """
        Splits a single KV tensor [2, L, T, D] (or just [L, T, D]) into compression units.
        Logic borrowed from CompactKV to ensure identical chunking behavior.
        """
        units = [tensor]
        
        # 1. Layer Split
        if tensor.dim() == 3:
            L, T, D = tensor.shape
            if self.layer_group_size >= 1:
                new_units = []
                for t in units:
                    for l_start in range(0, L, self.layer_group_size):
                        sub_l = t[l_start : min(l_start + self.layer_group_size, L)]
                        new_units.append(sub_l)
                units = new_units
        elif tensor.dim() == 4 and tensor.shape[0] == 2:
            # Handle [2, L, T, D] combined case
            # We treat dim 1 as Layer dim
            _, L, T, D = tensor.shape
            if self.layer_group_size >= 1:
                new_units = []
                for t in units:
                    for l_start in range(0, L, self.layer_group_size):
                        # Slice along dim 1
                        sub_l = t[:, l_start : min(l_start + self.layer_group_size, L), :, :]
                        new_units.append(sub_l)
                units = new_units

        # 2. Token Split
        if self.token_split_size > 0:
            new_units = []
            for t in units:
                if t.dim() == 4: t_dim = 2 # [2, L, T, D]
                elif t.dim() == 3: t_dim = 1 # [L, T, D]
                elif t.dim() == 2: t_dim = 0 # [T, D] ??
                else: t_dim = -1
                
                if t_dim >= 0 and t.shape[t_dim] > self.token_split_size:
                    T_len = t.shape[t_dim]
                    for t_start in range(0, T_len, self.token_split_size):
                        sl = [slice(None)] * t.dim()
                        sl[t_dim] = slice(t_start, min(t_start + self.token_split_size, T_len))
                        new_units.append(t[tuple(sl)])
                else:
                    new_units.append(t)
            units = new_units

        # 3. Head Split
        if self.head_split_dims:
            H_split, C_split = self.head_split_dims
            # Head split
            if H_split > 1:
                new_units = []
                for t in units:
                    # Assume last dim is D = hidden_dim = num_heads * head_dim
                    # We treat it as splitting the last dimension
                    D = t.shape[-1]
                    chunk_d = D // H_split
                    if chunk_d * H_split != D:
                        # Fallback if not divisible, just keep original
                        new_units.append(t)
                        continue
                        
                    for h in range(H_split):
                        sl = [slice(None)] * t.dim()
                        sl[-1] = slice(h*chunk_d, (h+1)*chunk_d)
                        new_units.append(t[tuple(sl)])
                units = new_units
            
            # Channel split (C) inside chunk
            if C_split > 1:
                new_units_c = []
                for t in units:
                    D = t.shape[-1]
                    chunk_c = D // C_split
                    if chunk_c * C_split != D:
                        new_units_c.append(t)
                        continue
                    for c in range(C_split):
                        sl = [slice(None)] * t.dim()
                        sl[-1] = slice(c*chunk_c, (c+1)*chunk_c)
                        new_units_c.append(t[tuple(sl)])
                units = new_units_c

        return units

    @staticmethod
    def _append_encoded(results: List[Any], encoded: Any) -> None:
        if isinstance(encoded, (list, tuple)):
            results.extend(encoded)
        else:
            results.append(encoded)

    def compress_batch(self, tensors: List[torch.Tensor]) -> Tuple[Any, float]:
        if not self.codec: return [], 0.0

        metadata = []
        
        # Keep references to input tensors to prevent GC freeing CUDA memory 
        # while asynchronous nvcomp kernels are still reading them.
        keep_alive = []
        
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        try: 
            results = []
            
            # The user pointed out: "Batching across different chunks might be problematic, 
            # but chunk internal splitting allows batching together."
            # To ensure strict isolation between chunks (and avoid mixing statistics if nvcomp does so),
            # we should batch *per input tensor* (per chunk), but not across chunks.
            # i.e. For each chunk -> split into M parts -> batch encode M parts -> result.
            
            for t in tensors:
                # Split this specific chunk
                chunk_units = []
                mode = "unknown"
                
                if t.dim() == 4 and t.shape[0] == 2:
                    if self.kv_mode == "separate":
                        k, v = t[0], t[1]
                        k_units = self._split_tensor(k)
                        v_units = self._split_tensor(v)
                        chunk_units = k_units + v_units
                        mode = "separate"
                    else:
                        chunk_units = self._split_tensor(t)
                        mode = "combined"
                else:
                    chunk_units = self._split_tensor(t)
                
                if not chunk_units: continue
                
                metadata.append({"count": len(chunk_units), "shape": t.shape, "mode": mode})

                # View as uint8
                chunk_inputs_u8 = [x.contiguous().view(torch.uint8) for x in chunk_units]
                keep_alive.append(chunk_inputs_u8) # Prevent GC
                
                try:
                    # Encode this chunk's parts
                    if len(chunk_inputs_u8) > 1:
                        nv_arrays = [nvcomp.as_array(x) for x in chunk_inputs_u8]
                        chunk_res = self.codec.encode(nv_arrays)
                        self._append_encoded(results, chunk_res)
                    else:
                        for x in chunk_inputs_u8:
                            self._append_encoded(results, self.codec.encode(nvcomp.as_array(x)))
                    
                except Exception as e:
                    # Fallback to loop for this chunk if batch fails
                    for x in chunk_inputs_u8:
                        self._append_encoded(results, self.codec.encode(nvcomp.as_array(x)))

            torch.cuda.synchronize()
            # Now it's safe to clear references
            del keep_alive
            end = time.perf_counter()
            
            return (results, metadata), (end - start) * 1000.0
            
        except Exception as e:
            # Fallback or error reporting
            print(f"Nvcomp compression failed: {e}")
            import traceback
            traceback.print_exc()
            return [], 0.0

    def decompress_batch(self, compressed_data: Any, original_shapes: List[torch.Size], dtype: torch.dtype) -> Tuple[List[torch.Tensor], float]:
        if not compressed_data or not self.codec: return [], 0.0
        
        c_res, metadata = compressed_data
        
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        decomp_list = []
        current_idx = 0
        
        try:
            # Decode per chunk to match compression logic
            # Use metadata to identify boundaries
            if metadata:
                for meta in metadata:
                    count = meta["count"]
                    chunk_slice = c_res[current_idx : current_idx + count]
                    current_idx += count
                    
                    if not chunk_slice: continue

                    # Flatten any nested lists in case encoder returned list-like entries
                    flat_slice = []
                    for item in chunk_slice:
                        if isinstance(item, (list, tuple)):
                            flat_slice.extend(item)
                        else:
                            flat_slice.append(item)

                    try:
                        # Decode this chunk's parts
                        if len(flat_slice) > 1:
                            decoded_parts = self.codec.decode(flat_slice)
                            if isinstance(decoded_parts, list):
                                decomp_list.extend(decoded_parts)
                            else:
                                decomp_list.append(decoded_parts)
                        else:
                            for c in flat_slice:
                                decomp_list.append(self.codec.decode(c))
                    except Exception:
                         # Fallback loop
                         for c in flat_slice:
                             decomp_list.append(self.codec.decode(c))
            else:
                # Fallback if no metadata (shouldn't happen with updated compress)
                # Just try global decode
                try:
                    decomp_list = self.codec.decode(c_res)
                except Exception:
                    for c in c_res:
                        decomp_list.append(self.codec.decode(c))

            torch.cuda.synchronize()
            end = time.perf_counter()
            
            # Reconstruction omitted for benchmark speed as per exp1
            # But we return decomp_list
            
            return decomp_list, (end - start) * 1000.0
            
        except Exception as e:
            print(f"Nvcomp decompression failed: {e}")
            return [], 0.0


# ==========================================
# Main Execution
# ==========================================

def run_experiment(args, compressor, file_paths):
    device = torch.device("cuda:0")
    
    # Load chunks (CPU)
    chunks_cpu = []
    print(f"Loading up to {args.limit_chunks} chunks...")
    
    # Pre-calculate chunk splitting parameters
    chunk_len = args.chunk_size
    
    for f in file_paths:
        if len(chunks_cpu) >= args.limit_chunks: break
        try:
            kv = load_kv_chunk(f, torch.device("cpu"))
            
            # Logic from exp1: Split big file into smaller generic chunks based on args.chunk_size
            # This ensures all compressors see consistent "chunks" regardless of their internal splitting logic.
            if chunk_len > 0 and len(kv.shape) == 4 and kv.shape[0] == 2: # [2, L, T, D]
                 T_dim = 2
                 T = kv.shape[T_dim]
                 # If the file is bigger than chunk_len, we split it
                 for i in range(0, T, chunk_len):
                     end = min(i + chunk_len, T)
                     if end <= i: continue
                     # Create sub-chunk
                     sub = kv[:, :, i:end, :].contiguous()
                     chunks_cpu.append(sub)
                     if len(chunks_cpu) >= args.limit_chunks: break
            elif chunk_len > 0 and len(kv.shape) == 3: # Handle [L, T, D] maybe?
                 # Assuming T is dim 1
                 T_dim = 1
                 T = kv.shape[T_dim]
                 for i in range(0, T, chunk_len):
                     end = min(i + chunk_len, T)
                     if end <= i: continue
                     sub = kv[:, i:end, :].contiguous()
                     chunks_cpu.append(sub) 
                     if len(chunks_cpu) >= args.limit_chunks: break
            else:
                 # Fallback for unknown shapes or if chunk_len is 0
                 chunks_cpu.append(kv)
                 
        except Exception as e:
            print(f"Error loading {f}: {e}")
            
    if not chunks_cpu: return None
    
    # Only keep chunks that fit in GPU/Batch logic
    # We load onto GPU for the benchmark loop
    
    total_comp_time = 0.0
    total_decomp_time = 0.0
    total_orig_bytes = 0
    total_comp_bytes = 0
    bs = args.batch_size
    
    print(f"Running {compressor.name}...")
    
    # Warmup
    try:
        w_batch = [c.to(device) for c in chunks_cpu[:min(4, len(chunks_cpu))]]
        w_res, _ = compressor.compress_batch(w_batch)
        w_shapes = [t.shape for t in w_batch]
        w_dtype = w_batch[0].dtype if w_batch else None
        compressor.decompress_batch(w_res, w_shapes, w_dtype)
        del w_batch, w_res
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"Warmup failed: {e}")

    # Benchmark Loop
    for i in range(0, len(chunks_cpu), bs):
        batch_cpu = chunks_cpu[i:i+bs]
        
        # Memory Safety Check
        # Llama2 chunks (2GB) * 16 = 32GB, which might overflow GPU memory (e.g. 32GB V100).
        # We implementation micro-batching if necessary to avoid OOM or code=12 errors.
        
        try:
             # Try to load everything first if it fits
             # Calculate total size
             required_mem = sum(t.numel() * t.element_size() for t in batch_cpu)
             free_mem, total_mem = torch.cuda.mem_get_info(0)
             
             # Heuristic: Leave 30% for workspace
             if required_mem > free_mem * 0.7:
                 # Too big, switch to micro-batching (size=1)
                 print(f"Batch ({_format_bytes(required_mem)}) exceeds safe memory ({_format_bytes(free_mem)} free). Switching to serial execution for this batch.")
                 # micro_batches must be list of lists of tensors
                 # batch_cpu is list of tensors
                 micro_batches = [[c] for c in batch_cpu]
             else:
                 micro_batches = [batch_cpu]
                 
        except Exception:
             micro_batches = [[c] for c in batch_cpu]

        for micro_batch_cpu in micro_batches:
            batch_gpu = [c.to(device) for c in micro_batch_cpu]
            
            # Compress
            # Note: compressor.compress_batch returns (data, time)
            # data is typically (results_list, metadata)
            # We need to aggregate if we split, but here we just run sequentially for benchmark stats
            
            c_data, c_time = compressor.compress_batch(batch_gpu)
            
            # Stats
            orig_bytes = sum(t.numel() * t.element_size() for t in batch_gpu)
            comp_bytes = 0
            if isinstance(c_data, tuple): # (res, meta)
                comp_bytes = calculate_compressed_size(c_data[0])
            else:
                comp_bytes = calculate_compressed_size(c_data)
            
            # Decompress
            _, d_time = compressor.decompress_batch(c_data, [], batch_gpu[0].dtype)
            
            total_comp_time += c_time
            total_decomp_time += d_time
            total_orig_bytes += orig_bytes
            total_comp_bytes += comp_bytes
            
            del batch_gpu, c_data
            torch.cuda.empty_cache()
        
    return BenchmarkResult(compressor.name, total_orig_bytes, total_comp_bytes, total_comp_time, total_decomp_time)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-roots", nargs='+', required=True)
    parser.add_argument("--limit-chunks", type=int, default=128)
    # batch-size argument will be overridden by loop
    
    # Tuning params (defaults ignored for this specific test plan)
    parser.add_argument("--layer-groups", type=str, default="1")
    parser.add_argument("--token-splits", type=str, default="-1")
    parser.add_argument("--kv-modes", type=str, default="separate")

    # Algorithms to test
    parser.add_argument("--algos", type=str, default="Zstd,ANS") 
    parser.add_argument("--chunk-size", type=int, default=256, help="Token Chunk Size")
    # Removed --compare-unit as requested to remove Unit tests
    parser.add_argument("--run-tuning", action="store_true", help="Enable permutations")
    
    args = parser.parse_args()
    
    # Initialize DietGPU
    load_dietgpu_library()
    
    # Find files
    files = []
    for root in args.data_roots:
        f = sorted(glob.glob(os.path.join(root, "*", "chunk_*.pt")))
        if not f: f = sorted(glob.glob(os.path.join(root, "chunk_*.pt")))
        files.extend(f)
    
    if not files:
        print("No files found.")
        return

    # print(f"{'='*60}")
    # print(f"NVCOMP vs CompactKV BENCHMARK")
    # print(f"Files: {len(files)} (Limit: {args.limit_chunks})")
    # print(f"Combinations: Batch=[1,2,4], L=[1,2,4]")
    # print(f"{'='*60}")
    
    # combinations = itertools.product([1, 2, 4], [1, 2, 4]) # batch_size, L
    
    # for bs, lg in combinations:
    #     args.batch_size = bs
    #     print(f"\n>>> Mode: BatchSize={bs}, LayerGroup={lg}")
        
    #     # 1. Nvcomp Tuned (ANS)
    #     # Using separate KV mode as default unless specified otherwise? 
    #     # User didn't specify KV mode, assuming separate or default.
    #     nv_comp = NvcompTunedCompressor(
    #         algorithm="ans",
    #         layer_group_size=lg,
    #         token_split_size=-1,
    #         kv_mode="separate"
    #     )
        
    #     # 2. CompactKV (DietGPU)
    #     ckv_comp = CompactKVCompressor(
    #         layer_group_size=lg,
    #         token_split_size=-1,
    #         kv_mode="separate"
    #     )
        
    #     # Run
    #     res_nv = run_experiment(args, nv_comp, files)
    #     if res_nv: print(res_nv)
        
    #     res_ckv = run_experiment(args, ckv_comp, files)
    #     if res_ckv: print(res_ckv)

if __name__ == "__main__":
    if torch.cuda.is_available(): torch.cuda.init()
    main()
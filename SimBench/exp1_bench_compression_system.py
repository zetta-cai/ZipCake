
import argparse
import glob
import os
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
import torch
import numpy as np

# Try to import nvcomp
try:
    import nvidia.nvcomp as nvcomp
    NVCOMP_AVAILABLE = True
except ImportError:
    try: 
        # Fallback to local file if installed there or check if we can mock for testing
        # But for real run we need it. 
        # Check if nvcomp_compressor works
        import nvcomp_compressor
        if nvcomp_compressor._NVCOMP_AVAILABLE:
            import nvidia.nvcomp as nvcomp
            NVCOMP_AVAILABLE = True
        else:
            NVCOMP_AVAILABLE = False
    except ImportError:
        NVCOMP_AVAILABLE = False

# Try to import dietgpu
# Expecting dietgpu to be loaded via torch.ops or similar as in entropy_benchmark.py
is_f2=False

def load_dietgpu_library() -> None:
    lib_path = os.environ.get("DIETGPU_LIB_PATH", "/home/jzcai/dietgpu/build/lib/libdietgpu.so")
    # lib_path = os.environ.get("DIETGPU_LIB_PATH", "/home/jzcai/CompressTransformer/dietgpu/build/lib/libdietgpu.so")
    # Ensure CUDA is initialized before loading external CUDA libs
    if torch.cuda.is_available():
        try:
             # This might help establish context
             torch.cuda.init()
        except: 
             pass

    # Also check if already loaded
    if hasattr(torch.ops, "dietgpu") and hasattr(torch.ops.dietgpu, "compress_data"):
        return

    if os.path.exists(lib_path):
        try:
             torch.ops.load_library(lib_path)
        except Exception as e:
             print(f"Error loading dietgpu lib: {e}")
    else:
        print(f"Warning: DietGPU library not found at {lib_path}")


def _format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024 or unit == "TB":
            return f"{size:.2f}{unit}"
        size /= 1024
    return f"{size:.2f}TB"


def analyze_tensor_shape(tensor: torch.Tensor, name: str = "tensor") -> None:
    """
    Analyze and print tensor shape, dtype, and estimated dimension meanings.
    Assumes standard format [2, L, T, D] for KV cache.
    """
    shape = tensor.shape
    dtype = tensor.dtype
    print(f"\n[{name}] Shape: {shape} | Dtype: {dtype}")

    if len(shape) == 4 and shape[0] == 2:
        print(f"  > Dim 0 (size=2): KV pair (Key, Value)")
        print(f"  > Dim 1 (size={shape[1]}): Layers (L)")
        print(f"  > Dim 2 (size={shape[2]}): Tokens (T) - Sequence Length")
        print(f"  > Dim 3 (size={shape[3]}): Hidden Dimension (D) - Heads * Head_Dim")
    elif len(shape) == 3:
        # Possibly [L, T, D] or [Batch, T, D]?
        print(f"  > Dim 0 (size={shape[0]}): Unknown (Maybe Layers or Batch?)")
        print(f"  > Dim 1 (size={shape[1]}): Unknown (Maybe Tokens?)")
        print(f"  > Dim 2 (size={shape[2]}): Unknown (Maybe Hidden Dim?)")
    else:
        print(f"  > Structure not recognized as standard [2, L, T, D]")


_HAS_PRINTED_SHAPE = False

def load_kv_chunk(path: str, device: torch.device) -> torch.Tensor:
    global _HAS_PRINTED_SHAPE
    # print(f"Loading {path}...") # Reduce noise if loading many
    item = torch.load(path, map_location="cpu")
    if isinstance(item, dict) and "kv_2ltd" in item:
        kv = item["kv_2ltd"]
    else:
        kv = item
    
    # Analyze structure before moving to device
    if not _HAS_PRINTED_SHAPE:
        analyze_tensor_shape(kv, f"Raw Chunk Sample: {os.path.basename(path)}")
        _HAS_PRINTED_SHAPE = True
    
    # kv is usually [2, L, T, D]
    if not kv.is_contiguous():
        kv = kv.contiguous()
    return kv.to(device)


class BenchmarkResult:
    def __init__(self, name: str, original_bytes: int, compressed_bytes: int, comp_time_ms: float, decomp_time_ms: float):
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
        if self.comp_time_ms <= 0: return 0.0
        return (self.original_bytes / 1e9) / (self.comp_time_ms / 1000.0)

    @property
    def decomp_throughput_gbps(self) -> float:
        if self.decomp_time_ms <= 0: return 0.0
        return (self.original_bytes / 1e9) / (self.decomp_time_ms / 1000.0)
    
    def __str__(self):
        return (f"{self.name:<25} | "
                f"Ratio: {self.compression_ratio:6.2f}x | "
                f"Comp: {self.comp_throughput_gbps:6.2f} GB/s | "
                f"Decomp: {self.decomp_throughput_gbps:6.2f} GB/s")


class Compressor(ABC):
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def compress_batch(self, tensors: List[torch.Tensor]) -> Tuple[Any, float]:
        """Returns (compressed_data_list_or_batch, time_ms)"""
        pass

    @abstractmethod
    def decompress_batch(self, compressed_data: Any, original_shapes: List[torch.Size], dtype: torch.dtype) -> Tuple[List[torch.Tensor], float]:
        """Returns (decompressed_tensors_list, time_ms)"""
        pass

    # Deprecated single item API wrapper
    def compress(self, tensor: torch.Tensor) -> Tuple[Any, float]:
        return self.compress_batch([tensor])

    def decompress(self, compressed_data: Any, original_shape: torch.Size, dtype: torch.dtype) -> Tuple[torch.Tensor, float]:
        res, t = self.decompress_batch(compressed_data, [original_shape], dtype)
        return res[0], t


class NvcompStandardCompressor(Compressor):
    def __init__(self, algorithm: str):
        super().__init__(f"nvCOMP Standard {algorithm}")
        self.algorithm = algorithm
        self.codec = None
        
        # Ensure CUDA is initialized before creating codec
        if torch.cuda.is_available():
            try: torch.cuda.init()
            except: pass
            
        if NVCOMP_AVAILABLE:
            try:
                # Map names to nvcomp constants
                algo_map = {
                    "ans": "ANS", "cascaded": "Cascaded", "gdeflate": "GDeflate",
                    "lz4": "LZ4", "bitcomp": "Bitcomp", "zstd": "Zstd"
                }
                algo_name = algo_map.get(algorithm.lower(), algorithm) 
                if algo_name == "ANS" and is_f2 == True:
                    self.options = {"data_type": "<f2"}
                    self.codec = nvcomp.Codec(algorithm="ANS", **self.options)
                else:
                    self.codec = nvcomp.Codec(algorithm=algo_name)
            except Exception as e:
                print(f"Failed to init nvCOMP codec {algorithm}: {e}")
        
    def compress_batch(self, tensors: List[torch.Tensor]) -> Tuple[Any, float]:
        if not self.codec: return [], 0.0
        
        # nvCOMP currently does not expose a clean high-level batched API in the python binding used here easily,
        # or we treat it as loose python loop for now unless we merge tensors.
        # Merging tensors into one big buffer is better for throughput. 
        # But user asked to keep chunks separate or compress as batch?
        # User said: "input as a batch".
        # nvCOMP's python codec.encode takes a single tensor.
        # However, nvcomp.BatchManager exists in C++, maybe not in this binding?
        # Let's try to concat if possible, or loop. Concat is expensive. 
        # For fair comparison with DietGPU (which batches), we should loop efficiently or use concat if valid.
        
        # Let's loop for now but measure time purely for compression
        
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        results = []
        for t in tensors:
            # View as bytes (uint8)
            input_view = t.contiguous().view(torch.uint8)
            comp_output = self.codec.encode(input_view)
            results.append(comp_output)
        
        torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        return results, (end_time - start) * 1000.0

    def decompress_batch(self, compressed_data: Any, original_shapes: List[torch.Size], dtype: torch.dtype) -> Tuple[List[torch.Tensor], float]:
        if not self.codec: return [], 0.0

        torch.cuda.synchronize()
        start = time.perf_counter()
        
        results = []
        for i, c_data in enumerate(compressed_data):
            output_uint8 = self.codec.decode(c_data)
            
            # Reshape
            if isinstance(output_uint8, torch.Tensor):
                 out = output_uint8.view(dtype).reshape(original_shapes[i])
            else:
                 out = torch.as_tensor(output_uint8, device=torch.cuda.current_device()).view(dtype).reshape(original_shapes[i])
            results.append(out)
        
        torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        return results, (end_time - start) * 1000.0



# Placeholder for extended nvCOMP (splitting BF16)
class NvcompExtendedCompressor(Compressor):
    """
    Extended nvCOMP compressor for BF16 data using exponent/mantissa decomposition.
    
    Strategy:
    - Decompose BF16 into 8-bit exponent and 8-bit sign+mantissa
    - Compress only the exponent (has lower entropy, more compressible)
    - Keep sign+mantissa uncompressed
    
    UNSUPPORTED ALGORITHMS:
    - Cascaded: Designed for integer RLE compression, internally treats uint8 as int32
      (4 bytes grouped together), causing decode to return 1/4 of expected size
    - LZ4: Block-based algorithm with fixed block sizes, similar int32 treatment
    - Bitcomp: Bit-level delta encoding optimized for 32-bit integers
    
    These algorithms return incorrect sizes when used with raw uint8 byte streams
    because they assume structured integer data.
    """
    UNSUPPORTED_ALGORITHMS = {"cascaded", "bitcomp", "lz4"}
    
    def __init__(self, algorithm: str):
        super().__init__(f"nvCOMP Extended {algorithm}")
        self.algorithm = algorithm
        self.algorithm_lower = algorithm.lower()
        
        # Only create base compressor for supported algorithms
        if self.algorithm_lower in self.UNSUPPORTED_ALGORITHMS:
            self.base_compressor = None
            self.supported = False
        else:
            self.base_compressor = NvcompStandardCompressor(algorithm)
            self.supported = True
    
    def _decompose_bf16(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Batch-friendly if tensor is a large concatenated tensor
        # Check cache or local implementation
        if hasattr(torch.ops, "nvcomp_extensions") and hasattr(torch.ops.nvcomp_extensions, "decompose_bf16"):
             return torch.ops.nvcomp_extensions.decompose_bf16(tensor)

        try:
             import nvcomp_compressor
             if hasattr(nvcomp_compressor, 'decompose_bf16'):
                 return nvcomp_compressor.decompose_bf16(tensor, use_cuda=True)
        except ImportError:
            pass
            
        # Fallback using bitwise operations
        t_int32 = tensor.view(torch.int16).to(torch.int32) & 0xFFFF
        high = (t_int32 >> 8).to(torch.uint8)
        low = (t_int32 & 0xFF).to(torch.uint8)
        
        # Exponent = ((high & 0x7F) << 1) | (low >> 7)
        exponent = ((high & 0x7F) << 1) | (low >> 7)
        
        # Sign+Mantissa = (high & 0x80) | (low & 0x7F)
        sign_mantissa = (high & 0x80) | (low & 0x7F)
        
        return exponent, sign_mantissa

    def _compose_bf16(self, exponent: torch.Tensor, residual: torch.Tensor, original_shape: torch.Size) -> torch.Tensor:
         try:
             import nvcomp_compressor
             if hasattr(nvcomp_compressor, 'compose_bf16'):
                 return nvcomp_compressor.compose_bf16(exponent, residual, original_shape, use_cuda=True)
         except ImportError:
            pass

         # Fallback
         exp = exponent.to(torch.int16)
         sm = residual.to(torch.int16)
         
         high = (sm & 0x80) | ((exp >> 1) & 0x7F)
         low = ((exp & 1) << 7) | (sm & 0x7F)
         
         t_short = (high << 8) | low
         return t_short.view(torch.bfloat16).reshape(original_shape)

    def compress_batch(self, tensors: List[torch.Tensor]) -> Tuple[Any, float]:
        # User request: Compress each chunk individually and pack them (simulate serialization).
        
        # Skip if algorithm is unsupported for uint8 data
        if not self.supported:
            return [], 0.0
        
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        packed_results = []
        
        # Ensure imports
        try:
            import nvcomp_compressor as nc_lib
            # Also ensure proper CUDA context if needed
        except ImportError:
            raise RuntimeError("nvcomp_compressor module required for NvcompExtendedCompressor")

        for t in tensors:
            # View as flat for decomposition
            t_flat = t.view(-1)
            orig_numel = t_flat.numel()  # Original number of BF16 elements
            
            # Decompose
            exponent, residual = self._decompose_bf16(t_flat)
            
            # Compress Exponent
            if self.base_compressor.codec:
                # nvcomp expects contiguous input
                exp_in = exponent.contiguous().view(torch.uint8)
                exp_out = self.base_compressor.codec.encode(exp_in)
            else:
                exp_out = exponent
            
            # Pack Process: [Compressed Exponent | Residual]
            
            # 1. Convert to Torch Tensor and Get Size
            # IMPORTANT: Synchronize CUDA before accessing nvcomp output to avoid segfault
            torch.cuda.synchronize()
            
            if hasattr(exp_out, 'numel') and hasattr(exp_out, 'view'):
                 # Already a tensor
                 exp_tensor = exp_out.contiguous()
                 exp_size = exp_out.numel()
            else:
                 # It's an nvcomp Array - need careful conversion
                 # Some codecs (GDeflate, Zstd) may have issues with DLPack
                 try:
                     # Try to get size safely
                     if hasattr(exp_out, 'size'):
                         exp_size = exp_out.size
                     elif hasattr(exp_out, '__len__'):
                         exp_size = len(exp_out)
                     else:
                         # Fallback: estimate based on input
                         exp_size = exp_in.numel()
                 except Exception:
                     exp_size = exp_in.numel()
                 
                 # Convert using helper with fallback strategies
                 exp_tensor = None
                 
                 # Strategy 1: Try direct torch.as_tensor (safest for some nvcomp versions)
                 try:
                     exp_tensor = torch.as_tensor(exp_out, device=t.device, dtype=torch.uint8)
                     if exp_tensor.numel() > 0:
                         exp_tensor = exp_tensor[:exp_size].contiguous()
                         exp_size = exp_tensor.numel()
                 except Exception:
                     pass
                 
                 # Strategy 2: Use helper function
                 if exp_tensor is None:
                     try:
                         raw_tensor = nc_lib.nvcomp_array_to_torch(exp_out, t.device)
                         exp_tensor = raw_tensor[:exp_size].contiguous()
                         exp_size = exp_tensor.numel()
                     except Exception:
                         pass
                 
                 # Strategy 3: Copy through CPU (slow but safe)
                 if exp_tensor is None:
                     try:
                         import numpy as np
                         if hasattr(exp_out, 'cpu'):
                             exp_np = np.array(exp_out.cpu(), copy=True)
                         else:
                             exp_np = np.frombuffer(bytes(exp_out), dtype=np.uint8)
                         exp_tensor = torch.from_numpy(exp_np[:exp_size].copy()).to(device=t.device)
                         exp_size = exp_tensor.numel()
                     except Exception as e:
                         raise RuntimeError(f"Failed to convert nvcomp array: {e}")

            res_size = residual.numel()
            
            # 2. Allocate contiguous buffer with header
            # Format: [8 bytes: orig_numel as int64 | compressed_exp | residual]
            # Use 8 bytes for alignment
            header_size = 8
            packed = torch.empty(header_size + exp_size + res_size, dtype=torch.uint8, device=t.device)
            
            # 3. Write header (original numel for proper decompression)
            # Store as int64 tensor and view as uint8 for safe copying
            header_tensor = torch.tensor([orig_numel], dtype=torch.int64, device=t.device)
            packed[:header_size].copy_(header_tensor.view(torch.uint8))
            
            # 4. Copy data
            packed[header_size:header_size + exp_size].copy_(exp_tensor.view(-1))
            packed[header_size + exp_size:].copy_(residual.view(torch.uint8).view(-1))
            
            packed_results.append(packed)

        torch.cuda.synchronize()
        end = time.perf_counter()
        
        return packed_results, (end - start) * 1000.0

    def decompress_batch(self, compressed_data: Any, original_shapes: List[torch.Size], dtype: torch.dtype) -> Tuple[List[torch.Tensor], float]:
        # Skip if algorithm is unsupported
        if not self.supported:
            return [], 0.0
            
        if dtype != torch.bfloat16:
             return self.base_compressor.decompress_batch(compressed_data, original_shapes, dtype)
             
        # compressed_data is a list of packed tensors [c_exp | res]
        
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        results = []
        
        for i, packed in enumerate(compressed_data):
            # Read header to get original numel
            header_size = 8
            # Read header as int64
            orig_numel = packed[:header_size].view(torch.int64).item()
            
            # deduce lengths based on stored original size
            numel = original_shapes[i].numel()
            # Residual size is numel (1 byte per element for sign+mantissa)
            res_size = orig_numel  # Use stored original size
            exp_size = packed.numel() - header_size - res_size
            
            # Debug info for troubleshooting
            # print(f"DEBUG: packed={packed.numel()}, numel={numel}, orig_numel={orig_numel}, exp_size={exp_size}, res_size={res_size}")
            
            # 1. Unpack (skip header)
            c_exp = packed[header_size:header_size + exp_size]
            residual = packed[header_size + exp_size:]
            
            # 2. Decompress Exponent
            if self.base_compressor.codec:
                 exponent_raw = self.base_compressor.codec.decode(c_exp)
                 # IMPORTANT: Synchronize CUDA before accessing decoded output
                 torch.cuda.synchronize()
                 
                 # Ensure tensor and uint8 view with safe conversion
                 if hasattr(exponent_raw, 'numel') and hasattr(exponent_raw, 'view'): 
                     exponent = exponent_raw.view(torch.uint8)
                 else:
                     # nvcomp array - convert safely
                     exponent = None
                     try:
                         exponent = torch.as_tensor(exponent_raw, device='cuda', dtype=torch.uint8)
                     except Exception:
                         pass
                     
                     if exponent is None:
                         try:
                             import nvcomp_compressor as nc_lib
                             exponent = nc_lib.nvcomp_array_to_torch(exponent_raw, packed.device)
                         except Exception:
                             pass
                     
                     if exponent is None:
                         try:
                             import numpy as np
                             if hasattr(exponent_raw, 'cpu'):
                                 exp_np = np.array(exponent_raw.cpu(), copy=True)
                             else:
                                 exp_np = np.frombuffer(bytes(exponent_raw), dtype=np.uint8)
                             exponent = torch.from_numpy(exp_np.copy()).to(device='cuda')
                         except Exception as e:
                             raise RuntimeError(f"Failed to convert nvcomp decode output: {e}")
            else:
                 exponent = c_exp

            # 3. Recompose
            # Debug info
            # print(f"DEBUG decompress: exponent.numel()={exponent.numel()}, residual.numel()={residual.numel()}, orig_numel={orig_numel}")
            
            # Ensure exponent has correct size - slice or error if too small
            if exponent.numel() >= orig_numel:
                exponent = exponent[:orig_numel].contiguous()
            else:
                raise RuntimeError(f"Exponent size mismatch: got {exponent.numel()}, expected {orig_numel}")
            
            # Ensure residual has correct size
            if residual.numel() >= orig_numel:
                residual = residual[:orig_numel].contiguous()
            else:
                raise RuntimeError(f"Residual size mismatch: got {residual.numel()}, expected {orig_numel}")
            
            sub_output = self._compose_bf16(exponent, residual, (orig_numel,))
            
            # 4. Reshape
            results.append(sub_output.view(original_shapes[i]))

        torch.cuda.synchronize()
        end = time.perf_counter()
        
        return results, (end - start) * 1000.0




class DietGPUCompressor(Compressor):
    def __init__(self):
        super().__init__("DietGPU")
        self.temp_mem = None
        self.max_out_mem = None
        self.sizes_mem = None
        self.temp_mem_size_bytes = 1536 * 1024 * 1024 # 1.5GB default


    def _ensure_temp_mem(self, device, required_bytes: int, tensors: List[torch.Tensor] = None):
        # 1. Scratch Memory
        if self.temp_mem_size_bytes < required_bytes * 3:
             self.temp_mem_size_bytes = int(required_bytes * 3.5) # Increase limit if needed
             
        target = max(self.temp_mem_size_bytes, int(required_bytes * 2.5))
        
        if self.temp_mem is None or self.temp_mem.numel() < target:
             try:
                 self.temp_mem = None
                 torch.cuda.empty_cache()
                 self.temp_mem = torch.empty(target, dtype=torch.uint8, device=device)
             except torch.cuda.OutOfMemoryError:
                 # Fallback
                 torch.cuda.empty_cache()
                 self.temp_mem = torch.empty(required_bytes + 50*1024*1024, dtype=torch.uint8, device=device)

        # 2. Output Buffer & Sizes
        rows, cols = 0, 0
        if tensors:
            rows = len(tensors)
            try:
                r, c = torch.ops.dietgpu.max_float_compressed_output_size(tensors)
                if r > 0 and c > 0: rows, cols = r, c
            except: pass
            
            if cols == 0:
                 # Fallback
                 max_el = max(t.numel() * t.element_size() for t in tensors)
                 cols = int(max_el * 1.2 + 8192)

            req_out = rows * cols
            # Check for max_out_mem existence first (init might not have it yet if we didn't update init)
            if not hasattr(self, 'max_out_mem') or self.max_out_mem is None or self.max_out_mem.numel() < req_out:
                self.max_out_mem = torch.empty(req_out, dtype=torch.uint8, device=device)
            
            if not hasattr(self, 'sizes_mem') or self.sizes_mem is None or self.sizes_mem.numel() < rows:
                self.sizes_mem = torch.empty(rows, dtype=torch.int32, device=device)

        return rows, cols

    def compress_batch(self, tensors: List[torch.Tensor]) -> Tuple[Any, float]:
        if not tensors: return [], 0.0
        
        try:
            device = tensors[0].device
            include_alloc = (self.name == "DietGPU") 
            # (self.name == "DietGPU")
            
            # PRE-ALLOCATION PHASE
            rows, cols = 0, 0
            if not include_alloc:
                rows, cols = self._ensure_temp_mem(
                    tensors[0].device,
                    sum(t.numel() * t.element_size() for t in tensors),
                    tensors,
                )
                # Ensure output/sizes buffers are sized from actual tensors
            
            torch.cuda.synchronize()
            start = time.perf_counter()
            
            if include_alloc:
                # Include sizing/allocation in timing when requested
                rows, cols = self._ensure_temp_mem(
                    tensors[0].device,
                    sum(t.numel() * t.element_size() for t in tensors),
                    tensors,
                )
            # print(rows, cols)
            # Execution
            is_float = True
            if "float8" in str(tensors[0].dtype): is_float = False
            
            # Use low-level api to utilize pre-allocated memory
            # View output buffer as [rows, cols]
            # If _ensure_temp_mem failed or didn't set max_out_mem, we crash.
            # So _ensure_temp_mem MUST set self.max_out_mem and self.sizes_mem and self.temp_mem
            
            if self.max_out_mem is None: # fallback if update failed
                 # use simple
                 compressed = torch.ops.dietgpu.compress_data_simple(is_float, tensors, False)
                 torch.cuda.synchronize()
                 end = time.perf_counter()
                 return list(compressed), (end-start)*1000.0

            # User request: Issue chunks individually but asynchronously
            # This means we loop and call dietgpu on single-item lists
            
            # We still use the large pre-allocated buffers, but slice them manually 
            # to provide independent memory for each call.
            
            # View output buffer as [rows, cols]
            # Careful: we need to ensure each call writes to a unique part of memory.
            # If we treat out_buf as [rows, cols], then row i corresponds to tensor i.
            
            out_buf_view = self.max_out_mem.view(-1)[:rows*cols].view(rows, cols)
            sizes_buf_view = self.sizes_mem[:len(tensors)]
            
            # Loop and issue async commands
            for i, t in enumerate(tensors):
                # Prepare single-item input
                t_list = [t]
                
                # Slices for this specific chunk
                # out_buf_slice: [1, cols] because compress_data expects [num_in, max_out_size]
                out_buf_slice = out_buf_view[i:i+1, :] 
                sizes_buf_slice = sizes_buf_view[i:i+1]
                
                # Note: temp_mem is shared. DietGPU kernel usually uses temp_mem as scratch.
                # If multiple kernels run concurrently on same stream, sharing temp_mem is safe 
                # because they serialize in execution on the GPU stream.
                # If they were on different streams, this would be a race condition.
                # Here we are in one python thread, likely one default stream (or current stream).
                
                torch.ops.dietgpu.compress_data(
                    is_float, 
                    t_list, 
                    False, 
                    self.temp_mem, 
                    out_buf_slice, 
                    sizes_buf_slice
                )
            
            torch.cuda.synchronize()
            end = time.perf_counter()
            
            # Extract result views (outside timer)
            res_list = []
            sizes_cpu = sizes_out.cpu() if 'sizes_out' in locals() else sizes_buf_view.cpu()
            
            # Since we wrote into the big buffer at strictly defined rows, we can read back from it
            # sizes_buf_view has been updated by the kernels
            for i, s in enumerate(sizes_cpu):
                s_val = int(s.item())
                res_list.append(out_buf_view[i, :s_val])
                
            return res_list, (end - start) * 1000.0
            
        except Exception as e:
            # Fallback to simple if something goes wrong with custom alloc
            print(f"Fallback to simple due to: {e}")
            torch.cuda.synchronize()
            start = time.perf_counter()
            c = torch.ops.dietgpu.compress_data_simple(tensors[0].dtype!=torch.uint8, tensors, False)
            torch.cuda.synchronize()
            end = time.perf_counter()
            return list(c), (end-start)*1000.0

    def decompress_batch(self, compressed_data: Any, original_shapes: List[torch.Size], dtype: torch.dtype) -> Tuple[List[torch.Tensor], float]:
        # compressed_data is the list of compressed tensors
        if not compressed_data: return [], 0.0
        
        is_float = True
        if "float8" in str(dtype): is_float = False

        torch.cuda.synchronize()
        start = time.perf_counter()
        
        decompressed_list = torch.ops.dietgpu.decompress_data_simple(
            compress_as_float=is_float,
            ts_in=compressed_data,
            checksum=False
        )
        
        torch.cuda.synchronize()
        end = time.perf_counter()
        
        # Reshape results
        final_results = []
        for i, t in enumerate(decompressed_list):
            final_results.append(t.view(original_shapes[i]))

        return final_results, (end - start) * 1000.0



class CompactKVCompressor(DietGPUCompressor):
    def __init__(self):
        super().__init__()
        self.name = "CompactKV"
    
    def compress_batch(self, tensors: List[torch.Tensor]) -> Tuple[Any, float]:
        if not tensors: return [], 0.0
        
        # 1. Pre-process: Chunking (KV separate + per-layer separate)
        # Assuming input tensors are [2, L, T, D] or similar
        # We need to flatten them into a list of [T, D] or [1, T, D] tensors per layer
        
        all_units = []
        metadata = [] # To reconstruct later: (original_shape, num_layers)
        
        flat_inputs = []
        
        # We process all batches.
        for t in tensors:
            # t shape: [2, L, T, D] usually
            if t.dim() == 4 and t.shape[0] == 2:
                # KV split
                k = t[0] # [L, T, D]
                v = t[1] # [L, T, D]
                
                L = k.shape[0]
                # K layers
                for l in range(L):
                    flat_inputs.append(k[l])
                # V layers
                for l in range(L):
                    flat_inputs.append(v[l])

            else:
                # Fallback for non-standard shapes
                flat_inputs.append(t)
        
        # Allocation (Excluded from timer as requested)
        # We need to allocate enough for all these small tensors.
        required_bytes = sum(t.numel() * t.element_size() for t in flat_inputs)
        rows, cols = self._ensure_temp_mem(tensors[0].device, required_bytes, flat_inputs)
        
        
        # Start Timing
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        is_float = True
        dtype = tensors[0].dtype
        if "float8" in str(dtype): is_float = False
        
        # We need to guard against empty list
        if not flat_inputs:
             torch.cuda.synchronize()
             end = time.perf_counter()
             return [], (end-start)*1000.0

        try:
            # Use compress_data (batched)
            out_view = self.max_out_mem.view(-1)[:rows*cols].view(rows, cols)
            sizes_view = self.sizes_mem[:rows]
            
            torch.ops.dietgpu.compress_data(
                is_float,
                flat_inputs,
                False, # no checksum
                self.temp_mem,
                out_view,
                sizes_view
            )
            
            torch.cuda.synchronize()
            end = time.perf_counter()
            
            # Extraction (outside timer)
            results = []
            sizes_cpu = sizes_view.cpu()
            for i, s in enumerate(sizes_cpu):
                s_val = int(s.item())
                results.append(out_view[i, :s_val].clone())
                
            return results, (end - start) * 1000.0

        except Exception as e:
            print(f"CompactKV Error: {e}")
            return [], 0.0

    def decompress_batch(self, compressed_data: Any, original_shapes: List[torch.Size], dtype: torch.dtype) -> Tuple[List[torch.Tensor], float]:
        # compressed_data is list of [compressed_k_l0, k_l1..., v_l0...]
        # original_shapes corresponds to the ORIGINAL tensors [2, L, T, D] passed to compress_batch
        
        if not compressed_data: return [], 0.0
        
        # Pre-allocate output buffers
        # Calculate total elements
        try:
            total_elements = sum(shape.numel() for shape in original_shapes)
        except:
            total_elements = 0
            
        if total_elements == 0: return [], 0.0
        
        # Ensure temp_mem is available for StackDeviceMemory
        if self.temp_mem is None:
             self._ensure_temp_mem(compressed_data[0].device if compressed_data else torch.device('cuda'), 1024*1024*128)
             
        # Allocate one large buffer to reduce overhead
        # Note: All original tensors must reside on same device as compressed data
        device = compressed_data[0].device if compressed_data else torch.device('cuda')
        
        # We need to construct the list of output views corresponding to compressed_data
        ts_out = []
        final_results = []
        
        try:
            # Main Allocation
            full_buffer = torch.empty(total_elements, dtype=dtype, device=device)
            
            offset = 0
            unit_idx = 0
            
            for shape in original_shapes:
                numel = shape.numel()
                if offset + numel > total_elements: break
                
                # Slice for this chunk
                chunk_flat = full_buffer[offset : offset + numel]
                offset += numel
                
                # View as actual shape [2, L, T, D]
                chunk_reshaped = chunk_flat.view(shape)
                final_results.append(chunk_reshaped)
                
                if len(shape) == 4 and shape[0] == 2:
                    L, T, D = shape[1], shape[2], shape[3]
                    # We need 2*L slices of [T, D]
                    # K part: chunk_reshaped[0] -> [L, T, D]
                    # V part: chunk_reshaped[1] -> [L, T, D]
                    
                    k_part = chunk_reshaped[0]
                    v_part = chunk_reshaped[1]
                    
                    for l in range(L):
                        ts_out.append(k_part[l])
                    for l in range(L):
                        ts_out.append(v_part[l])
                        
                    unit_idx += 2 * L
                else:
                    # Fallback
                    ts_out.append(chunk_reshaped)
                    unit_idx += 1

            if len(ts_out) != len(compressed_data):
                print(f"CompactKV Warning: ts_out len {len(ts_out)} != compressed_data len {len(compressed_data)}")
                # return [], 0.0

            torch.cuda.synchronize()
            start = time.perf_counter()
            
            is_float = "float8" not in str(dtype)
            
            # Use advanced decompress_data with pre-allocated outputs
            # Signature: (bool compress_as_float, Tensor[] ts_in, Tensor[] ts_out, bool checksum, Tensor temp_mem)
            torch.ops.dietgpu.decompress_data(
                is_float,
                compressed_data,
                ts_out,
                False,
                self.temp_mem
            )
            
            torch.cuda.synchronize()
            end = time.perf_counter()
            
            return final_results, (end - start) * 1000.0

        except Exception as e:
            print(f"CompactKV Decomp Error: {e}")
            import traceback
            traceback.print_exc()
            return [], 0.0



class CacheGenACCompressor(Compressor):
    def __init__(self): super().__init__("CacheGen AC")
    def compress_batch(self, tensors: List[torch.Tensor]): return tensors, 0.0
    def decompress_batch(self, data, shapes, dtype): return data, 0.0

class Int8Quantizer(Compressor):
    def __init__(self): super().__init__("INT8 Quant")
    def compress_batch(self, tensors): return tensors, 0.0
    def decompress_batch(self, data, shapes, dtype): return data, 0.0

class Int4Quantizer(Compressor):
    def __init__(self): super().__init__("INT4 Quant")
    def compress_batch(self, tensors): return tensors, 0.0
    def decompress_batch(self, data, shapes, dtype): return data, 0.0


def calculate_compressed_size(c_data: Any) -> int:
    """Recursively calculate size of compressed payload in bytes."""
    if isinstance(c_data, torch.Tensor):
        return c_data.numel() * c_data.element_size()
    elif isinstance(c_data, (list, tuple)):
        return sum(calculate_compressed_size(item) for item in c_data)
    elif hasattr(c_data, 'size') and not callable(c_data.size): # nvcomp CompressedData
        return c_data.size
    elif hasattr(c_data, 'compressed_size'):
        return c_data.compressed_size
    elif hasattr(c_data, 'nbytes'): # numpy
        return c_data.nbytes
    return 0

def run_benchmark(args, compressors: List[Compressor], file_list: List[str]):
    device = torch.device("cuda:0")
    print(f"Loading {args.limit_chunks} chunks (Size: {args.chunk_size})...")
    
    # Calculate memory limits
    # Each chunk: 2 * L * chunk_size * D * element_size
    # For bf16: 2 * 36 * 256 * 1024 * 2 = ~36MB per chunk
    # Limit GPU chunks to avoid OOM (keep ~10GB for compression buffers)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory
    # Reserve 12GB for compression operations
    available_for_chunks = max(gpu_mem - 12 * 1024**3, 4 * 1024**3)
    estimated_chunk_size = 2 * 36 * args.chunk_size * 1024 * 2  # approximate
    # set max_gpu_chunks = batch_size to ensure we can fit at least one batch in GPU for compression


    max_gpu_chunks = int(available_for_chunks / estimated_chunk_size)
    max_gpu_chunks = min(max_gpu_chunks, args.limit_chunks, args.batch_size)  # Cap at 256 chunks in GPU
    
    print(f"  GPU memory: {gpu_mem / 1024**3:.1f} GB, max chunks in GPU: {max_gpu_chunks}")
    
    # Efficient loading and splitting - keep on CPU first
    kv_chunks_cpu = []
    for f in file_list:
        if len(kv_chunks_cpu) >= args.limit_chunks: break
        try:
            kv = load_kv_chunk(f, torch.device("cpu"))
            if len(kv.shape) == 4 and kv.shape[0] == 2: # [2, L, T, D]
                 T_dim = 2
                 T = kv.shape[T_dim]
                 for i in range(0, T, args.chunk_size):
                     end = min(i + args.chunk_size, T)
                     if end <= i: continue
                     sub = kv[:, :, i:end, :].contiguous()
                     kv_chunks_cpu.append(sub)  # Keep on CPU
                     if len(kv_chunks_cpu) >= args.limit_chunks: break
            else:
                 kv_chunks_cpu.append(kv)
        except Exception as e: print(f"Error {f}: {e}")

    final_chunks_cpu = kv_chunks_cpu[:args.limit_chunks]
    if not final_chunks_cpu: return
    
    total_chunks = len(final_chunks_cpu)
    print(f"  Loaded {total_chunks} chunks (kept on CPU)")

    bs = args.batch_size
    
    for compressor in compressors:
        print(f"\nRunning {compressor.name}...")
        
        # Clear GPU memory before each compressor
        torch.cuda.empty_cache()
        
        # Warmup with small batch
        try:
            warmup_gpu = [c.to(device) for c in final_chunks_cpu[:min(4, total_chunks)]]
            warmup_data, _ = compressor.compress_batch(warmup_gpu)
            compressor.decompress_batch(
                warmup_data, 
                [c.shape for c in warmup_gpu], 
                warmup_gpu[0].dtype
            )
            del warmup_data, warmup_gpu
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  Warmup failed: {e}")

        total_comp_time = 0.0
        total_decomp_time = 0.0
        total_comp_bytes = 0
        total_orig_bytes = 0
        
        # Batch Processing - transfer to GPU on demand
        for i in range(0, total_chunks, bs):
            # Transfer batch to GPU
            batch_cpu = final_chunks_cpu[i : i+bs]
            batch = [c.to(device) for c in batch_cpu]
            
            # Compress
            c_data, c_time = compressor.compress_batch(batch)
            
            # Calculate Size
            batch_comp_bytes = calculate_compressed_size(c_data)
            batch_orig_bytes = sum(t.numel() * t.element_size() for t in batch)

            # Decompress
            _, d_time = compressor.decompress_batch(c_data, [t.shape for t in batch], batch[0].dtype)
            
            total_comp_time += c_time
            total_decomp_time += d_time
            total_comp_bytes += batch_comp_bytes
            total_orig_bytes += batch_orig_bytes
            
            # Free GPU memory immediately
            del c_data, batch
            
            # Periodic memory cleanup every 4 batches
            if (i // bs) % 4 == 3:
                torch.cuda.empty_cache()
            
        res = BenchmarkResult(compressor.name, total_orig_bytes, total_comp_bytes, total_comp_time, total_decomp_time)
        print(res)
        
        # Final cleanup after each compressor
        torch.cuda.empty_cache()


def main():
    # Force CUDA initialization first
    if torch.cuda.is_available():
        torch.cuda.init()
    else:
        print("Warning: CUDA not available")

    parser = argparse.ArgumentParser(description="CompactKV Compression Benchmark")
    parser.add_argument("--data-root", required=True, help="Folder containing chunk_*.pt files")
    parser.add_argument("--chunk-size", type=int, default=256, help="Token Chunk Size")
    parser.add_argument("--limit-chunks", type=int, default=128, help="Total chunks to benchmark")
    parser.add_argument("--batch-size", type=int, default=32, help="Concurrency batch size")
    args = parser.parse_args()
    
    load_dietgpu_library()
    
    files = sorted(glob.glob(os.path.join(args.data_root, "*", "chunk_*.pt")))
    if not files: # try shallow
        files = sorted(glob.glob(os.path.join(args.data_root, "chunk_*.pt")))
        
    if not files:
        print("No .pt files found.")
        return

    compressors = []
    
    # 1. nvCOMP Standard
    # nvcomp_algos = ["Zstd", "GDeflate"]
    # if data root end with 16
    # global is_f2
    # if args.data_root.endswith("16") or args.data_root.endswith("16/"):
    #     is_f2 = True
    # nvcomp_algos = ["ANS"]
    # for algo in nvcomp_algos:
    #     compressors.append(NvcompStandardCompressor(algo))
    # 2. nvCOMP Extended (BF16 split) - Test ALL algorithms as requested
    # if not bf16,skip extended since it doesn't do anything for non-bf16 data
    # nvcomp_algos = ["Zstd", "GDeflate"]
    # for algo in nvcomp_algos: 
    #     compressors.append(NvcompStandardCompressor(algo))
    # # 2. nvCOMP Extended (BF16 split) - Test ALL algorithms as requested
    # # if not bf16,skip extended since it doesn't do anything for non-bf16 data
    # nvcomp_algos = ["Zstd", "GDeflate"]
    # for algo in nvcomp_algos: 
    #     compressors.append(NvcompExtendedCompressor(algo))

    # 3. DietGPU
    compressors.append(DietGPUCompressor())

    # 4. CompactKV (Proposed)
    # compressors.append(CompactKVCompressor())
    
    # 5. Stubs
    # compressors.append(CacheGenACCompressor())
    # compressors.append(Int8Quantizer())
    # compressors.append(Int4Quantizer())

    run_benchmark(args, compressors, files)

if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("Error: CUDA is not available. Please check your driver and installation.")
        exit(1)
    main()

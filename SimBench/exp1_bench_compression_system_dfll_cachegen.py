
import argparse
import glob
import os
import sys
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
import torch
import numpy as np
import pickle
from df11.simple_codec import compress_tensor, decompress_tensor
import math
import concurrent.futures
import cupy as cp
from df11.dfloat11 import _decode  # 引入底层 CUDA kernel 进行定制解压

import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
import torch
import numpy as np
import concurrent.futures  # <--- 新增这行导入多线程库

# 设置flush print 
os.environ["PYTHONUNBUFFERED"] = "1"

# Expecting dietgpu to be loaded via torch.ops or similar as in entropy_benchmark.py
is_f2=False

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
        self.original_bytes = int(original_bytes)
        self.compressed_bytes = int(compressed_bytes)
        self.comp_time_ms = float(comp_time_ms)
        self.decomp_time_ms = float(decomp_time_ms)

    @property
    def compression_ratio(self) -> float:
        if self.compressed_bytes == 0:
            return 0.0
        return self.original_bytes / self.compressed_bytes

    @staticmethod
    def _format_rate(bytes_per_sec: float) -> str:
        if not (bytes_per_sec > 0.0):
            return "0.00 B/s"
        rate = float(bytes_per_sec)
        units = ["B/s", "KB/s", "MB/s", "GB/s"]
        ui = 0
        while rate >= 1024.0 and ui < len(units) - 1:
            rate /= 1024.0
            ui += 1
        return f"{rate:6.2f} {units[ui]}"

    @property
    def comp_throughput_Bps(self) -> float:
        if self.comp_time_ms <= 0:
            return 0.0
        return self.original_bytes / (self.comp_time_ms / 1000.0)

    @property
    def decomp_throughput_Bps(self) -> float:
        if self.decomp_time_ms <= 0:
            return 0.0
        return self.original_bytes / (self.decomp_time_ms / 1000.0)

    # 兼容旧接口：仍保留 gbps 数值属性（但 __str__ 不再固定用它）
    @property
    def comp_throughput_gbps(self) -> float:
        return self.comp_throughput_Bps / 1e9

    @property
    def decomp_throughput_gbps(self) -> float:
        return self.decomp_throughput_Bps / 1e9

    @property
    def comp_throughput_str(self) -> str:
        return self._format_rate(self.comp_throughput_Bps)

    @property
    def decomp_throughput_str(self) -> str:
        return self._format_rate(self.decomp_throughput_Bps)

    def __str__(self):
        return (
            f"{self.name:<25} | "
            f"Ratio: {self.compression_ratio:6.2f}x | "
            f"Comp: {self.comp_throughput_str:>11} | "
            f"Decomp: {self.decomp_throughput_str:>11}"
        )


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


class DF11Compressor(Compressor):
    def __init__(self, max_workers: int = 32):
        super().__init__("DFloat11")
        self.max_workers = max_workers

    def _compress_single(self, t: torch.Tensor):
        if t.dtype != torch.bfloat16:
            t = t.to(torch.bfloat16)
        
        # 压缩并获取原始字典
        c_data = compress_tensor(t.cpu().contiguous())
        
        out_pos_cpu = c_data["output_positions"]
        max_block_span = (out_pos_cpu[1:].to(torch.int64) - out_pos_cpu[:-1].to(torch.int64)).max().item()
        
        metadata = {
            "shape": c_data["shape"],
            "threads_per_block": c_data["threads_per_block"],
            "bytes_per_thread": c_data["bytes_per_thread"],
            "max_block_span": max_block_span
        }
        c_data["metadata_bytes"] = pickle.dumps(metadata)
        
        return c_data

    def compress_batch(self, tensors: List[torch.Tensor]) -> Tuple[Any, float]:
        cpu_tensors = [t.cpu() for t in tensors]
        start = time.perf_counter()
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            results = list(executor.map(self._compress_single, cpu_tensors))
            
        end_time = time.perf_counter()
        return results, (end_time - start) * 1000.0

    def decompress_batch(self, compressed_data: Any, original_shapes: List[torch.Size], dtype: torch.dtype) -> Tuple[List[torch.Tensor], float]:
        device = torch.device("cuda:0")
        
        # 1. 【提前 IO - 不计入耗时】按照你的要求，CPU到GPU的 H2D 拷贝放计时器外面
        gpu_c_data_list = []
        for c in compressed_data:
            gpu_c = {
                "metadata_bytes": c["metadata_bytes"], # 留在 CPU 上的 Header 字节
                "luts": c["luts"].to(device, non_blocking=True),
                "encoded_exponent": c["encoded_exponent"].to(device, non_blocking=True),
                "sign_mantissa": c["sign_mantissa"].to(device, non_blocking=True),
                "output_positions": c["output_positions"].to(device, non_blocking=True),
                "gaps": c["gaps"].to(device, non_blocking=True),
            }
            gpu_c_data_list.append(gpu_c)
            
        torch.cuda.synchronize(device)
        
        # ==================== 真实解压计时开始 ====================
        start = time.perf_counter()
        
        results = []
        for c_data in gpu_c_data_list:
            
            # 解析元数据 Header 
            meta = pickle.loads(c_data["metadata_bytes"])
            
            tpb = meta["threads_per_block"]
            tpb = tuple(tpb) if isinstance(tpb, (list, tuple)) else (int(tpb),)
            bytes_per_thread = int(meta["bytes_per_thread"])
            max_block_span = meta["max_block_span"]
            shape = meta["shape"]
            
            luts = c_data["luts"]
            encoded_exponent = c_data["encoded_exponent"]
            sign_mantissa = c_data["sign_mantissa"]
            output_positions = c_data["output_positions"]
            gaps = c_data["gaps"]
            
            n_elements = sign_mantissa.numel()
            n_bytes = encoded_exponent.numel()
            n_luts = luts.shape[0]
            
            shared_mem_size = tpb[0] * 4 + 4 + max_block_span * 2
            blocks_per_grid = (math.ceil(n_bytes / (tpb[0] * bytes_per_thread)),)
            
            output = torch.empty(n_elements, dtype=torch.bfloat16, device=device)
            
            # Kernel 调用
            with cp.cuda.Device(device.index):
                _decode(
                    grid=blocks_per_grid,
                    block=tpb,
                    shared_mem=shared_mem_size,
                    args=[
                        luts.data_ptr(),
                        encoded_exponent.data_ptr(),
                        sign_mantissa.data_ptr(),
                        output_positions.data_ptr(),
                        gaps.data_ptr(),
                        output.data_ptr(),
                        n_luts,
                        n_bytes,
                        n_elements,
                    ],
                )
            
            # 视图转换
            out_tensor = output.view(shape)
            if out_tensor.dtype != dtype:
                out_tensor = out_tensor.to(dtype)
                
            results.append(out_tensor)
        
        torch.cuda.synchronize(device)
        end_time = time.perf_counter()
        # ==================== 真实解压计时结束 ====================
        
        return results, (end_time - start) * 1000.0

import time, math
from typing import Any, List, Tuple, Optional, Dict

import torch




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
    if isinstance(c_data, bytes):          # <--- 新增对 bytes 的支持
        return len(c_data)
    elif isinstance(c_data, dict):
        size = 0
        for k, v in c_data.items():
            if isinstance(v, torch.Tensor):
                size += v.numel() * v.element_size()
            elif isinstance(v, (dict, list, tuple, bytes)): # <--- 加上 bytes
                size += calculate_compressed_size(v)
        return size
    elif isinstance(c_data, torch.Tensor):
        return c_data.numel() * c_data.element_size()
    elif isinstance(c_data, (list, tuple)):
        return sum(calculate_compressed_size(item) for item in c_data)
    elif hasattr(c_data, 'size') and not callable(c_data.size): 
        return c_data.size
    elif hasattr(c_data, 'compressed_size'):
        return c_data.compressed_size
    elif hasattr(c_data, 'nbytes'): 
        return c_data.nbytes
    elif isinstance(c_data, (int, float)):
        return 8 
    elif isinstance(c_data, str):
        return len(c_data)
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
            batch_cpu = final_chunks_cpu[i : i+bs]
            
            # ==== 生成压缩数据 c_data ====
            # 必须压缩一次生成合法的 c_data 字典供解压使用
            if compressor.name == "DFloat11":
                # DF11是在CPU压缩的，直接传 batch_cpu，避免多余的 H2D 开销
                c_data, c_time = compressor.compress_batch(batch_cpu)
            else:
                # 其他纯 GPU 压缩器（如你原本的 INT4/INT8），则传 GPU tensor
                batch_gpu = [c.to(device) for c in batch_cpu]
                c_data, c_time = compressor.compress_batch(batch_gpu)
            
            # 【如果你不想统计压缩带宽，强行将 c_time 抹零即可】
            c_time = 0.0 
            
            # Calculate Size
            batch_comp_bytes = calculate_compressed_size(c_data)
            batch_orig_bytes = sum(t.numel() * t.element_size() for t in batch_cpu)

            # ==== 真实的解压测试 ====
            # DFloat11 的 decompress_batch 内部已经将 .to(device) 放到了计时器外面，严格排除了拷贝时间
            _, d_time = compressor.decompress_batch(c_data, [t.shape for t in batch_cpu], batch_cpu[0].dtype)
            
            total_comp_time += c_time
            total_decomp_time += d_time
            total_comp_bytes += batch_comp_bytes
            total_orig_bytes += batch_orig_bytes
            
            # Free memory immediately
            del c_data
            if compressor.name != "DFloat11":
                del batch_gpu

            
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
    
    
    files = sorted(glob.glob(os.path.join(args.data_root, "*", "chunk_*.pt")))
    if not files: # try shallow
        files = sorted(glob.glob(os.path.join(args.data_root, "chunk_*.pt")))
        
    if not files:
        print("No .pt files found.")
        return

    compressors = []

    # 3. DF11
    dfloat11_compressor = DF11Compressor()
    compressors.append(dfloat11_compressor)



    run_benchmark(args, compressors, files)

if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("Error: CUDA is not available. Please check your driver and installation.")
        exit(1)
    main()

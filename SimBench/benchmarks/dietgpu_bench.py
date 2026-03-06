import time
from typing import Dict, List, Tuple

import torch

from .common import RoundPlanner, PinnedBufferPool, CudaBufferPool, mean, cleanup_cuda, load_kv_chunk
from .dietgpu_utils import compress_dietgpu, decompress_dietgpu, _is_float_dtype, load_dietgpu_ops


class DietGpuBench:
    def __init__(
        self,
        planner: RoundPlanner,
        layer_group_size: int,
        kv_separate: bool,
        stream_batch_size: int,
        dietgpu_temp_mem_bytes: int,
        use_compress_data: bool,
    ) -> None:
        self.planner = planner
        self.layer_group_size = layer_group_size
        self.kv_separate = False
        self.stream_batch_size = stream_batch_size
        self.dietgpu_temp_mem_bytes = dietgpu_temp_mem_bytes
        self.use_compress_data = use_compress_data

    def _load_raw_chunks(self) -> Tuple[List[torch.Tensor], List[int]]:
        raw_chunks: List[torch.Tensor] = []
        raw_sizes: List[int] = []
        for path in self.planner.chunk_paths[: self.planner.total_chunks]:
            chunk = load_kv_chunk(path)
            raw_sizes.append(chunk.numel() * chunk.element_size())
            raw_chunks.append(chunk)
        return raw_chunks, raw_sizes



    def run(self) -> Dict[str, float]:
        raw_chunks, raw_sizes = self._load_raw_chunks()
        # Calculate raw KV size for the round (based on round_size)
        round_raw_kv_gb = sum(raw_sizes[:min(self.planner.round_size, len(raw_sizes))]) / (1024 ** 3)
        
        batch_max = min(self.planner.round_size, max(1, int(self.stream_batch_size)))
        print(f"Running with batch_max={batch_max} (round_size={self.planner.round_size}, stream_batch_size={self.stream_batch_size})")
        pinned_pool = PinnedBufferPool()
        gpu_pool = CudaBufferPool(device="cuda")
        streams = [torch.cuda.Stream() for _ in range(batch_max)]

        comp_offload_times: List[float] = []
        load_decomp_times: List[float] = []
        total_uncompressed = 0.0
        total_compressed = 0.0

        comp_offload_peak = 0.0
        load_decomp_peak = 0.0

        # ----------------------------------------------------------------
        # DietGPU overhead accounting:
        # compress_data_simple / decompress_data_simple internally allocate
        # StackDeviceMemory (temp scratch + output buffers) that are
        # INVISIBLE to torch.cuda.max_memory_allocated().
        #
        # We probe the DietGPU sizing APIs on a representative batch to
        # compute the theoretical overhead so it can be reported alongside
        # peak memory.
        # ----------------------------------------------------------------
        load_dietgpu_ops()
        _sample_gpu = raw_chunks[0].to("cuda")
        _sample_is_float = _is_float_dtype([_sample_gpu])
        _sample_as_list = [_sample_gpu.contiguous().view(-1)]  # single-group view

        # Compress scratch
        try:
            _comp_temp_needed = int(torch.ops.dietgpu.compute_temp_bytes(_sample_is_float, _sample_as_list))
        except Exception:
            _comp_temp_needed = 64 << 20

        # Compress output buffer size
        try:
            if _sample_is_float:
                _, _max_cols = torch.ops.dietgpu.max_float_compressed_output_size(_sample_as_list)
            else:
                _, _max_cols = torch.ops.dietgpu.max_any_compressed_output_size(_sample_as_list)
            _comp_out_bytes = int(_max_cols) * batch_max  # rows=batch_max, each row _max_cols bytes
        except Exception:
            _comp_out_bytes = sum(raw_sizes[:batch_max])

        # Decompress scratch (reuses compute_temp_bytes; decompress needs at least as much)
        _decomp_temp_needed = _comp_temp_needed  # conservative lower bound

        # Decompress output buffer (reconstructed original tensors)
        _decomp_out_bytes = sum(raw_sizes[:min(batch_max, len(raw_sizes))])

        # Total theoretical DietGPU internal overhead per batch
        dietgpu_internal_overhead_bytes = (
            _comp_temp_needed +    # compress scratch
            _comp_out_bytes +      # compress output matrix
            _decomp_temp_needed +  # decompress scratch
            _decomp_out_bytes      # decompress output tensors
        )
        dietgpu_internal_overhead_gb = dietgpu_internal_overhead_bytes / (1024 ** 3)

        del _sample_gpu, _sample_as_list
        cleanup_cuda()

        for measure, start, end in self.planner.iter_rounds():
            batch_indices = list(range(start, end))
            batch_chunks = [raw_chunks[i] for i in batch_indices]
            batch_sizes = [raw_sizes[i] for i in batch_indices]

            # ========== 准备原始输入（在测时外部，必须先在显存里填好输入） ==========
            chunk_gpus: List[torch.Tensor] = []
            for i, chunk in enumerate(batch_chunks):
                c_gpu = gpu_pool.get(batch_sizes[i], name=f"input_gpu_{i}")
                c_gpu[: batch_sizes[i]].copy_(chunk.view(torch.uint8).view(-1), non_blocking=True)
                c_typed = c_gpu[: batch_sizes[i]].view(chunk.dtype).view(chunk.shape)
                chunk_gpus.append(c_typed)
            torch.cuda.synchronize()

            # CPU的Pinned Memory开销不计入测试，提前准备
            max_pre_size = max(batch_sizes, default=0)
            pre_pin_bufs = [
                pinned_pool.get(max_pre_size, name=f"comp_pinned_{idx}")
                for idx in batch_indices
            ]

            temp_mem = None
            temp_mem_alloc_bytes = 0
            if self.use_compress_data:
                temp_mem_alloc_bytes = max(self.dietgpu_temp_mem_bytes, _comp_temp_needed)
                temp_mem = torch.empty(temp_mem_alloc_bytes, dtype=torch.uint8, device="cuda")

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            
            t4 = time.perf_counter()
            pinned_comp_bufs: List[torch.Tensor] = [None] * len(batch_chunks)
            comp_sizes_lists: List[List[int]] = [None] * len(batch_chunks)
            comp_total_sizes: List[int] = [0] * len(batch_chunks)

            for base in range(0, len(batch_chunks), batch_max):
                sub_chunks = chunk_gpus[base : base + batch_max]
                sub_indices = batch_indices[base : base + batch_max]
                active_streams = streams[: len(sub_chunks)]
                for i, chunk_gpu in enumerate(sub_chunks):
                    with torch.cuda.stream(active_streams[i]):
                        comp_list, _ = compress_dietgpu(
                            chunk_gpu,
                            self.layer_group_size,
                            False,
                            temp_mem=temp_mem,
                            use_compress_data=self.use_compress_data,
                        )

                        total_sz = sum(t.numel() for t in comp_list)
                        p_buf = pre_pin_bufs[base + i]
                        
                        if p_buf.numel() < total_sz:
                            p_buf = pinned_pool.get(total_sz, name=f"comp_pinned_{sub_indices[i]}")
                            pre_pin_bufs[base + i] = p_buf


                        offset = 0
                        for t in comp_list:
                            sz = t.numel()
                            p_buf[offset : offset + sz].copy_(t.view(-1), non_blocking=True)
                            offset += sz

                        pinned_comp_bufs[base + i] = p_buf
                        comp_sizes_lists[base + i] = [t.numel() for t in comp_list]
                        comp_total_sizes[base + i] = total_sz

                for s in active_streams:
                    s.synchronize()
            torch.cuda.synchronize()
            t5 = time.perf_counter()
            # ========== 结束压缩+Offload 测时 ==========

            if measure:
                comp_offload_times.append((t5 - t4) * 1000.0)
                comp_offload_peak = max(
                    comp_offload_peak, torch.cuda.max_memory_allocated() / (1024 ** 3)
                )
                total_uncompressed += sum(batch_sizes)
                total_compressed += sum(comp_total_sizes)

                        # [核心优化2] 测解压前，彻！底！干！掉！原始输入张量。避免显存叠加
            chunk_gpus = []
            sub_chunks = []
            temp_mem = None
            gpu_pool = CudaBufferPool(device="cuda") # 重建池子丢弃缓存
            cleanup_cuda() # 调用 gc 和 empty_cache
 

            _dummy_raw_pools = [None] * len(batch_chunks)
            for base in range(0, len(batch_chunks), batch_max):
                active_streams = streams[: min(batch_max, len(batch_chunks) - base)]
                for i in range(len(active_streams)):
                    with torch.cuda.stream(active_streams[i]):
                        _dummy_raw_pools[base + i] = torch.empty(batch_sizes[base + i], dtype=torch.uint8, device="cuda")
            
            # 2. 预热压缩数据的缓存池：避免计时器内发生 cudaMalloc 全局同步
            for base in range(0, len(batch_chunks), batch_max):
                active_streams = streams[: min(batch_max, len(batch_chunks) - base)]
                for i in range(len(active_streams)):
                    buf_idx = base + i
                    total_sz = comp_total_sizes[buf_idx]
                    with torch.cuda.stream(active_streams[i]):
                        # 分配后立即释放，让 PyTorch 的 Allocator 提前持有这块内存
                        _tmp = torch.empty(total_sz, dtype=torch.uint8, device="cuda")
                        del _tmp

            torch.cuda.synchronize()
            # ===============================================================

            # ========== 开始 Load+解压 测时 ==========
            torch.cuda.reset_peak_memory_stats()
            t6 = time.perf_counter()
            
            for base in range(0, len(batch_chunks), batch_max):
                active_streams = streams[: min(batch_max, len(batch_chunks) - base)]
                
                hold_decomp_tensors = []
                
                for i in range(len(active_streams)):
                    buf_idx = base + i
                    p_buf = pinned_comp_bufs[buf_idx]
                    total_sz = comp_total_sizes[buf_idx]
                    sizes = comp_sizes_lists[buf_idx] 
                    

                    g_buf = gpu_pool.get(total_sz, name=f"comp_gpu_tmp_{buf_idx}")
                    
                    # with torch.cuda.stream(active_streams[i]):
                    g_buf[:total_sz].copy_(p_buf[:total_sz], non_blocking=True)

                    views = list(torch.split(g_buf[:total_sz], sizes))

                    # 3. 释放对应的 Raw 缓存块 (精准释放回 active_streams[i] 的 pool 中)
                    _dummy_raw_pools[buf_idx] = None
                    
                    # decompress_dietgpu 内部申请空间时，完美吃掉刚才释放的 Block
                    _is_f = _is_float_dtype(batch_chunks) if batch_chunks else True
                    res = decompress_dietgpu(views, compress_as_float=_is_f)
                    hold_decomp_tensors.append(res)

                for s in active_streams:
                    s.synchronize()
            t7 = time.perf_counter()

            # ========== 结束 Load+解压 测时 ==========

            if measure:
                load_decomp_times.append((t7 - t6) * 1000.0)
                load_decomp_peak = max(
                    load_decomp_peak, torch.cuda.max_memory_allocated() / (1024 ** 3)
                )

            # [清理区保持不变]
            pre_pin_bufs = []
            pinned_comp_bufs = []
            comp_sizes_lists = []
            comp_total_sizes = []
            views = []
            g_buf = None
            p_buf = None
            _dummy_raw_pools = []
            hold_decomp_tensors = []
            gpu_pool = CudaBufferPool(device="cuda")
            cleanup_cuda()

            
        comp_offload_total = sum(comp_offload_times)
        load_decomp_total = sum(load_decomp_times)

        # Print DietGPU overhead breakdown (mirrors DietGpuPipelineBench's report)
        print("\n== DietGPU (simple) Buffer Overhead Breakdown ==")
        print(f"  compress temp_mem (compute_temp_bytes):  {_comp_temp_needed / (1024**2):.2f} MB")
        print(f"  compress output matrix (estimated):      {_comp_out_bytes / (1024**2):.2f} MB")
        print(f"  decompress temp_mem (estimated):         {_decomp_temp_needed / (1024**2):.2f} MB")
        print(f"  decompress output buffers (estimated):   {_decomp_out_bytes / (1024**2):.2f} MB")
        print(f"  total DietGPU internal overhead:         {dietgpu_internal_overhead_gb:.3f} GB")
        if not self.use_compress_data:
            print("  NOTE: using compress_data_simple — internal StackDeviceMemory is "
                  "invisible to torch.cuda.max_memory_allocated(). "
                  "Reported peak_gb does NOT include DietGPU scratch.")

        return {
            "uncompressed_bytes": total_uncompressed,
            "compressed_bytes": total_compressed,
            "compress_offload_ms": mean(comp_offload_times),
            "load_decomp_ms": mean(load_decomp_times),
            "compress_offload_ms_total": comp_offload_total,
            "load_decomp_ms_total": load_decomp_total,
            "compress_offload_peak_gb": comp_offload_peak,
            "load_decomp_peak_gb": load_decomp_peak,
            "raw_kv_gb": round_raw_kv_gb,
            "dietgpu_internal_overhead_gb": dietgpu_internal_overhead_gb,
        }

__all__ = ["DietGpuBench"]

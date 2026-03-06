import math
import time
from typing import Dict, List, Tuple

import torch

from .common import RoundPlanner, mean, cleanup_cuda, load_kv_chunk
from .dietgpu_utils import compress_dietgpu, compress_dietgpu_groups, split_kv_groups, load_dietgpu_ops


class DietGpuPipelineBench:
    def __init__(
        self,
        planner: RoundPlanner,
        layer_group_size: int,
        kv_separate: bool,
        stream_batch_size: int,
        stream_double_buffer: int,
        dietgpu_temp_mem_bytes: int,
        use_compress_data: bool,
    ) -> None:
        self.planner = planner
        self.layer_group_size = layer_group_size
        self.kv_separate = kv_separate
        self.stream_batch_size = stream_batch_size
        self.stream_double_buffer = stream_double_buffer
        self.dietgpu_temp_mem_bytes = dietgpu_temp_mem_bytes
        self.use_compress_data = use_compress_data

    def run_ratio(self) -> Dict[str, float]:
        temp_mem = None
        if self.use_compress_data:
            temp_mem = torch.empty(self.dietgpu_temp_mem_bytes, dtype=torch.uint8, device="cuda")

        batch = max(1, int(self.stream_batch_size))
        streams = [torch.cuda.Stream() for _ in range(batch)]
        total_uncompressed = 0.0
        total_compressed = 0.0

        for start, end in self.planner.round_slices:
            indices = list(range(start, end))
            for base in range(0, len(indices), batch):
                sub_indices = indices[base : base + batch]
                cpu_chunks = [load_kv_chunk(self.planner.chunk_paths[i]) for i in sub_indices]
                batch_sizes = [c.numel() * c.element_size() for c in cpu_chunks]
                gpu_chunks = [c.to("cuda") for c in cpu_chunks]
                torch.cuda.synchronize()

                comp_bytes_list = [0] * len(gpu_chunks)
                active_streams = streams[: len(gpu_chunks)]
                for i, chunk_gpu in enumerate(gpu_chunks):
                    with torch.cuda.stream(active_streams[i]):
                        _, comp_bytes = compress_dietgpu(
                            chunk_gpu,
                            self.layer_group_size,
                            self.kv_separate,
                            temp_mem=temp_mem,
                            use_compress_data=self.use_compress_data,
                        )
                        comp_bytes_list[i] = comp_bytes
                for s in active_streams:
                    s.synchronize()

                total_uncompressed += sum(batch_sizes)
                total_compressed += sum(comp_bytes_list)
                del gpu_chunks, cpu_chunks
                cleanup_cuda()

        return {
            "uncompressed_bytes": total_uncompressed,
            "compressed_bytes": total_compressed,
        }

    def run(self) -> Dict[str, float]:
        batch = max(1, int(self.stream_batch_size))
        double_buf = max(1, int(self.stream_double_buffer))
        rounds = self.planner.round_slices

        # === PHASE 0: Load data and prepare compressed chunks ===
        # temp mem size is batch * chunk size * double buffer size
        temp_mem = torch.empty(self.dietgpu_temp_mem_bytes, dtype=torch.uint8, device="cuda")

        raw_chunks: List[torch.Tensor] = []
        raw_sizes: List[int] = []
        for path in self.planner.chunk_paths[: self.planner.total_chunks]:
            chunk = load_kv_chunk(path)
            chunk_bytes = chunk.numel() * chunk.element_size()
            raw_sizes.append(chunk_bytes)
            raw_chunks.append(chunk)

        pinned_raw_chunks: List[torch.Tensor] = []
        compressed_chunks: List[torch.Tensor] = []
        chunk_meta: List[Tuple[int, List[int], torch.Size, torch.dtype]] = []

        for chunk in raw_chunks:
            raw_pinned_bytes = torch.empty(
                chunk.numel() * chunk.element_size(), dtype=torch.uint8, pin_memory=True
            )
            raw_pinned_bytes.copy_(chunk.view(torch.uint8).view(-1))
            pinned_raw_chunks.append(raw_pinned_bytes.view(chunk.dtype).view(chunk.shape))

            chunk_gpu = chunk.to(device="cuda")
            raw_sz = chunk_gpu.numel() * chunk_gpu.element_size()

            comp_list, comp_bytes = compress_dietgpu(
                chunk_gpu,
                self.layer_group_size,
                self.kv_separate,
                temp_mem=temp_mem,
                use_compress_data=self.use_compress_data,
                sync_result=True,
            )
            torch.cuda.synchronize()

            p_buf = torch.empty(comp_bytes, dtype=torch.uint8, pin_memory=True)
            g_buf = torch.empty(comp_bytes, dtype=torch.uint8, device="cuda")

            offset = 0
            sizes = []
            for t in comp_list:
                sz = t.numel()
                sizes.append(sz)
                g_buf[offset : offset + sz].copy_(t.view(-1))
                offset += sz

            p_buf.copy_(g_buf)
            compressed_chunks.append(p_buf)
            chunk_meta.append((raw_sz, sizes, chunk_gpu.shape, chunk_gpu.dtype))
            del chunk_gpu, g_buf

        cleanup_cuda()

        # Calculate raw KV size for a round
        round_raw_kv_gb = sum(raw_sizes[i] for i in range(rounds[0][0], rounds[0][1])) / (1024 ** 3)

        max_chunk_comp_size = max(c.numel() for c in compressed_chunks) if compressed_chunks else 0
        max_batch_comp_size = max_chunk_comp_size * batch

        # === PHASE 2: Measure E2E latency (compress+offload, load+decomp) with peak memory ===

        # --- Measure load+decomp E2E ---
        temp_mems = [
            torch.empty(self.dietgpu_temp_mem_bytes, dtype=torch.uint8, device="cuda")
            for _ in range(double_buf)
        ]
        gpu_bufs = [
            torch.empty(max_batch_comp_size, dtype=torch.uint8, device="cuda")
            for _ in range(double_buf)
        ]
        copy_stream = torch.cuda.Stream()
        compute_stream = torch.cuda.Stream()
        io_events = [torch.cuda.Event() for _ in range(double_buf)]
        compute_events = [torch.cuda.Event() for _ in range(double_buf)]
        round_output_views: Dict[int, torch.Tensor] = {}
        round_group_views: Dict[int, List[torch.Tensor]] = {}

        def run_load_decomp_pipeline(indices: List[int]) -> float:
            round_iters = math.ceil(len(indices) / batch) if indices else 0
            if round_iters == 0:
                return 0.0

            torch.cuda.synchronize()
            t_start = time.perf_counter()

            for k in range(round_iters + 1):
                if k < round_iters:
                    buf_idx = k % double_buf
                    if k >= double_buf:
                        copy_stream.wait_event(compute_events[buf_idx])

                    batch_indices = indices[k * batch : (k + 1) * batch]
                    batch_data = [compressed_chunks[i] for i in batch_indices]

                    with torch.cuda.stream(copy_stream):
                        offset = 0
                        for c in batch_data:
                            sz = c.numel()
                            gpu_bufs[buf_idx][offset : offset + sz].copy_(c, non_blocking=True)
                            offset += sz
                        io_events[buf_idx].record(copy_stream)

                if k > 0:
                    active_k = k - 1
                    buf_idx = active_k % double_buf
                    batch_indices = indices[active_k * batch : (active_k + 1) * batch]
                    batch_meta_list = [chunk_meta[i] for i in batch_indices]

                    with torch.cuda.stream(compute_stream):
                        compute_stream.wait_event(io_events[buf_idx])

                        current_buf = gpu_bufs[buf_idx]
                        offset = 0
                        all_views = []
                        out_slices = []

                        for chunk_idx, (raw_sz, sizes, shape, dtype) in enumerate(batch_meta_list):
                            groups = round_group_views[batch_indices[chunk_idx]]
                            for sz, out_group in zip(sizes, groups, strict=False):
                                all_views.append(current_buf[offset : offset + sz])
                                out_slices.append(out_group)
                                offset += sz

                        torch.ops.dietgpu.decompress_data(
                            compress_as_float=True,
                            ts_in=all_views,
                            ts_out=out_slices,
                            checksum=False,
                            temp_mem=temp_mems[buf_idx],
                        )
                        compute_events[buf_idx].record(compute_stream)

            copy_stream.synchronize()
            compute_stream.synchronize()
            t_end = time.perf_counter()
            return (t_end - t_start) * 1000.0

        load_decomp_times: List[float] = []
        load_decomp_peak = 0.0
        total_bytes_processed = 0
        total_comp_processed = 0

        # Measure load+decomp with peak memory
        for start, end in rounds:
            indices = list(range(start, end))
            
            # Allocate resident_kv BEFORE reset (this is the "output" KV cache)
            resident_kv = torch.empty(
                sum(raw_sizes[i] for i in indices), dtype=torch.uint8, device="cuda"
            )
            torch.cuda.synchronize()
            round_output_views = {}
            round_group_views = {}
            offset = 0
            for idx in indices:
                raw_sz, sizes, shape, dtype = chunk_meta[idx]
                out_tensor = resident_kv[offset : offset + raw_sz].view(dtype).view(shape)
                round_output_views[idx] = out_tensor
                round_group_views[idx] = split_kv_groups(out_tensor, self.layer_group_size, self.kv_separate)
                offset += raw_sz
            
            # Reset peak memory AFTER allocating output buffer
            torch.cuda.reset_peak_memory_stats()
            
            # Warmup for this round
            for _ in range(self.planner.warmup):
                run_load_decomp_pipeline(indices)
            
            # Measure
            t_ms = run_load_decomp_pipeline(indices)
            load_decomp_times.append(t_ms)
            load_decomp_peak = max(
                load_decomp_peak, torch.cuda.max_memory_allocated() / (1024 ** 3)
            )

            for i in indices:
                total_bytes_processed += chunk_meta[i][0]
                total_comp_processed += compressed_chunks[i].numel()

            round_output_views.clear()
            round_group_views.clear()
            del resident_kv
            cleanup_cuda()

        avg_load_decomp_ms = mean(load_decomp_times)

        # Cleanup load+decomp resources
        del gpu_bufs, temp_mems
        cleanup_cuda()

        # --- Measure compress+offload E2E ---
        temp_mem = torch.empty(self.dietgpu_temp_mem_bytes, dtype=torch.uint8, device="cuda")

        # Calculate max compressed size for a BATCH
        max_batch_comp_size_offload = 0
        for start, end in rounds:
            idxs = list(range(start, end))
            for k in range(0, len(idxs), batch):
                chunk_indices = idxs[k : k + batch]
                batch_comp_size = 0
                if self.use_compress_data:
                    for idx in chunk_indices:
                        groups = split_kv_groups(pinned_raw_chunks[idx], self.layer_group_size, self.kv_separate)
                        rows, cols = torch.ops.dietgpu.max_float_compressed_output_size(groups)
                        batch_comp_size += int(rows) * int(cols)
                else:
                    batch_comp_size = sum(compressed_chunks[i].numel() for i in chunk_indices)
                max_batch_comp_size_offload = max(max_batch_comp_size_offload, batch_comp_size)

        # Double-buffered pinned buffers for offload
        pinned_comp_bufs = [
            torch.empty(max_batch_comp_size_offload, dtype=torch.uint8, pin_memory=True)
            for _ in range(double_buf)
        ]

        comp_streams = [torch.cuda.Stream() for _ in range(batch)]
        offload_events = [torch.cuda.Event() for _ in range(double_buf)]
        copy_stream = torch.cuda.Stream()

        comp_offload_times: List[float] = []
        comp_offload_peak = 0.0

        def run_compress_offload_pipeline(
            indices: List[int],
            gpu_inputs: Dict[int, torch.Tensor],
            group_views: Dict[int, List[torch.Tensor]],
            group_specs: Dict[int, Tuple[int, int, int]],
            comp_bufs: List[torch.Tensor],
            sizes_bufs: List[torch.Tensor],
            packed_bufs: List[torch.Tensor],
        ) -> float:
            total_batches_in_round = (len(indices) + batch - 1) // batch
            if total_batches_in_round == 0:
                return 0.0

            torch.cuda.synchronize()
            t_start = time.perf_counter()

            t_end = t_start
            for k in range(total_batches_in_round):
                chunk_indices = indices[k * batch : (k + 1) * batch]
                batch_inputs = [gpu_inputs[idx] for idx in chunk_indices]
                buf_idx = k % double_buf

                if k >= double_buf:
                    for s in comp_streams:
                        s.wait_event(offload_events[buf_idx])

                # bottleneck small fragment copy
                packed_sizes = [0] * len(chunk_indices)
                for i, inp in enumerate(batch_inputs):
                    groups = group_views[chunk_indices[i]]
                    with torch.cuda.stream(comp_streams[i]):
                        if self.use_compress_data:
                            rows, cols, _ = group_specs[chunk_indices[i]]
                            comp_buf = comp_bufs[i][:rows, :cols]
                            sizes_buf = sizes_bufs[i][:rows]

                            comp_buf, sizes_buf, _ = torch.ops.dietgpu.compress_data(
                                True, groups, False, temp_mem, comp_buf, sizes_buf
                            )
                            packed_size = int(sizes_buf.sum().item())
                            packed_sizes[i] = packed_size

                            if packed_size > 0:
                                sizes_cpu = sizes_buf.cpu()
                                views = [
                                    comp_buf[j, : int(sz)] for j, sz in enumerate(sizes_cpu.tolist())
                                ]
                                packed_buf = packed_bufs[i][:packed_size]
                                torch.cat(views, out=packed_buf)
                        else:
                            comp_list, _ = compress_dietgpu_groups(
                                groups,
                                temp_mem=None,
                                use_compress_data=False,
                            )
                            packed_buf = packed_bufs[i]
                            packed_size = sum(frag.numel() for frag in comp_list)
                            if packed_size > 0:
                                torch.cat([frag.view(-1) for frag in comp_list], out=packed_buf[:packed_size])
                            packed_sizes[i] = packed_size

                for s in comp_streams:
                    s.synchronize()
                t_end = time.perf_counter()

                with torch.cuda.stream(copy_stream):
                    offset = 0
                    for i, packed_size in enumerate(packed_sizes):
                        if packed_size <= 0:
                            continue
                        end_offset = offset + packed_size
                        pinned_comp_bufs[buf_idx][offset:end_offset].copy_(
                            packed_bufs[i][:packed_size], non_blocking=True
                        )
                        offset = end_offset
                    offload_events[buf_idx].record(copy_stream)

            return (t_end - t_start) * 1000.0

        max_chunk_comp_size = max(c.numel() for c in compressed_chunks) if compressed_chunks else 0
        max_batch_comp_size = max_chunk_comp_size * batch
        # Measure compress+offload with peak memory
        for start, end in rounds:
            indices = list(range(start, end))

            # Pre-load data to GPU BEFORE reset (this is the "resident" KV cache)
            gpu_inputs = {idx: pinned_raw_chunks[idx].to("cuda") for idx in indices}
            torch.cuda.synchronize()

            round_comp_groups = {
                idx: split_kv_groups(gpu_inputs[idx], self.layer_group_size, self.kv_separate)
                for idx in indices
            }

            round_comp_specs: Dict[int, Tuple[int, int, int]] = {}
            if self.use_compress_data:
                max_rows = 0
                max_cols = 0
                for idx, groups in round_comp_groups.items():
                    rows, cols = torch.ops.dietgpu.max_float_compressed_output_size(groups)
                    rows = int(rows)
                    cols = int(cols)
                    round_comp_specs[idx] = (rows, cols, rows * cols)
                    max_rows = max(max_rows, rows)
                    max_cols = max(max_cols, cols)

                comp_bufs = [
                    torch.empty((max_rows, max_cols), dtype=torch.uint8, device="cuda")
                    for _ in range(batch)
                ]
                sizes_bufs = [
                    torch.empty((max_rows,), dtype=torch.int, device="cuda")
                    for _ in range(batch)
                ]
                packed_bufs = [
                    torch.empty((max_rows * max_cols,), dtype=torch.uint8, device="cuda")
                    for _ in range(batch)
                ]
            else:
                max_packed = max((c.numel() for c in compressed_chunks), default=0)
                comp_bufs = [torch.empty((1, 1), dtype=torch.uint8, device="cuda") for _ in range(batch)]
                sizes_bufs = [torch.empty((1,), dtype=torch.int, device="cuda") for _ in range(batch)]
                packed_bufs = [
                    torch.empty((max_packed,), dtype=torch.uint8, device="cuda")
                    for _ in range(batch)
                ]

            # Reset peak memory AFTER allocating input data (input is "already there")
            torch.cuda.reset_peak_memory_stats()

            # Warmup for this round
            for _ in range(self.planner.warmup):
                run_compress_offload_pipeline(
                    indices,
                    gpu_inputs,
                    round_comp_groups,
                    round_comp_specs,
                    comp_bufs,
                    sizes_bufs,
                    packed_bufs,
                )

            # Measure
            t_ms = run_compress_offload_pipeline(
                indices,
                gpu_inputs,
                round_comp_groups,
                round_comp_specs,
                comp_bufs,
                sizes_bufs,
                packed_bufs,
            )
            comp_offload_times.append(t_ms)
            comp_offload_peak = max(
                comp_offload_peak, torch.cuda.max_memory_allocated() / (1024 ** 3)
            )

            round_comp_groups.clear()
            round_comp_specs.clear()
            del gpu_inputs
            cleanup_cuda()

        avg_comp_offload_ms = mean(comp_offload_times)

        # Calculate minimum temp memory requirements based on parameters
        #
        # For load+decomp pipeline (H2D → decompress, keep decompressed KV):
        #   - double_buf GPU compressed buffers for H2D: double_buf * max_batch_comp_size
        #   - batch output buffers (reused, not accumulated): batch * chunk_size
        #   - double_buf temp_mems for decompress: double_buf * dietgpu_temp_mem_bytes
        #   Total overhead = double_buf * (max_batch_comp_size + dietgpu_temp_mem_bytes) + batch * chunk_size
        #
        # For compress+offload pipeline (keep raw KV, compress → D2H):
        #   - compress output is written directly to pinned buffer (D2H)
        #   - need temp_mem for compression (just 1, since compression is on compute stream)
        #   Total overhead = 1 * dietgpu_temp_mem_bytes (minimal)

        # Load+decomp overhead (this is the larger one)
        load_decomp_overhead_bytes = (
            double_buf * max_batch_comp_size +           # GPU compressed buffers
            double_buf * self.dietgpu_temp_mem_bytes     # temp_mems
        )

        # Compress+offload overhead (minimal - just temp_mem)
        # Note: raw KV is "resident", not counted as overhead
        comp_offload_overhead_bytes = self.dietgpu_temp_mem_bytes

        # Report the larger one as min_temp_mem
        min_temp_mem_gb = max(load_decomp_overhead_bytes, comp_offload_overhead_bytes) / (1024 ** 3)

        return {
            "uncompressed_bytes": total_bytes_processed,
            "compressed_bytes": total_comp_processed,
            "compress_offload_ms": avg_comp_offload_ms,
            "load_decomp_ms": avg_load_decomp_ms,
            "compress_offload_ms_total": sum(comp_offload_times),
            "load_decomp_ms_total": sum(load_decomp_times),
            "compress_offload_peak_gb": comp_offload_peak,
            "load_decomp_peak_gb": load_decomp_peak,
            "raw_kv_gb": round_raw_kv_gb,
            "min_temp_mem_gb": min_temp_mem_gb,
            "stream_batch_size": batch,
            "stream_double_buffer": double_buf,
        }


__all__ = ["DietGpuPipelineBench"]

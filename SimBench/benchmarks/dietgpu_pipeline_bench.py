import math
import time
from typing import Dict, List, Tuple

import torch

from .common import RoundPlanner, mean, cleanup_cuda, load_kv_chunk
from .dietgpu_utils import compress_dietgpu, compress_dietgpu_groups, split_kv_groups, load_dietgpu_ops, _is_float_dtype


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


    def run(self) -> Dict[str, float]:
        batch = max(1, int(self.stream_batch_size))
        double_buf = max(1, int(self.stream_double_buffer))
        rounds = self.planner.round_slices

        def bytes_to_gb(num_bytes: int) -> float:
            return num_bytes / (1024 ** 3)

        def bytes_to_mb(num_bytes: int) -> float:
            return num_bytes / (1024 ** 2)

        def total_bytes(tensors: List[torch.Tensor]) -> int:
            return sum(t.numel() * t.element_size() for t in tensors)

        # === PHASE 0: Load data and prepare compressed chunks ===
        # Only allocate temp_mem if use_compress_data is True (compress_data API).
        # Otherwise compress_data_simple manages its own scratch internally.
        temp_mem = None
        temp_mem_bytes = 0
        if self.use_compress_data:
            temp_mem = torch.empty(self.dietgpu_temp_mem_bytes, dtype=torch.uint8, device="cuda")
            temp_mem_bytes = temp_mem.numel() * temp_mem.element_size()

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

        raw_chunks_bytes = total_bytes(raw_chunks)
        pinned_raw_chunks_bytes = total_bytes(pinned_raw_chunks)
        compressed_chunks_bytes = total_bytes(compressed_chunks)

        cleanup_cuda()

        # Calculate raw KV size for a round
        round_raw_kv_gb = sum(raw_sizes[i] for i in range(rounds[0][0], rounds[0][1])) / (1024 ** 3)

        max_chunk_comp_size = max(c.numel() for c in compressed_chunks) if compressed_chunks else 0
        max_batch_comp_size = max_chunk_comp_size * batch

        # === PHASE 2: Measure E2E latency (compress+offload, load+decomp) with peak memory ===

        # --- Measure load+decomp E2E ---

        # Right-size decompress temp_mem via compute_temp_bytes.
        # Build a representative batch of compressed views (same as what the
        # pipeline will feed to decompress_data) and ask the API how much
        # scratch is actually needed.
        _repr_indices = list(range(min(batch, len(compressed_chunks))))
        _repr_views: List[torch.Tensor] = []
        for _ri in _repr_indices:
            _raw_sz, _sizes, _shape, _dtype = chunk_meta[_ri]
            _c_gpu = compressed_chunks[_ri].to("cuda")
            _off = 0
            for _sz in _sizes:
                _repr_views.append(_c_gpu[_off : _off + _sz].clone())
                _off += _sz
        if _repr_views:
            _repr_is_float = _is_float_dtype(
                [torch.empty(1, dtype=chunk_meta[0][3], device="cuda")]
            )
            _decomp_temp_needed = torch.ops.dietgpu.compute_temp_bytes(
                _repr_is_float, _repr_views
            )
            decomp_temp_mem_bytes = int(_decomp_temp_needed * 1.1)  # 10% headroom
        else:
            decomp_temp_mem_bytes = self.dietgpu_temp_mem_bytes
        del _repr_views
        cleanup_cuda()

        temp_mems = [
            torch.empty(decomp_temp_mem_bytes, dtype=torch.uint8, device="cuda")
            for _ in range(double_buf)
        ]
        gpu_bufs = [
            torch.empty(max_batch_comp_size, dtype=torch.uint8, device="cuda")
            for _ in range(double_buf)
        ]
        load_decomp_temp_mems_bytes = total_bytes(temp_mems)
        load_decomp_gpu_bufs_bytes = total_bytes(gpu_bufs)
        copy_stream = torch.cuda.Stream()
        compute_stream = torch.cuda.Stream()
        io_events = [torch.cuda.Event() for _ in range(double_buf)]
        compute_events = [torch.cuda.Event() for _ in range(double_buf)]
        round_output_views: Dict[int, torch.Tensor] = {}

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
                            out_tensor = round_output_views[batch_indices[chunk_idx]]
                            groups = split_kv_groups(out_tensor, self.layer_group_size, self.kv_separate)

                            for sz, out_group in zip(sizes, groups, strict=False):
                                all_views.append(current_buf[offset : offset + sz])
                                out_slices.append(out_group)
                                offset += sz

                        # Detect float vs byte ANS from output dtype
                        _is_f = _is_float_dtype(out_slices) if out_slices else True
                        torch.ops.dietgpu.decompress_data(
                            compress_as_float=_is_f,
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
            offset = 0
            for idx in indices:
                raw_sz, sizes, shape, dtype = chunk_meta[idx]
                round_output_views[idx] = resident_kv[offset : offset + raw_sz].view(dtype).view(shape)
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
            del resident_kv
            cleanup_cuda()

        avg_load_decomp_ms = mean(load_decomp_times)

        # Cleanup load+decomp resources
        del gpu_bufs, temp_mems
        cleanup_cuda()

        # --- Measure compress+offload E2E ---
        # Mirror the load+decomp pipeline structure:
        #   compute_stream: batched compress (all groups in one API call)
        #   copy_stream: contiguous D2H from compress matrix output
        #   Double-buffered with events for overlap

        load_dietgpu_ops()

        # Pre-compute contiguous groups for each chunk OUTSIDE the timed section.
        # This avoids .contiguous() D2D copies during measurement.
        # We store per-chunk group metadata (num_groups, group_sizes_in_elements)
        # so we can reconstruct views from the GPU data during the pipeline.
        chunk_num_groups: List[int] = []
        for idx in range(len(raw_chunks)):
            dummy_groups = split_kv_groups(
                raw_chunks[idx], self.layer_group_size, self.kv_separate
            )
            chunk_num_groups.append(len(dummy_groups))

        # Calculate max batch compressed size for buffer pre-allocation
        max_batch_comp_size_offload = 0
        for start, end in rounds:
            idxs = list(range(start, end))
            for k in range(0, len(idxs), batch):
                chunk_indices = idxs[k : k + batch]
                batch_comp_size = sum(compressed_chunks[i].numel() for i in chunk_indices)
                max_batch_comp_size_offload = max(max_batch_comp_size_offload, batch_comp_size)

        # Pre-compute max compressed matrix dimensions across all batches
        # so we can pre-allocate double-buffered output matrices
        max_groups_per_batch = max(
            sum(chunk_num_groups[i] for i in idxs[k : k + batch])
            for start, end in rounds
            for idxs in [list(range(start, end))]
            for k in range(0, len(idxs), batch)
        )
        # Get max cols from a representative group set
        # (all groups have same dtype so cols is determined by max group size)
        _sample_groups = split_kv_groups(
            raw_chunks[0].to("cuda"), self.layer_group_size, self.kv_separate
        )
        _data_is_float = _is_float_dtype(_sample_groups)
        if _data_is_float:
            _, max_comp_cols = torch.ops.dietgpu.max_float_compressed_output_size(_sample_groups)
        else:
            _, max_comp_cols = torch.ops.dietgpu.max_any_compressed_output_size(_sample_groups)
        del _sample_groups
        cleanup_cuda()

        # Determine buffer sizes via warmup compress.
        # We compress one representative batch to learn actual temp_mem usage,
        # then right-size the temp_mem to avoid both overflow AND over-allocation.
        _warmup_groups_list: List[torch.Tensor] = []
        _warmup_chunk = raw_chunks[0].to("cuda")
        _warmup_single = split_kv_groups(_warmup_chunk, self.layer_group_size, self.kv_separate)
        if _data_is_float:
            _, max_comp_cols = torch.ops.dietgpu.max_float_compressed_output_size(_warmup_single)
        else:
            _, max_comp_cols = torch.ops.dietgpu.max_any_compressed_output_size(_warmup_single)
        _warmup_groups_list = _warmup_single * min(batch, len(raw_chunks))  # simulate a full batch
        _warmup_ngroups = len(_warmup_groups_list)

        # Warmup compress with generous temp_mem to learn actual usage
        _generous_temp = torch.empty(max_groups_per_batch * max_comp_cols * 2, dtype=torch.uint8, device="cuda")
        _warmup_comp_mat = torch.empty([_warmup_ngroups, max_comp_cols], dtype=torch.uint8, device="cuda")
        _warmup_sizes = torch.empty([_warmup_ngroups], dtype=torch.int, device="cuda")
        _warmup_result = torch.ops.dietgpu.compress_data(
            _data_is_float, _warmup_groups_list, False, _generous_temp, _warmup_comp_mat, _warmup_sizes
        )
        torch.cuda.synchronize()
        actual_temp_usage = _warmup_result[2]

        # Right-size temp_mem: use actual usage + 10% headroom
        co_temp_mem_bytes = int(actual_temp_usage * 1.1)

        del _warmup_chunk, _warmup_single, _warmup_groups_list
        del _generous_temp, _warmup_comp_mat, _warmup_sizes, _warmup_result
        cleanup_cuda()

        # Double-buffered resources (mirrors load+decomp)
        # Only ONE temp_mem is needed: compress always runs sequentially on
        # compute_stream (never two compresses at the same time), and the
        # copy_stream doesn't use temp_mem.
        temp_mem_co = torch.empty(co_temp_mem_bytes, dtype=torch.uint8, device="cuda")
        temp_mem_co_bytes = temp_mem_co.numel() * temp_mem_co.element_size()
        # Pre-allocated compress output matrices (double-buffered since
        # compute writes to one while copy reads from the other)
        
        comp_matrices = [
            torch.empty([max_groups_per_batch, max_comp_cols], dtype=torch.uint8, device="cuda")
            for _ in range(double_buf)
        ]
        
        # print size of comp matrices for debugging
        # for i, mat in enumerate(comp_matrices):
        #     print(f"comp_matrix[{i}] size: {mat.numel() * mat.element_size() / (1024 ** 2):.2f} MB, max_groups_per_batch={max_groups_per_batch}, max_comp_cols={max_comp_cols}")
        # print(f"co_temp_mem_bytes: {co_temp_mem_bytes / (1024 ** 2):.2f} MB")
        sizes_gpus = [
            torch.empty([max_groups_per_batch], dtype=torch.int, device="cuda")
            for _ in range(double_buf)
        ]
        pinned_comp_bufs = [
            torch.empty(max_batch_comp_size_offload, dtype=torch.uint8, pin_memory=True)
            for _ in range(double_buf)
        ]
        comp_matrices_bytes = total_bytes(comp_matrices)
        sizes_gpus_bytes = total_bytes(sizes_gpus)
        pinned_comp_bufs_bytes = total_bytes(pinned_comp_bufs)

        compute_stream_co = torch.cuda.Stream()
        copy_stream_co = torch.cuda.Stream()
        compute_events_co = [torch.cuda.Event() for _ in range(double_buf)]
        offload_events_co = [torch.cuda.Event() for _ in range(double_buf)]

        comp_offload_times: List[float] = []
        comp_offload_peak = 0.0

        def run_compress_offload_pipeline(
            indices: List[int],
            gpu_groups: Dict[int, List[torch.Tensor]],
        ) -> float:
            """Compress+offload pipeline mirroring load+decomp.

            Stage k compute: batched compress all groups from batch k
            Stage k-1 copy: per-row D2H of compressed data from batch k-1
            """
            round_iters = math.ceil(len(indices) / batch) if indices else 0
            if round_iters == 0:
                return 0.0

            torch.cuda.synchronize()
            t_start = time.perf_counter()

            # Store (buf_idx, num_groups) per batch iteration for D2H stage
            batch_info: List[Tuple[int, int]] = [None] * round_iters  # type: ignore

            for k in range(round_iters + 1):
                # --- Compute stage: compress batch k ---
                if k < round_iters:
                    buf_idx = k % double_buf
                    if k >= double_buf:
                        compute_stream_co.wait_event(offload_events_co[buf_idx])

                    batch_indices = indices[k * batch : (k + 1) * batch]
                    all_groups: List[torch.Tensor] = []
                    for idx in batch_indices:
                        all_groups.extend(gpu_groups[idx])

                    num_groups = len(all_groups)
                    batch_info[k] = (buf_idx, num_groups)

                    with torch.cuda.stream(compute_stream_co):
                        torch.ops.dietgpu.compress_data(
                            _data_is_float,
                            all_groups,
                            False,
                            temp_mem_co,
                            comp_matrices[buf_idx],
                            sizes_gpus[buf_idx],
                        )
                        compute_events_co[buf_idx].record(compute_stream_co)

                # --- Copy stage: D2H for batch k-1 ---
                if k > 0:
                    active_k = k - 1
                    prev_buf_idx, prev_num_groups = batch_info[active_k]

                    with torch.cuda.stream(copy_stream_co):
                        copy_stream_co.wait_event(compute_events_co[prev_buf_idx])

                        sizes_cpu = sizes_gpus[prev_buf_idx][:prev_num_groups].cpu()
                        comp_mat = comp_matrices[prev_buf_idx]

                        offset = 0
                        for i in range(prev_num_groups):
                            sz = int(sizes_cpu[i].item())
                            pinned_comp_bufs[prev_buf_idx][offset : offset + sz].copy_(
                                comp_mat[i, :sz], non_blocking=True
                            )
                            offset += sz

                        offload_events_co[prev_buf_idx].record(copy_stream_co)

            compute_stream_co.synchronize()
            copy_stream_co.synchronize()
            t_end = time.perf_counter()
            return (t_end - t_start) * 1000.0

        # Measure compress+offload with peak memory
        for start, end in rounds:
            indices = list(range(start, end))

            # Pre-load data to GPU and pre-compute contiguous groups BEFORE reset
            # (this is the "resident" KV cache that's already in GPU memory)
            gpu_groups: Dict[int, List[torch.Tensor]] = {}
            for idx in indices:
                chunk_gpu = pinned_raw_chunks[idx].to("cuda")
                gpu_groups[idx] = split_kv_groups(
                    chunk_gpu, self.layer_group_size, self.kv_separate
                )
            torch.cuda.synchronize()

            # Reset peak memory AFTER allocating input data (input is "already there")
            torch.cuda.reset_peak_memory_stats()

            # Warmup for this round
            for _ in range(self.planner.warmup):
                run_compress_offload_pipeline(indices, gpu_groups)

            # Measure
            t_ms = run_compress_offload_pipeline(indices, gpu_groups)
            comp_offload_times.append(t_ms)
            comp_offload_peak = max(
                comp_offload_peak, torch.cuda.max_memory_allocated() / (1024 ** 3)
            )

            del gpu_groups
            cleanup_cuda()

        avg_comp_offload_ms = mean(comp_offload_times)

        # Calculate minimum temp memory requirements based on parameters
        #
        # For load+decomp pipeline (H2D → decompress, keep decompressed KV):
        #   - double_buf GPU compressed buffers for H2D: double_buf * max_batch_comp_size
        #   - batch output buffers (reused, not accumulated): batch * chunk_size
        #   - double_buf temp_mems for decompress: double_buf * decomp_temp_mem_bytes
        #   Total overhead = double_buf * (max_batch_comp_size + decomp_temp_mem_bytes) + batch * chunk_size
        #
        # For compress+offload pipeline (keep raw KV, compress → D2H):
        #   - compress output is written directly to pinned buffer (D2H)
        #   - need temp_mem for compression (just 1, since compression is on compute stream)
        #   Total overhead = 1 * co_temp_mem_bytes (minimal)

        # Load+decomp overhead (this is the larger one)
        load_decomp_overhead_bytes = (
            double_buf * max_batch_comp_size +           # GPU compressed buffers
            double_buf * decomp_temp_mem_bytes           # temp_mems (right-sized via compute_temp_bytes)
        )

        # Compress+offload overhead (single temp_mem + double-buffered matrices)
        # Note: raw KV is "resident", not counted as overhead.
        # Only ONE temp_mem is needed since compress runs sequentially on compute_stream.
        comp_offload_overhead_bytes = (
            co_temp_mem_bytes +                                                       # single temp_mem for compress
            double_buf * max_groups_per_batch * max_comp_cols                          # compress output matrices
        )

        # Report the larger one as min_temp_mem
        min_temp_mem_gb = max(load_decomp_overhead_bytes, comp_offload_overhead_bytes) / (1024 ** 3)

        print("\n== DietGPU Buffer Overhead Breakdown ==")
        print(f"raw_chunks_bytes: {raw_chunks_bytes} ({bytes_to_gb(raw_chunks_bytes):.3f} GB)")
        print(f"pinned_raw_chunks_bytes: {pinned_raw_chunks_bytes} ({bytes_to_gb(pinned_raw_chunks_bytes):.3f} GB)")
        print(f"compressed_chunks_bytes: {compressed_chunks_bytes} ({bytes_to_gb(compressed_chunks_bytes):.3f} GB)")
        print(f"temp_mem_bytes (phase0): {temp_mem_bytes} ({bytes_to_mb(temp_mem_bytes):.2f} MB)")
        print(
            f"load_decomp_gpu_bufs_bytes: {load_decomp_gpu_bufs_bytes} "
            f"({bytes_to_gb(load_decomp_gpu_bufs_bytes):.3f} GB)"
        )
        print(
            f"load_decomp_temp_mems_bytes: {load_decomp_temp_mems_bytes} "
            f"({bytes_to_gb(load_decomp_temp_mems_bytes):.3f} GB)"
        )
        print(f"temp_mem_co_bytes: {temp_mem_co_bytes} ({bytes_to_mb(temp_mem_co_bytes):.2f} MB)")
        print(
            f"comp_matrices_bytes: {comp_matrices_bytes} "
            f"({bytes_to_gb(comp_matrices_bytes):.3f} GB)"
        )
        print(
            f"sizes_gpus_bytes: {sizes_gpus_bytes} "
            f"({bytes_to_mb(sizes_gpus_bytes):.2f} MB)"
        )
        print(
            f"pinned_comp_bufs_bytes: {pinned_comp_bufs_bytes} "
            f"({bytes_to_gb(pinned_comp_bufs_bytes):.3f} GB)"
        )
        print(
            "derived: "
            f"max_chunk_comp_size={max_chunk_comp_size}, max_batch_comp_size={max_batch_comp_size}, "
            f"max_batch_comp_size_offload={max_batch_comp_size_offload}, "
            f"max_groups_per_batch={max_groups_per_batch}, max_comp_cols={max_comp_cols}, "
            f"co_temp_mem_bytes={co_temp_mem_bytes}, decomp_temp_mem_bytes={decomp_temp_mem_bytes}"
        )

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

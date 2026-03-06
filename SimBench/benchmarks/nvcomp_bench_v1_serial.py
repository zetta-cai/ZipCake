import math
import time
from typing import Dict, List, Optional, Tuple

import torch

try:
    import nvidia.nvcomp as nvcomp
except ImportError:
    nvcomp = None

try:
    from nvcomp_compressor import decompose_bf16, compose_bf16, nvcomp_array_to_torch
except ImportError:
    pass

from .common import RoundPlanner, mean, cleanup_cuda, load_kv_chunk


class NvcompBench:
    """
    Pipelined nvcomp benchmark with double-buffered CUDA streams.

    Compress+offload: overlap compress (default stream) with D2H (copy_stream).
    Load+decompress:  overlap H2D (copy_stream) with decompress (default stream).

    NOTE: nvcomp codec.encode()/decode() always run on the default CUDA stream.
    We cannot dispatch them to a user-created stream.  Therefore the pipeline
    uses the *default stream* for compute and a *separate stream* for copies,
    with CUDA events to synchronise the two.
    """

    def __init__(
        self,
        planner: RoundPlanner,
        algorithm: str,
        device: str,
    ) -> None:
        self.planner = planner
        self.algorithm = algorithm
        self.device = device

    def _init_codec(self, dtype: torch.dtype):
        import nvidia.nvcomp as nvcomp

        algo_map = {
            "ans": "ANS",
            "cascaded": "Cascaded",
            "gdeflate": "GDeflate",
            "lz4": "LZ4",
            "bitcomp": "Bitcomp",
            "zstd": "Zstd",
        }
        algo_name = algo_map.get(self.algorithm.lower(), self.algorithm)
        is_f2 = dtype in (torch.float16, torch.bfloat16)
        print(f"Initializing nvcomp codec with algorithm={algo_name}, dtype={dtype}, is_f2={is_f2}")
        if algo_name == "ANS" and is_f2:
            options = {"data_type": "<f2"}
            codec = nvcomp.Codec(algorithm="ANS", **options)
            return codec, True
        return nvcomp.Codec(algorithm=algo_name), False

    # ------------------------------------------------------------------
    # run_ratio  (unchanged logic)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # run  (pipelined)
    # ------------------------------------------------------------------
    def run(self) -> Dict[str, float]:
        from nvcomp_compressor import decompose_bf16, compose_bf16, nvcomp_array_to_torch
        import nvidia.nvcomp as nvcomp

        device_obj = torch.device(self.device)
        if device_obj.type != "cuda" or device_obj.index is None:
            raise ValueError("nvcomp requires an indexed CUDA device like cuda:0")
        torch.cuda.set_device(device_obj.index)

        double_buf = 2
        rounds = self.planner.round_slices

        # ============================================================
        # PHASE 0: Load all chunks to pinned memory & pre-compress
        # ============================================================
        raw_chunks_pinned: List[torch.Tensor] = []
        raw_sizes: List[int] = []
        for path in self.planner.chunk_paths[: self.planner.total_chunks]:
            raw_cpu = load_kv_chunk(path)
            raw_sizes.append(raw_cpu.numel() * raw_cpu.element_size())
            pinned = torch.empty(
                raw_cpu.numel() * raw_cpu.element_size(), dtype=torch.uint8, pin_memory=True
            )
            pinned.copy_(raw_cpu.view(torch.uint8).view(-1))
            raw_chunks_pinned.append(pinned.view(raw_cpu.dtype).view(raw_cpu.shape))

        if not raw_chunks_pinned:
            raise ValueError("No chunks to benchmark")

        codec, use_f2_direct = self._init_codec(raw_chunks_pinned[0].dtype)

        # Pre-compress every chunk; store pinned compressed buffers + metadata.
        # This happens once outside the timed section so that we have realistic
        # compressed data for the load+decompress benchmark.
        pinned_comp_chunks: List[torch.Tensor] = []  # pinned uint8
        comp_meta: List[Dict] = []  # per-chunk: {comp_exp_size, total_comp_bytes, sm_numel}

        total_uncompressed = 0.0
        total_compressed = 0.0

        for i, pinned_raw in enumerate(raw_chunks_pinned):
            chunk_gpu = pinned_raw.to(device_obj)
            torch.cuda.synchronize()

            if use_f2_direct:
                f2 = chunk_gpu if chunk_gpu.dtype == torch.float16 else chunk_gpu.to(torch.float16)
                c_arr = codec.encode(f2.contiguous().view(-1))
                comp_size = c_arr.size
                comp_gpu = nvcomp_array_to_torch(c_arr, device_obj)[:comp_size].clone()
                del c_arr
                torch.cuda.synchronize()

                pinned_buf = torch.empty(comp_size, dtype=torch.uint8, pin_memory=True)
                pinned_buf.copy_(comp_gpu)
                torch.cuda.synchronize()
                del comp_gpu

                pinned_comp_chunks.append(pinned_buf)
                comp_meta.append({
                    "comp_exp_size": comp_size,
                    "total_comp_bytes": comp_size,
                    "sm_numel": 0,
                })
                total_uncompressed += raw_sizes[i]
                total_compressed += comp_size
            else:
                exponent, sign_mantissa = decompose_bf16(chunk_gpu, use_cuda=True)
                c_arr = codec.encode(exponent.contiguous())
                comp_size = c_arr.size
                sm_numel = sign_mantissa.numel()
                comp_gpu_exp = nvcomp_array_to_torch(c_arr, device_obj)[:comp_size].clone()
                del c_arr
                torch.cuda.synchronize()

                total_bytes = comp_size + sm_numel
                pinned_buf = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=True)
                pinned_buf[:comp_size].copy_(comp_gpu_exp)
                pinned_buf[comp_size:].copy_(sign_mantissa.view(-1).view(torch.uint8))
                torch.cuda.synchronize()
                del comp_gpu_exp, exponent, sign_mantissa

                pinned_comp_chunks.append(pinned_buf)
                comp_meta.append({
                    "comp_exp_size": comp_size,
                    "total_comp_bytes": total_bytes,
                    "sm_numel": sm_numel,
                })
                total_uncompressed += raw_sizes[i]
                total_compressed += total_bytes

            del chunk_gpu
            cleanup_cuda()

        round_raw_kv_gb = sum(
            raw_sizes[i] for i in range(rounds[0][0], rounds[0][1])
        ) / (1024 ** 3)

        max_comp_chunk = max(c.numel() for c in pinned_comp_chunks)

        # ============================================================
        # PHASE 1: Pipelined compress+offload
        #   default stream : compress chunk k
        #   copy_stream    : D2H compressed data of chunk k-1
        #   Double-buffered GPU compress-output buffers
        # ============================================================
        copy_stream = torch.cuda.Stream()
        compress_done = [torch.cuda.Event() for _ in range(double_buf)]
        copy_done = [torch.cuda.Event() for _ in range(double_buf)]

        # GPU buffers to hold compressed output (double-buffered)
        comp_gpu_bufs = [
            torch.empty(max_comp_chunk + 4096, dtype=torch.uint8, device=device_obj)
            for _ in range(double_buf)
        ]
        # Pinned landing buffer for D2H
        max_round_comp = max(
            sum(pinned_comp_chunks[i].numel() for i in range(s, e))
            for s, e in rounds
        )
        pinned_offload_buf = torch.empty(max_round_comp, dtype=torch.uint8, pin_memory=True)

        comp_offload_times: List[float] = []
        comp_offload_peak = 0.0

        def _compress_chunk_to_buf(chunk_gpu: torch.Tensor, buf: torch.Tensor) -> int:
            """Compress one chunk into *buf* on the default stream. Returns size."""
            if use_f2_direct:
                f2 = chunk_gpu if chunk_gpu.dtype == torch.float16 else chunk_gpu.to(torch.float16)
                c_arr = codec.encode(f2.contiguous().view(-1))
                csz = c_arr.size
                c_t = nvcomp_array_to_torch(c_arr, device_obj)[:csz]
                buf[:csz].copy_(c_t)
                del c_arr, c_t
                return csz
            else:
                exponent, sign_mantissa = decompose_bf16(chunk_gpu, use_cuda=True)
                c_arr = codec.encode(exponent.contiguous())
                csz = c_arr.size
                sm_sz = sign_mantissa.numel()
                c_t = nvcomp_array_to_torch(c_arr, device_obj)[:csz]
                buf[:csz].copy_(c_t)
                buf[csz: csz + sm_sz].copy_(sign_mantissa.view(-1).view(torch.uint8))
                del c_arr, c_t, exponent, sign_mantissa
                return csz + sm_sz

        def run_compress_offload(indices: List[int], gpu_kv: List[torch.Tensor]) -> float:
            """Pipeline: compress on default stream, D2H on copy_stream."""
            n = len(indices)
            if n == 0:
                return 0.0
            comp_sizes = [0] * n

            torch.cuda.synchronize()
            t0 = time.perf_counter()

            offload_offset = 0
            for k in range(n + 1):
                # -- Compress chunk k (default stream) --
                if k < n:
                    bi = k % double_buf
                    if k >= double_buf:
                        # Wait for the D2H of the previous user of this buffer
                        copy_done[bi].synchronize()
                    comp_sizes[k] = _compress_chunk_to_buf(gpu_kv[k], comp_gpu_bufs[bi])
                    compress_done[bi].record()

                # -- D2H chunk k-1 (copy_stream) --
                if k > 0:
                    pk = k - 1
                    pbi = pk % double_buf
                    sz = comp_sizes[pk]
                    with torch.cuda.stream(copy_stream):
                        copy_stream.wait_event(compress_done[pbi])
                        pinned_offload_buf[offload_offset: offload_offset + sz].copy_(
                            comp_gpu_bufs[pbi][:sz], non_blocking=True
                        )
                        copy_done[pbi].record(copy_stream)
                    offload_offset += sz

            torch.cuda.synchronize()
            copy_stream.synchronize()
            t1 = time.perf_counter()
            return (t1 - t0) * 1000.0

        for start, end in rounds:
            indices = list(range(start, end))

            # Raw KV is "already on GPU" – pre-load outside timing
            gpu_kv = [raw_chunks_pinned[i].to(device_obj) for i in indices]
            torch.cuda.synchronize()

            # Warmup
            for _ in range(self.planner.warmup):
                run_compress_offload(indices, gpu_kv)

            # Measure
            torch.cuda.reset_peak_memory_stats()
            t_ms = run_compress_offload(indices, gpu_kv)
            comp_offload_times.append(t_ms)
            comp_offload_peak = max(
                comp_offload_peak,
                torch.cuda.max_memory_allocated() / (1024 ** 3),
            )

            del gpu_kv
            cleanup_cuda()

        avg_comp_offload_ms = mean(comp_offload_times)

        del comp_gpu_bufs, pinned_offload_buf
        cleanup_cuda()

        # ============================================================
        # PHASE 2: Pipelined load+decompress
        #   copy_stream    : H2D compressed chunk k
        #   default stream : decompress chunk k-1
        #   Double-buffered GPU compressed-input buffers
        # ============================================================
        h2d_done = [torch.cuda.Event() for _ in range(double_buf)]
        decomp_done = [torch.cuda.Event() for _ in range(double_buf)]

        comp_input_bufs = [
            torch.empty(max_comp_chunk + 4096, dtype=torch.uint8, device=device_obj)
            for _ in range(double_buf)
        ]

        load_decomp_times: List[float] = []
        load_decomp_peak = 0.0

        def _decompress_chunk_inplace(
            buf: torch.Tensor,
            meta: Dict,
            shape: torch.Size,
            dtype: torch.dtype,
        ) -> torch.Tensor:
            """Decompress from *buf* on default stream, return KV tensor."""
            csz = meta["total_comp_bytes"]
            if use_f2_direct:
                comp_nv = nvcomp.as_array(buf[:csz])
                decomp_arr = codec.decode(comp_nv)
                decomp_t = nvcomp_array_to_torch(decomp_arr, device_obj)
                if decomp_t.dtype == torch.uint8:
                    decomp_t = decomp_t.view(torch.float16)
                kv = decomp_t.view(shape).to(dtype)
                del comp_nv, decomp_arr, decomp_t
                return kv
            else:
                exp_sz = meta["comp_exp_size"]
                sm_numel = meta["sm_numel"]
                exp_gpu = buf[:exp_sz]
                sm_gpu = buf[exp_sz: exp_sz + sm_numel]
                comp_nv = nvcomp.as_array(exp_gpu)
                decomp_arr = codec.decode(comp_nv)
                exponent_dec = nvcomp_array_to_torch(decomp_arr, device_obj)
                kv = compose_bf16(exponent_dec, sm_gpu, shape, use_cuda=True)
                del comp_nv, decomp_arr, exponent_dec
                return kv

        def run_load_decomp(
            indices: List[int],
            output_views: Dict[int, torch.Tensor],
        ) -> float:
            """Pipeline: H2D on copy_stream, decompress on default stream."""
            n = len(indices)
            if n == 0:
                return 0.0

            torch.cuda.synchronize()
            t0 = time.perf_counter()

            for k in range(n + 1):
                # -- H2D chunk k (copy_stream) --
                if k < n:
                    bi = k % double_buf
                    if k >= double_buf:
                        # Wait for decompress to finish using this buffer
                        decomp_done[bi].synchronize()
                    idx = indices[k]
                    csz = pinned_comp_chunks[idx].numel()
                    with torch.cuda.stream(copy_stream):
                        comp_input_bufs[bi][:csz].copy_(
                            pinned_comp_chunks[idx], non_blocking=True
                        )
                        h2d_done[bi].record(copy_stream)

                # -- Decompress chunk k-1 (default stream) --
                if k > 0:
                    pk = k - 1
                    pbi = pk % double_buf
                    pidx = indices[pk]
                    meta = comp_meta[pidx]
                    shape = raw_chunks_pinned[pidx].shape
                    dtype = raw_chunks_pinned[pidx].dtype

                    h2d_done[pbi].synchronize()
                    kv = _decompress_chunk_inplace(
                        comp_input_bufs[pbi], meta, shape, dtype,
                    )
                    output_views[pidx].copy_(kv)
                    del kv
                    decomp_done[pbi].record()

            torch.cuda.synchronize()
            copy_stream.synchronize()
            t1 = time.perf_counter()
            return (t1 - t0) * 1000.0

        for start, end in rounds:
            indices = list(range(start, end))

            # Allocate output buffer (decompressed KV cache)
            total_out_bytes = sum(raw_sizes[i] for i in indices)
            resident_kv = torch.empty(total_out_bytes, dtype=torch.uint8, device=device_obj)
            output_views: Dict[int, torch.Tensor] = {}
            offset = 0
            for idx in indices:
                sz = raw_sizes[idx]
                shape = raw_chunks_pinned[idx].shape
                dtype = raw_chunks_pinned[idx].dtype
                output_views[idx] = resident_kv[offset: offset + sz].view(dtype).view(shape)
                offset += sz
            torch.cuda.synchronize()

            # Warmup
            for _ in range(self.planner.warmup):
                run_load_decomp(indices, output_views)

            # Measure
            torch.cuda.reset_peak_memory_stats()
            t_ms = run_load_decomp(indices, output_views)
            load_decomp_times.append(t_ms)
            load_decomp_peak = max(
                load_decomp_peak,
                torch.cuda.max_memory_allocated() / (1024 ** 3),
            )

            del resident_kv, output_views
            cleanup_cuda()

        avg_load_decomp_ms = mean(load_decomp_times)

        del comp_input_bufs
        cleanup_cuda()

        return {
            "uncompressed_bytes": total_uncompressed,
            "compressed_bytes": total_compressed,
            "compress_offload_ms": avg_comp_offload_ms,
            "load_decomp_ms": avg_load_decomp_ms,
            "compress_offload_ms_total": sum(comp_offload_times),
            "load_decomp_ms_total": sum(load_decomp_times),
            "compress_offload_peak_gb": comp_offload_peak,
            "load_decomp_peak_gb": load_decomp_peak,
            "raw_kv_gb": round_raw_kv_gb,
        }


__all__ = ["NvcompBench"]

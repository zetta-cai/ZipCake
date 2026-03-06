import time
from typing import Dict, List

import torch
try:
    import nvidia.nvcomp as nvcomp
except ImportError:
    nvcomp = None

from .common import RoundPlanner, mean, cleanup_cuda, load_kv_chunk


class NvcompBench:
    """
    Serial nvcomp benchmark – one ``codec.encode()`` / ``codec.decode()``
    call per **chunk** within each round.

    Encoding paths (determined by algorithm × data dtype):

    * **ANS + bf16/fp16** – codec init with ``{"data_type": "<f2"}``.
      bf16 data is ``.view(torch.float16)`` before encode so the codec
      sees a proper 2-byte-float element count (zero-copy, no precision
      loss – the raw bits are identical).
      After decode the output (fp16) is ``.view(original_dtype)``.
    * **ANS + fp8** – byte-level ANS.  Data is ``.view(torch.uint8)``.
    * **Zstd / GDeflate / …** – always raw bytes via ``.view(torch.uint8)``.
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

    # ------------------------------------------------------------------
    @staticmethod
    def _to_codec_input(chunk_gpu: torch.Tensor, is_f2: bool):
        """Return the tensor in the form expected by the codec.

        * is_f2=True  (ANS <f2>): .view(float16) for both bf16 and fp16
          so the codec sees 2-byte float elements.
        * is_f2=False            : .view(uint8) flat bytes.
        """
        if is_f2:
            return chunk_gpu.contiguous().view(torch.float16).reshape(-1)
        else:
            return chunk_gpu.contiguous().view(torch.uint8).reshape(-1)

    # ------------------------------------------------------------------
    def run(self) -> Dict[str, float]:
        from nvcomp_compressor import NVCompCompressor, nvcomp_array_to_torch
        import nvidia.nvcomp as nvcomp

        device_obj = torch.device(self.device)
        if device_obj.type != "cuda" or device_obj.index is None:
            raise ValueError("nvcomp requires an indexed CUDA device like cuda:0")
        torch.cuda.set_device(device_obj.index)

        # ── Detect data dtype from the first chunk ──────────────────
        _first_chunk = load_kv_chunk(self.planner.chunk_paths[0])
        _data_dtype = _first_chunk.dtype
        del _first_chunk

        algo_lower = self.algorithm.lower()

        # <f2> mode:  ANS + (bf16 | fp16)
        is_f2 = (algo_lower == "ans"
                 and _data_dtype in (torch.bfloat16, torch.float16))

        # NVCompCompressor: for <f2> we always pass fp16 as codec_dtype,
        # because .view(fp16) is used to give the codec 2-byte float
        # elements.  For byte codecs, we use uint8.
        if is_f2:
            codec_dtype = torch.float16
        else:
            codec_dtype = torch.uint8

        compressor = NVCompCompressor(
            algorithm=algo_lower, data_dtype=codec_dtype
        )

        # ── PHASE 0: Scan sizes ─────────────────────────────────────
        raw_sizes: List[int] = []
        for path in self.planner.chunk_paths[: self.planner.total_chunks]:
            raw_cpu = load_kv_chunk(path)
            raw_sizes.append(raw_cpu.numel() * raw_cpu.element_size())
            del raw_cpu

        if not raw_sizes:
            raise ValueError("No chunks to benchmark")

        comp_offload_times: List[float] = []
        load_decomp_times: List[float] = []
        total_uncompressed = 0.0
        total_compressed = 0.0
        comp_offload_peak = 0.0
        load_decomp_peak = 0.0

        rounds = self.planner.round_slices
        round_raw_kv_gb = (
            sum(raw_sizes[i] for i in range(rounds[0][0], rounds[0][1]))
            / (1024 ** 3)
        )

        max_round_raw_size = max(
            sum(raw_sizes[i] for i in range(s, e)) for s, e in rounds
        )
        # Pre-allocate GPU output buffer for compressed data.
        # Compressed data is always smaller than raw, so raw size is sufficient.
        gpu_comp_buf = torch.empty(
            max_round_raw_size, dtype=torch.uint8, device=device_obj
        )
        pinned_offload_buf = torch.empty(
            max_round_raw_size, dtype=torch.uint8, pin_memory=True
        )

        # =============================================================
        # PHASE 3: compress + offload E2E
        #   Approach F: encode all → copy to pre-alloc GPU buf → 1 D2H
        # =============================================================
        for start, end in rounds:
            idxs = list(range(start, end))
            cpu_chunks = [load_kv_chunk(self.planner.chunk_paths[i])
                          for i in idxs]

            # Pin → GPU
            pinned_list = []
            for raw_cpu in cpu_chunks:
                pinned = torch.empty(
                    raw_cpu.numel() * raw_cpu.element_size(),
                    dtype=torch.uint8, pin_memory=True,
                )
                pinned.copy_(raw_cpu.view(torch.uint8).view(-1))
                pinned_list.append(
                    pinned.view(raw_cpu.dtype).view(raw_cpu.shape)
                )
            batch_gpu = [c.to(device_obj) for c in pinned_list]
            torch.cuda.synchronize()

            # warmup
            for _ in range(self.planner.warmup):
                offset = 0
                for chunk in batch_gpu:
                    enc_in = self._to_codec_input(chunk, is_f2)
                    c_arr = compressor.codec.encode(enc_in)
                    comp_size = c_arr.size
                    comp_gpu = nvcomp_array_to_torch(
                        c_arr, device_obj
                    )[:comp_size]
                    gpu_comp_buf[offset:offset + comp_size].copy_(comp_gpu)
                    offset += comp_size
                    del c_arr, comp_gpu
                pinned_offload_buf[:offset].copy_(gpu_comp_buf[:offset])
                torch.cuda.synchronize()

            # measure
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()

            offset = 0
            for chunk in batch_gpu:
                enc_in = self._to_codec_input(chunk, is_f2)
                c_arr = compressor.codec.encode(enc_in)
                comp_size = c_arr.size
                comp_gpu = nvcomp_array_to_torch(
                    c_arr, device_obj
                )[:comp_size]
                gpu_comp_buf[offset:offset + comp_size].copy_(comp_gpu)
                offset += comp_size
                del c_arr, comp_gpu
                total_uncompressed += chunk.numel() * chunk.element_size()
                total_compressed += comp_size

            # one bulk D2H
            pinned_offload_buf[:offset].copy_(gpu_comp_buf[:offset])
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            comp_offload_peak = max(
                comp_offload_peak,
                torch.cuda.max_memory_allocated() / (1024 ** 3),
            )
            comp_offload_times.append((t1 - t0) * 1000.0)

            del batch_gpu, pinned_list, cpu_chunks
            cleanup_cuda()

        # =============================================================
        # PHASE 4: load + decompress E2E (serial, per-chunk)
        # =============================================================
        for start, end in rounds:
            idxs = list(range(start, end))
            cpu_chunks = [load_kv_chunk(self.planner.chunk_paths[i])
                          for i in idxs]
            shapes = [c.shape for c in cpu_chunks]
            dtypes = [c.dtype for c in cpu_chunks]

            # compress to pinned buffers (not timed)
            pinned_list = []
            for raw_cpu in cpu_chunks:
                pinned = torch.empty(
                    raw_cpu.numel() * raw_cpu.element_size(),
                    dtype=torch.uint8, pin_memory=True,
                )
                pinned.copy_(raw_cpu.view(torch.uint8).view(-1))
                pinned_list.append(
                    pinned.view(raw_cpu.dtype).view(raw_cpu.shape)
                )
            batch_gpu = [c.to(device_obj) for c in pinned_list]
            torch.cuda.synchronize()

            # Compress each chunk, D2H to per-chunk pinned buffers
            pinned_chunks = []
            for chunk in batch_gpu:
                enc_in = self._to_codec_input(chunk, is_f2)
                c_arr = compressor.codec.encode(enc_in)
                comp_size = c_arr.size
                comp_gpu = nvcomp_array_to_torch(c_arr, device_obj)[:comp_size]
                c_pinned = torch.empty(comp_size, dtype=torch.uint8,
                                       pin_memory=True)
                c_pinned.copy_(comp_gpu)
                pinned_chunks.append((c_pinned, comp_size))
                del c_arr, comp_gpu
            torch.cuda.synchronize()

            del batch_gpu, pinned_list, cpu_chunks
            cleanup_cuda()

            # warmup
            for _ in range(self.planner.warmup):
                decompressed_kv = []
                for (c_pinned, cs), shape, dt in zip(
                    pinned_chunks, shapes, dtypes
                ):
                    gpu_comp = torch.empty(
                        cs, dtype=torch.uint8, device=device_obj
                    )
                    gpu_comp.copy_(c_pinned)
                    torch.cuda.synchronize()
                    comp_nv = nvcomp.as_array(gpu_comp)
                    dec_arr = compressor.codec.decode(comp_nv)
                    out = nvcomp_array_to_torch(
                        dec_arr, device_obj
                    ).clone()
                    del dec_arr, comp_nv
                    out = out.view(torch.uint8).view(dt).view(shape)
                    decompressed_kv.append(out)
                    del gpu_comp
                torch.cuda.synchronize()
                del decompressed_kv
                cleanup_cuda()

            # measure
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()

            # H2D all compressed chunks (each into its own aligned buffer)
            gpu_comps = []
            for c_pinned, cs in pinned_chunks:
                gpu_comp = torch.empty(
                    cs, dtype=torch.uint8, device=device_obj
                )
                gpu_comp.copy_(c_pinned)
                gpu_comps.append(gpu_comp)
            torch.cuda.synchronize()

            # Decode per chunk
            decompressed_kv = []
            for gpu_comp, (_, cs), shape, dt in zip(
                gpu_comps, pinned_chunks, shapes, dtypes
            ):
                comp_nv = nvcomp.as_array(gpu_comp)
                dec_arr = compressor.codec.decode(comp_nv)
                out = nvcomp_array_to_torch(
                    dec_arr, device_obj
                ).clone()
                del dec_arr, comp_nv
                out = out.view(torch.uint8).view(dt).view(shape)
                decompressed_kv.append(out)
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            load_decomp_times.append((t1 - t0) * 1000.0)
            load_decomp_peak = max(
                load_decomp_peak,
                torch.cuda.max_memory_allocated() / (1024 ** 3),
            )

            del decompressed_kv, pinned_chunks, gpu_comps
            cleanup_cuda()

        # =============================================================
        # Results
        # =============================================================
        return {
            "uncompressed_bytes": total_uncompressed,
            "compressed_bytes": total_compressed,
            "compress_only_ms": 0.0,
            "decompress_only_ms": 0.0,
            "compress_offload_ms": mean(comp_offload_times),
            "load_decomp_ms": mean(load_decomp_times),
            "compress_only_ms_total": 0.0,
            "decompress_only_ms_total": 0.0,
            "compress_offload_ms_total": sum(comp_offload_times),
            "load_decomp_ms_total": sum(load_decomp_times),
            "compress_offload_peak_gb": comp_offload_peak,
            "load_decomp_peak_gb": load_decomp_peak,
            "raw_kv_gb": round_raw_kv_gb,
        }


__all__ = ["NvcompBench"]
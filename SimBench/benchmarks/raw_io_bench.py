import time
from typing import Dict, List

import torch

from .common import RoundPlanner, PinnedBufferPool, bw, load_kv_chunk, cleanup_cuda


class RawIOBench:
    def __init__(self, planner: RoundPlanner) -> None:
        self.planner = planner

    def run(self) -> Dict[str, float]:
        print(
            f"  Loading {self.planner.total_chunks} chunks to CPU (pin {self.planner.round_size} per round)..."
        )
        raw_chunks: List[torch.Tensor] = []
        chunk_sizes: List[int] = []
        for path in self.planner.chunk_paths[: self.planner.total_chunks]:
            chunk = load_kv_chunk(path)
            raw_chunks.append(chunk)
            chunk_sizes.append(chunk.numel() * chunk.element_size())

        pinned_pool = PinnedBufferPool()
        stream = torch.cuda.Stream()

        h2d_batch_times: List[float] = []
        d2h_batch_times: List[float] = []
        total_bytes = 0.0
        measured_batches = 0
        peak_memory_gb = 0.0

        for measure, start, end in self.planner.iter_rounds():
            batch_indices = list(range(start, end))
            batch_sizes = [chunk_sizes[i] for i in batch_indices]
            total_batch_bytes = sum(batch_sizes)
            merged_pinned = pinned_pool.get(total_batch_bytes, name="raw_merged_in")
            merged_out = pinned_pool.get(total_batch_bytes, name="raw_merged_out")
            
            # Use exact size allocation for accurate memory measurement
            # (don't use pool which rounds up to power-of-2)
            merged_gpu = torch.empty(total_batch_bytes, dtype=torch.uint8, device="cuda")

            offset = 0
            for i in batch_indices:
                byte_count = chunk_sizes[i]
                merged_pinned[offset : offset + byte_count].copy_(
                    raw_chunks[i].view(torch.uint8).reshape(-1)
                )
                offset += byte_count

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()

            with torch.cuda.stream(stream):
                merged_gpu[:total_batch_bytes].copy_(merged_pinned, non_blocking=True)
            stream.synchronize()

            t1 = time.perf_counter()
            h2d_ms = (t1 - t0) * 1000.0

            torch.cuda.synchronize()
            t2 = time.perf_counter()

            with torch.cuda.stream(stream):
                merged_out[:total_batch_bytes].copy_(merged_gpu[:total_batch_bytes], non_blocking=True)
            stream.synchronize()

            t3 = time.perf_counter()
            d2h_ms = (t3 - t2) * 1000.0

            if measure:
                measured_batches += 1
                total_bytes += sum(batch_sizes)
                h2d_batch_times.append(h2d_ms)
                d2h_batch_times.append(d2h_ms)
                peak_memory_gb = max(peak_memory_gb, torch.cuda.max_memory_allocated() / (1024 ** 3))

            cleanup_cuda()

        h2d_total_time = sum(h2d_batch_times)
        d2h_total_time = sum(d2h_batch_times)

        avg_h2d_ms = (h2d_total_time / measured_batches) if measured_batches > 0 else 0.0
        avg_d2h_ms = (d2h_total_time / measured_batches) if measured_batches > 0 else 0.0
        
        # Calculate theoretical raw KV size for a round
        round_raw_kv_gb = sum(chunk_sizes[:min(self.planner.round_size, len(chunk_sizes))]) / (1024 ** 3)

        return {
            "raw_bytes": total_bytes,
            "raw_h2d_ms": avg_h2d_ms,
            "raw_d2h_ms": avg_d2h_ms,
            "raw_h2d_bw": bw(total_bytes, h2d_total_time),
            "raw_d2h_bw": bw(total_bytes, d2h_total_time),
            "peak_memory_gb": peak_memory_gb,
            "raw_kv_gb": round_raw_kv_gb,
        }


__all__ = ["RawIOBench"]

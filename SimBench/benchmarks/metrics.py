from typing import Dict

from .common import bw


def print_metrics(name: str, result: Dict[str, float], raw_bytes: float) -> None:
    uncomp = result["uncompressed_bytes"]
    comp = result["compressed_bytes"]
    ratio = uncomp / max(comp, 1.0)
    print(f"\n== {name} ==")
    print(f"ratio: {ratio:.3f}x")
    print(f"uncompressed_bytes: {uncomp:.0f} ({uncomp / 1024 ** 3:.3f} GB)")
    print(f"compressed_bytes:   {comp:.0f} ({comp / 1024 ** 3:.3f} GB)")

    raw_kv_gb = result.get("raw_kv_gb", 0.0)

    if "compress_offload_peak_gb" in result:
        peak_gb = result["compress_offload_peak_gb"]
        overhead_gb = peak_gb - raw_kv_gb
        dietgpu_oh = result.get("dietgpu_internal_overhead_gb", 0.0)
        oh_note = ""
        if dietgpu_oh > 0:
            oh_note = f", dietgpu_internal: {dietgpu_oh:.3f} GB"
        print(f"compress_offload_peak: {peak_gb:.3f} GB (raw_kv: {raw_kv_gb:.3f} GB, overhead: {overhead_gb:.3f} GB{oh_note})")
    if "load_decomp_peak_gb" in result:
        peak_gb = result["load_decomp_peak_gb"]
        overhead_gb = peak_gb - raw_kv_gb
        dietgpu_oh = result.get("dietgpu_internal_overhead_gb", 0.0)
        oh_note = ""
        if dietgpu_oh > 0:
            oh_note = f", dietgpu_internal: {dietgpu_oh:.3f} GB"
        print(f"load_decomp_peak: {peak_gb:.3f} GB (raw_kv: {raw_kv_gb:.3f} GB, overhead: {overhead_gb:.3f} GB{oh_note})")

    # Print pipeline parameters and temp mem for CompactKV
    if "min_temp_mem_gb" in result:
        batch = result.get("stream_batch_size", 0)
        double_buf = result.get("stream_double_buffer", 0)
        min_temp_gb = result["min_temp_mem_gb"]
        print(f"pipeline_params: batch={batch}, double_buffer={double_buf}")
        print(f"min_temp_mem (theoretical): {min_temp_gb:.3f} GB")

    comp_offload_total = result.get("compress_offload_ms_total", result["compress_offload_ms"])
    load_decomp_total = result.get("load_decomp_ms_total", result["load_decomp_ms"])
    print(
        f"compress+offload_ms: {result['compress_offload_ms']:.3f} | bw {bw(uncomp, comp_offload_total):.2f} GB/s"
    )
    print(
        f"load+decomp_ms: {result['load_decomp_ms']:.3f} | bw {bw(uncomp, load_decomp_total):.2f} GB/s"
    )


def print_analysis(name: str, result: Dict[str, float], raw_metrics: Dict[str, float]) -> None:
    uncomp = result["uncompressed_bytes"]
    comp = result["compressed_bytes"]
    ratio = uncomp / max(comp, 1.0)

    raw_h2d_ms = raw_metrics["raw_h2d_ms"]
    raw_bw = raw_metrics["raw_h2d_bw"]

    load_decomp_ms = result["load_decomp_ms"]

    theoretical_h2d_ms = raw_h2d_ms / ratio

    actual_speedup = raw_h2d_ms / load_decomp_ms if load_decomp_ms > 0 else 0
    theoretical_speedup = ratio
    achievable_speedup = theoretical_speedup

    print(f"\n  --- Analysis for {name} ---")
    print(f"  Raw H2D time (per batch): {raw_h2d_ms:.3f} ms @ {raw_bw:.1f} GB/s")
    print(f"  Compressed H2D time (theoretical): {theoretical_h2d_ms:.3f} ms (= raw/{ratio:.3f})")
    print(f"  Decompress kernel time: (not measured)")
    print("  ")
    print(f"  Actual load+decomp time: {load_decomp_ms:.3f} ms")
    print("  ")
    print(f"  Theoretical speedup (ratio): {theoretical_speedup:.3f}x")
    print(f"  Achievable speedup (with decomp): {achievable_speedup:.3f}x")
    print(f"  Actual speedup: {actual_speedup:.3f}x")
    print(
        f"  Efficiency vs achievable: {actual_speedup / achievable_speedup * 100:.1f}%"
        if achievable_speedup > 0
        else "  Efficiency: N/A"
    )

    if load_decomp_ms > theoretical_h2d_ms:
        print("  Bottleneck: Decompression or pipeline overhead")
    else:
        print("  Bottleneck: PCIe H2D transfer")


__all__ = ["print_metrics", "print_analysis"]

#!/usr/bin/env python3
"""Modular KV cache compression benchmark CLI."""

import argparse

from benchmarks import (
    RoundPlanner,
    RawIOBench,
    DietGpuBench,
    DietGpuPipelineBench,
    NvcompBench,
    print_metrics,
    print_analysis,
)
from benchmarks.common import load_chunk_files


def _print_ratio(name: str, result: dict) -> None:
    uncomp = result["uncompressed_bytes"]
    comp = result["compressed_bytes"]
    ratio = uncomp / max(comp, 1.0)
    print(f"\n== {name} ==")
    print(f"ratio: {ratio:.3f}x")
    print(f"uncompressed_bytes: {uncomp:.0f} ({uncomp / 1024 ** 3:.3f} GB)")
    print(f"compressed_bytes:   {comp:.0f} ({comp / 1024 ** 3:.3f} GB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="KV cache end-to-end compression benchmark")
    parser.add_argument("--input-root", required=True, help="raw_kvcache/<dataset> root")
    parser.add_argument(
        "--codecs",
        nargs="+",
        default=["dietgpu", "compactkv", "nvcomp-ans", "nvcomp-zstd", "nvcomp-gdeflate"],
    )
    parser.add_argument("--max-chunks", type=int, default=64, help="Per-round chunk count")
    parser.add_argument("--num-chunks", type=int, help="Total number of chunks to test")
    parser.add_argument("--layer-group-size", type=int, default=4)
    parser.add_argument("--kv-separate", action="store_true", default=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stream-batch-size", type=int, default=2)
    parser.add_argument("--stream-double-buffer", type=int, default=2)
    parser.add_argument("--dietgpu-temp-mem-bytes", type=int, default=16 << 20)
    parser.add_argument("--dietgpu-use-compress-data", action="store_true")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Override token-dimension chunk size. Chunks larger than this "
        "are split. Defaults to the value in meta.json.",
    )
    args = parser.parse_args()

    chunk_paths = load_chunk_files(args.input_root, chunk_size_override=args.chunk_size)
    print(f"Found {len(chunk_paths)} chunk files in {args.input_root} with chunk_size_override={args.chunk_size}")
    # exit(1)
    planner = RoundPlanner(
        chunk_paths=chunk_paths,
        num_chunks=args.num_chunks,
        max_chunks=args.max_chunks,
        warmup=args.warmup,
    )

    print(
        f"Configured for total_chunks={planner.total_chunks}, "
        f"max_chunks_per_round={planner.round_size}, rounds={planner.num_rounds}, warmup={args.warmup}"
    )



    raw_metrics = RawIOBench(planner).run()
    print("\n== RAW KV ==")
    print(f"raw_load_ms: {raw_metrics['raw_h2d_ms']:.3f} | bw {raw_metrics['raw_h2d_bw']:.2f} GB/s")
    print(f"raw_offload_ms: {raw_metrics['raw_d2h_ms']:.3f} | bw {raw_metrics['raw_d2h_bw']:.2f} GB/s")
    peak_gb = raw_metrics.get("peak_memory_gb", 0.0)
    raw_kv_gb = raw_metrics.get("raw_kv_gb", 0.0)
    print(f"peak_memory: {peak_gb:.3f} GB (theoretical raw_kv: {raw_kv_gb:.3f} GB)")

    for codec in args.codecs:
        codec_key = codec.lower()
        if codec_key == "dietgpu":
            result = DietGpuBench(
                planner,
                layer_group_size=0,
                kv_separate=False,
                stream_batch_size=args.max_chunks,
                dietgpu_temp_mem_bytes=args.dietgpu_temp_mem_bytes,
                use_compress_data=False,
            ).run()
            print_metrics(codec, result, raw_metrics["raw_bytes"])
        elif codec_key in ("compactkv", "dietgpu-pipeline"):
            result = DietGpuPipelineBench(
                planner,
                layer_group_size=args.layer_group_size,
                kv_separate=args.kv_separate,
                stream_batch_size=args.stream_batch_size,
                stream_double_buffer=args.stream_double_buffer,
                dietgpu_temp_mem_bytes=args.dietgpu_temp_mem_bytes,
                use_compress_data=args.dietgpu_use_compress_data,
            ).run()
            print_metrics("CompactKV", result, raw_metrics["raw_bytes"])
            print_analysis("CompactKV", result, raw_metrics)
        elif codec_key.startswith("nvcomp"):
            alg_map = {
                "nvcomp-ans": "ans",
                "nvcomp-zstd": "zstd",
                "nvcomp-gdeflate": "gdeflate",
            }
            result = NvcompBench(
                planner,
                algorithm=alg_map[codec_key],
                device=args.device
            ).run()
            print_metrics(codec, result, raw_metrics["raw_bytes"])
            print_analysis(codec, result, raw_metrics)
        else:
            raise ValueError(f"Unsupported codec {codec}")


if __name__ == "__main__":
    import os
    main()
    # Force-exit to avoid nvcomp destructor segfault during Python shutdown.
    # The nvcomp C++ codec objects crash when Python's atexit handlers run
    # after CUDA context teardown. This is a known nvcomp binding issue.
    os._exit(0)
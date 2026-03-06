#!/usr/bin/env python3
"""
Benchmark and optimization analysis for DietGPU KV cache compression.

This script systematically evaluates different strategies for compressing
per-layer KV cache chunks, exploring the trade-off between compression ratio
and throughput.

Key findings:
- Per-layer split (72 tensors) gives best ratio (0.69) but worst throughput (440 GB/s)
- Merging K+V per layer (36 tensors) gives good balance (0.71 ratio, 472 GB/s)  
- Fewer batches = faster decode but worse ratio
- ProbBits=9 could further improve throughput with minimal ratio impact

Usage:
    python bench_dietgpu_kv_optimize.py --data-root raw_kvcache/qwen3_bf16
"""

import os
import sys
import torch
import argparse
import time
import json
import numpy as np
from collections import Counter
from typing import List, Dict, Tuple, Optional, Any


def load_dietgpu(lib_path: str = None):
    """Load the DietGPU library."""
    if lib_path is None:
        lib_path = "/home/jzcai/CompressTransformer/dietgpu/build/lib/libdietgpu.so"
    torch.ops.load_library(lib_path)
    return lib_path


def load_kv_chunk(path: str, max_tokens: int = 256) -> torch.Tensor:
    """Load a KV cache chunk from disk."""
    item = torch.load(path, map_location='cpu')
    if isinstance(item, dict) and 'kv_2ltd' in item:
        t = item['kv_2ltd']
    else:
        t = item
    if t.shape[2] > max_tokens:
        t = t[:, :, :max_tokens, :]
    return t


def analyze_entropy(tensor: torch.Tensor) -> Dict:
    """Analyze bf16 comp-byte entropy of a tensor."""
    raw = tensor.contiguous().view(-1).to(torch.bfloat16)
    raw_u16 = raw.view(torch.uint16).numpy().astype(np.uint32)
    
    v = raw_u16 * 65536 + raw_u16
    v = ((v << 1) | (v >> 31)) & 0xFFFFFFFF
    comp = (v >> 24).astype(np.uint8)
    
    total = len(comp)
    comp_counts = Counter(comp.flatten().tolist())
    
    probs = np.array([comp_counts.get(i, 0) / total for i in range(256)])
    probs = probs[probs > 0]
    entropy = -np.sum(probs * np.log2(probs))
    
    return {
        'entropy': entropy,
        'unique_symbols': len(comp_counts),
        'total_bytes': total * 2,
        'theoretical_ratio': (total * entropy / 8 + total) / (total * 2),
    }


def benchmark_decompress(
    tensors: List[torch.Tensor],
    dev: torch.device,
    temp_mem: torch.Tensor,
    num_runs: int = 20,
    warmup: int = 3,
) -> Dict:
    """Benchmark DietGPU compression and decompression."""
    actual_bytes = sum(t.numel() * t.element_size() for t in tensors)
    
    # Compress
    rows, cols = torch.ops.dietgpu.max_float_compressed_output_size(tensors)
    comp = torch.empty([rows, cols], dtype=torch.uint8, device=dev)
    sizes = torch.zeros([len(tensors)], dtype=torch.int, device=dev)
    
    # Warmup compress
    for _ in range(warmup):
        comp, sizes, _ = torch.ops.dietgpu.compress_data(
            True, tensors, False, temp_mem, comp, sizes
        )
    torch.cuda.synchronize()
    
    # Benchmark compress
    comp_times = []
    for _ in range(num_runs):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        comp, sizes, _ = torch.ops.dietgpu.compress_data(
            True, tensors, False, temp_mem, comp, sizes
        )
        e.record()
        torch.cuda.synchronize()
        comp_times.append(s.elapsed_time(e))
    
    total_comp = sizes.cpu().sum().item()
    
    # Prepare decompress
    comp_ts = [*comp]
    out_ts = [torch.empty_like(t) for t in tensors]
    out_st = torch.empty([len(tensors)], dtype=torch.uint8, device=dev)
    out_sz = torch.empty([len(tensors)], dtype=torch.int32, device=dev)
    
    # Warmup decompress
    for _ in range(warmup):
        torch.ops.dietgpu.decompress_data(
            True, comp_ts, out_ts, False, temp_mem, out_st, out_sz
        )
    torch.cuda.synchronize()
    
    # Benchmark decompress
    decomp_times = []
    for _ in range(num_runs):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        torch.ops.dietgpu.decompress_data(
            True, comp_ts, out_ts, False, temp_mem, out_st, out_sz
        )
        e.record()
        torch.cuda.synchronize()
        decomp_times.append(s.elapsed_time(e))
    
    # Validate
    for a, b in zip(tensors, out_ts):
        assert torch.equal(a, b), "Decompression mismatch!"
    
    avg_comp = np.median(comp_times)
    avg_decomp = np.median(decomp_times)
    
    return {
        'batch_size': len(tensors),
        'original_bytes': actual_bytes,
        'compressed_bytes': total_comp,
        'ratio': total_comp / actual_bytes,
        'comp_ms': avg_comp,
        'decomp_ms': avg_decomp,
        'comp_gbps': actual_bytes / 1e9 / (avg_comp * 1e-3),
        'decomp_gbps': actual_bytes / 1e9 / (avg_decomp * 1e-3),
    }


def benchmark_split_size_decompress(
    data: torch.Tensor,
    split_sizes: torch.Tensor,
    dev: torch.device,
    temp_mem: torch.Tensor,
    num_runs: int = 20,
    warmup: int = 3,
) -> Dict:
    """Benchmark DietGPU split_size compression and decompression."""
    actual_bytes = data.numel() * data.element_size()
    num_splits = split_sizes.numel()
    
    # Compress using split_size
    for _ in range(warmup):
        comp_list, sizes, _ = torch.ops.dietgpu.compress_data_split_size(
            True, data, split_sizes, False, temp_mem, None, None
        )
    torch.cuda.synchronize()
    
    comp_times = []
    for _ in range(num_runs):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        comp_list, sizes, _ = torch.ops.dietgpu.compress_data_split_size(
            True, data, split_sizes, False, temp_mem, None, None
        )
        e.record()
        torch.cuda.synchronize()
        comp_times.append(s.elapsed_time(e))
    
    total_comp = sizes.cpu().sum().item()
    
    # Decompress
    out_ts = [torch.empty([s.item()], dtype=data.dtype, device=dev) for s in split_sizes]
    out_st = torch.empty([num_splits], dtype=torch.uint8, device=dev)
    out_sz = torch.empty([num_splits], dtype=torch.int32, device=dev)
    
    for _ in range(warmup):
        torch.ops.dietgpu.decompress_data(
            True, comp_list, out_ts, False, temp_mem, out_st, out_sz
        )
    torch.cuda.synchronize()
    
    decomp_times = []
    for _ in range(num_runs):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        torch.ops.dietgpu.decompress_data(
            True, comp_list, out_ts, False, temp_mem, out_st, out_sz
        )
        e.record()
        torch.cuda.synchronize()
        decomp_times.append(s.elapsed_time(e))
    
    avg_comp = np.median(comp_times)
    avg_decomp = np.median(decomp_times)
    
    return {
        'batch_size': num_splits,
        'original_bytes': actual_bytes,
        'compressed_bytes': total_comp,
        'ratio': total_comp / actual_bytes,
        'comp_ms': avg_comp,
        'decomp_ms': avg_decomp,
        'comp_gbps': actual_bytes / 1e9 / (avg_comp * 1e-3),
        'decomp_gbps': actual_bytes / 1e9 / (avg_decomp * 1e-3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, required=True)
    parser.add_argument('--lib-path', type=str, default=None)
    parser.add_argument('--orig-lib-path', type=str, 
                       default="/home/jzcai/dietgpu/build/lib/libdietgpu.so")
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--num-runs', type=int, default=20)
    parser.add_argument('--limit-chunks', type=int, default=1)
    args = parser.parse_args()
    
    dev = torch.device('cuda:0')
    
    # Load library
    lib_path = load_dietgpu(args.lib_path)
    print(f"DietGPU library: {lib_path}")
    
    # Load data
    data_root = args.data_root
    layer_dirs = sorted([d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))])
    
    chunks = []
    for layer_dir in layer_dirs[:args.limit_chunks]:
        layer_path = os.path.join(data_root, layer_dir)
        for f in sorted(os.listdir(layer_path))[:1]:
            chunk_file = os.path.join(layer_path, f)
            t = load_kv_chunk(chunk_file, args.max_tokens)
            chunks.append(t)
            break
    
    if not chunks:
        print("No data found!")
        return
    
    t = chunks[0]
    print(f"\nChunk shape: {t.shape}, dtype: {t.dtype}")
    print(f"Total size: {t.numel() * t.element_size()} bytes = {t.numel() * t.element_size() / 1024 / 1024:.1f} MB")
    
    L = t.shape[1]  # num layers
    T = t.shape[2]  # tokens
    D = t.shape[3]  # hidden dim
    
    # Entropy analysis
    print(f"\n{'='*70}")
    print("ENTROPY ANALYSIS")
    print(f"{'='*70}")
    info = analyze_entropy(t)
    print(f"Overall: entropy={info['entropy']:.4f} bits, unique={info['unique_symbols']}, theoretical_ratio={info['theoretical_ratio']:.4f}")
    
    for kv_name, kv_idx in [('K', 0), ('V', 1)]:
        info = analyze_entropy(t[kv_idx])
        print(f"  {kv_name}: entropy={info['entropy']:.4f} bits, unique={info['unique_symbols']}")
    
    temp_mem = torch.empty([512 * 1024 * 1024], dtype=torch.uint8, device=dev)
    
    # Batching strategies
    print(f"\n{'='*70}")
    print("DECOMPRESS PERFORMANCE vs BATCHING STRATEGY")
    print(f"{'='*70}")
    print(f"{'Strategy':<40} | {'Batch':>5} | {'Ratio':>7} | {'Comp GB/s':>10} | {'Decomp GB/s':>11} | {'Decomp ms':>9}")
    print("-" * 100)
    
    strategies = []
    
    # Strategy 1: 72 per-layer tensors (K and V separate)
    ts = []
    for kv in range(2):
        for l in range(L):
            ts.append(t[kv, l].contiguous().to(dev))
    r = benchmark_decompress(ts, dev, temp_mem, args.num_runs)
    strategies.append(('72: per-layer K+V separate', r))
    
    # Strategy 2: 36 per-layer tensors (K_i and V_i merged)
    ts = []
    for l in range(L):
        merged = torch.cat([t[0, l], t[1, l]], dim=0).contiguous().to(dev)
        ts.append(merged)
    r = benchmark_decompress(ts, dev, temp_mem, args.num_runs)
    strategies.append(('36: per-layer KV merged', r))
    
    # Strategy 3: Group layers by 2 (18 tensors)
    ts = []
    for l in range(0, L, 2):
        end = min(l + 2, L)
        merged = torch.cat([t[0, l:end].reshape(-1), t[1, l:end].reshape(-1)], dim=0).contiguous().to(dev)
        ts.append(merged)
    r = benchmark_decompress(ts, dev, temp_mem, args.num_runs)
    strategies.append(('18: 2-layer groups KV', r))
    
    # Strategy 4: Group layers by 4 (9 tensors)
    ts = []
    for l in range(0, L, 4):
        end = min(l + 4, L)
        merged = torch.cat([t[0, l:end].reshape(-1), t[1, l:end].reshape(-1)], dim=0).contiguous().to(dev)
        ts.append(merged)
    r = benchmark_decompress(ts, dev, temp_mem, args.num_runs)
    strategies.append(('9: 4-layer groups KV', r))
    
    # Strategy 5: All K as one, all V as one (2 tensors)
    ts = [t[0].contiguous().reshape(-1).to(dev), t[1].contiguous().reshape(-1).to(dev)]
    r = benchmark_decompress(ts, dev, temp_mem, args.num_runs)
    strategies.append(('2: all-K + all-V', r))
    
    # Strategy 6: Everything as one tensor
    ts = [t.contiguous().reshape(-1).to(dev)]
    r = benchmark_decompress(ts, dev, temp_mem, args.num_runs)
    strategies.append(('1: single tensor', r))
    
    # Strategy 7: split_size mode - K contiguous, split by layer
    K_flat = t[0].contiguous().reshape(-1).to(dev)
    split_sizes = torch.tensor([T * D] * L, dtype=torch.int32)
    r = benchmark_split_size_decompress(K_flat, split_sizes, dev, temp_mem, args.num_runs)
    r['original_bytes'] *= 2  # account for V too
    strategies.append(('split_size: K only (36 splits)', r))
    
    for name, r in strategies:
        print(f"{name:<40} | {r['batch_size']:>5} | {r['ratio']:>7.4f} | {r['comp_gbps']:>10.1f} | {r['decomp_gbps']:>11.1f} | {r['decomp_ms']:>9.3f}")
    
    # Metadata analysis
    print(f"\n{'='*70}")
    print("METADATA OVERHEAD ANALYSIS")
    print(f"{'='*70}")
    
    block_size = 4096
    for name, r in strategies:
        batch_sz = r['batch_size']
        orig = r['original_bytes']
        comp = r['compressed_bytes']
        
        # Each batch element has: header(32) + probs(512) + warpStates(blocks*128) + blockWords(blocks*8)
        per_elem_bytes = orig // batch_sz // 2  # comp bytes per element (half of bf16)
        blocks_per_elem = (per_elem_bytes + block_size - 1) // block_size
        meta_per_elem = 32 + 512 + blocks_per_elem * 128 + blocks_per_elem * 8
        total_meta = meta_per_elem * batch_sz
        
        print(f"{name:<40} | metadata={total_meta:>8d} bytes ({total_meta/comp*100:>5.1f}% of compressed)")
    
    print(f"\n{'='*70}")
    print("RECOMMENDATIONS")
    print(f"{'='*70}")
    
    # Find best decompress throughput with < 0.72 ratio
    best = None
    for name, r in strategies:
        if r['ratio'] < 0.72:
            if best is None or r['decomp_gbps'] > best[1]['decomp_gbps']:
                best = (name, r)
    
    if best:
        print(f"Best strategy (ratio < 0.72): {best[0]}")
        print(f"  Ratio: {best[1]['ratio']:.4f}, Decomp: {best[1]['decomp_gbps']:.1f} GB/s")


if __name__ == '__main__':
    main()

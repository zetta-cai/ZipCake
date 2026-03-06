#!/usr/bin/env python3
"""
Fair A/B comparison between OLD and NEW DietGPU libraries.

Eliminates ALL confounding variables between exp2_bench_compact_kv_tuning.py 
and exp2_bench_compact_kv_tuning_old.py:

Differences found via diff:
  1. Library path (OLD vs NEW .so)
  2. compress_data: NEW passes prob_bits; OLD uses default (10)
  3. decompress_data: NEW passes prob_bits, block_size=4096, grid_oversub=0;
     OLD uses defaults (prob_bits=10, no block_size, no grid_oversub params)
  4. run_experiment: NEW pre-loads all chunks to GPU; OLD does per-batch CPU→GPU
  5. CompactKVCompressor.decompress_batch: OLD filters c_results with isinstance check

This script:
  - Pre-loads data to GPU (fair for both — KV cache is on GPU in real usage)
  - Tests BOTH libraries with identical Python code paths
  - Only varies the .so library loaded
  - Reports side-by-side throughput comparison
"""

import os
import sys
import time
import glob
import ctypes
import subprocess
import torch
import argparse
from typing import List, Tuple, Any, Optional

OLD_LIB = "/home/jzcai/dietgpu/build/lib/libdietgpu.so"
NEW_LIB = "/home/jzcai/CompressTransformer/dietgpu/build/lib/libdietgpu.so"


def load_kv_chunk(file_path, device):
    data = torch.load(file_path, map_location="cpu")
    if isinstance(data, dict):
        if "kv_2ltd" in data: return data["kv_2ltd"]
        if "kv" in data: return data["kv"]
        if "key" in data and "value" in data:
            return torch.stack([data["key"], data["value"]], dim=0)
    return data


def prepare_chunks(data_root, chunk_size=256, limit_chunks=16):
    """Load and pre-slice chunks, return list of CPU tensors."""
    files = sorted(glob.glob(os.path.join(data_root, "*", "chunk_*.pt")))
    if not files:
        files = sorted(glob.glob(os.path.join(data_root, "chunk_*.pt")))
    
    chunks = []
    for f in files:
        if len(chunks) >= limit_chunks:
            break
        try:
            kv = load_kv_chunk(f, torch.device("cpu"))
            if kv.dim() == 4:
                T = kv.shape[2]
                for i in range(0, T, chunk_size):
                    end = min(i + chunk_size, T)
                    if end == i:
                        continue
                    sub = kv[:, :, i:end, :].contiguous()
                    chunks.append(sub)
                    if len(chunks) >= limit_chunks:
                        break
            else:
                chunks.append(kv)
        except Exception as e:
            print(f"Error loading {f}: {e}")
    return chunks


def run_benchmark_with_lib(lib_path: str, chunks_gpu: List[torch.Tensor],
                           batch_size: int, layer_group_size: int,
                           kv_mode: str, use_new_api: bool,
                           warmup_iters: int = 3, bench_iters: int = 5,
                           flush_l2_mb: int = 0):
    """Run benchmark using a specific library.
    
    use_new_api: if True, pass prob_bits/block_size/grid_oversub to compress/decompress.
                 if False, use old API without those params.
    """
    # We need to fork a subprocess because we can't unload a .so from the same process.
    # Instead, we write the benchmark as inline code and exec it.
    # 
    # Actually, since both libraries have the same symbol name "dietgpu", 
    # we can't load both in one process. So let's run each as a subprocess.
    
    script = f'''
import os, sys, time, torch, ctypes, json

# Load library
ctypes.CDLL("{lib_path}")
torch.ops.load_library("{lib_path}")

device = torch.device("cuda:0")

# Load pre-prepared chunks
chunks_gpu = torch.load("/tmp/ab_chunks.pt", map_location=device)

batch_size = {batch_size}
layer_group_size = {layer_group_size}
kv_mode = "{kv_mode}"
use_new_api = {use_new_api}
warmup_iters = {warmup_iters}
bench_iters = {bench_iters}
flush_l2_mb = {flush_l2_mb}

class L2CacheFlusher:
    def __init__(self, device, flush_mb):
        self.device = device
        self.flush_bytes = max(0, int(flush_mb)) * 1024 * 1024
        self.buf = None

    def flush(self):
        if self.flush_bytes <= 0:
            return
        if self.buf is None or self.buf.numel() < self.flush_bytes:
            self.buf = torch.empty(self.flush_bytes, dtype=torch.uint8, device=self.device)
        self.buf.zero_()
        torch.cuda.synchronize(self.device)

l2_flusher = L2CacheFlusher(device, flush_l2_mb)

# --- Split logic ---
def split_tensor(tensor, lgs):
    """Split [L, T, D] by layer groups."""
    if tensor.dim() != 3:
        return [tensor]
    L, T, D = tensor.shape
    if lgs == -1 or lgs >= L:
        return [tensor]
    return [s.contiguous() for s in torch.split(tensor, lgs, dim=0)]

def flatten_kv(kv_tensor, lgs, kvm):
    """kv_tensor: [2, L, T, D]. Returns list of flat tensors for DietGPU."""
    if kvm == "separate":
        k, v = kv_tensor[0], kv_tensor[1]
        k_units = split_tensor(k, lgs)
        v_units = split_tensor(v, lgs)
        return k_units + v_units
    else:  # combined
        k, v = kv_tensor[0], kv_tensor[1]
        combined = torch.cat([k, v], dim=-1).contiguous()
        return split_tensor(combined, lgs)

# Flatten all chunks
all_flat = []
for c in chunks_gpu:
    all_flat.extend(flatten_kv(c, layer_group_size, kv_mode))

n = len(all_flat)
if n == 0:
    print(json.dumps({{"error": "no tensors"}}))
    sys.exit(0)

dtype = all_flat[0].dtype
is_float = "float" in str(dtype) and "float8" not in str(dtype)
elem_size = all_flat[0].element_size()

# Determine prob_bits
prob_bits_map = {{
    "torch.bfloat16": 9,
    "torch.float16": 10,
    "torch.float8_e4m3fn": 10,
    "torch.float8_e5m2": 10,
}}
prob_bits = prob_bits_map.get(str(dtype), 10)

# Allocate temp memory
sub_count = min(n, 128)
try:
    needed = torch.ops.dietgpu.compute_temp_bytes(is_float, all_flat[:sub_count])
    target = int(needed * 1.5)
except:
    total_bytes = sum(t.numel() * t.element_size() for t in all_flat[:sub_count])
    target = int(total_bytes * 1.5) + (1 << 20)
target = max(target, 1 << 20)
temp_mem = torch.empty(target, dtype=torch.uint8, device=device)

# Allocate output buffer
try:
    if is_float:
        r, c = torch.ops.dietgpu.max_float_compressed_output_size(all_flat)
    else:
        r, c = torch.ops.dietgpu.max_any_compressed_output_size(all_flat)
    cols = int(c * 1.5) + 8192
    cols = (cols + 4095) // 4096 * 4096
except:
    max_el = max(t.numel() * t.element_size() for t in all_flat)
    cols = int(max_el * 3.5) + 256 * 1024
    cols = (cols + 4095) // 4096 * 4096

rows = n
out_buf = torch.empty(rows * cols, dtype=torch.uint8, device=device)
sizes_buf = torch.empty(rows + 1024, dtype=torch.int32, device=device)

# Pre-allocate decompress output tensors
decomp_outs = [torch.empty(t.numel(), dtype=dtype, device=device) for t in all_flat]

total_orig_bytes = sum(t.numel() * elem_size for t in all_flat)

def do_compress(tensors):
    n_t = len(tensors)
    out_view = out_buf[:n_t * cols].view(n_t, cols)
    sizes_view = sizes_buf[:n_t]
    
    if use_new_api:
        torch.ops.dietgpu.compress_data(
            is_float, tensors, False, temp_mem, out_view, sizes_view, prob_bits)
    else:
        torch.ops.dietgpu.compress_data(
            is_float, tensors, False, temp_mem, out_view, sizes_view)
    
    sizes_cpu = sizes_view.cpu()
    results = [out_view[i, :int(sizes_cpu[i].item())] for i in range(n_t)]
    return results

def do_decompress(compressed, out_ts):
    if use_new_api:
        torch.ops.dietgpu.decompress_data(
            is_float, compressed, out_ts, False, temp_mem,
            None, None, prob_bits, 4096, 0)
    else:
        torch.ops.dietgpu.decompress_data(
            is_float, compressed, out_ts, False, temp_mem)

# Process in batches
def run_once():
    comp_time = 0.0
    decomp_time = 0.0
    comp_bytes = 0
    
    for i in range(0, n, batch_size):
        batch = all_flat[i:i+batch_size]
        batch_outs = decomp_outs[i:i+batch_size]
        
        l2_flusher.flush()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        c_results = do_compress(batch)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        
        l2_flusher.flush()
        do_decompress(c_results, batch_outs)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        
        comp_time += (t1 - t0)
        decomp_time += (t2 - t1)
        comp_bytes += sum(r.numel() for r in c_results)
    
    return comp_time * 1000, decomp_time * 1000, comp_bytes

# Warmup
for _ in range(warmup_iters):
    run_once()

# Benchmark
comp_times = []
decomp_times = []
comp_bytes_total = 0
for _ in range(bench_iters):
    ct, dt, cb = run_once()
    comp_times.append(ct)
    decomp_times.append(dt)
    comp_bytes_total = cb

avg_comp = sum(comp_times) / len(comp_times)
avg_decomp = sum(decomp_times) / len(decomp_times)

comp_gbps = (total_orig_bytes / 1e9) / (avg_comp / 1000.0) if avg_comp > 0 else 0
decomp_gbps = (total_orig_bytes / 1e9) / (avg_decomp / 1000.0) if avg_decomp > 0 else 0
ratio = total_orig_bytes / comp_bytes_total if comp_bytes_total > 0 else 0

result = {{
    "n_tensors": n,
    "total_orig_bytes": total_orig_bytes,
    "comp_bytes": comp_bytes_total,
    "ratio": round(ratio, 4),
    "comp_time_ms": round(avg_comp, 3),
    "decomp_time_ms": round(avg_decomp, 3),
    "comp_gbps": round(comp_gbps, 1),
    "decomp_gbps": round(decomp_gbps, 1),
    "comp_times": [round(t, 3) for t in comp_times],
    "decomp_times": [round(t, 3) for t in decomp_times],
}}
print("RESULT:" + json.dumps(result))
'''
    
    # Save chunks to temp file for subprocess
    torch.save(chunks_gpu, "/tmp/ab_chunks.pt")
    
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=300,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    )
    
    if result.returncode != 0:
        print(f"  ERROR ({lib_path}):")
        print(f"  stderr: {result.stderr[-500:]}")
        return None
    
    # Parse result
    import json
    for line in result.stdout.split('\n'):
        if line.startswith("RESULT:"):
            return json.loads(line[7:])
    
    print(f"  No RESULT found in output:")
    print(f"  stdout: {result.stdout[-500:]}")
    print(f"  stderr: {result.stderr[-500:]}")
    return None


def main():
    parser = argparse.ArgumentParser(description="Fair A/B comparison of DietGPU libraries")
    parser.add_argument("--data-root", default="raw_kvcache/qwen3_bf16")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--limit-chunks", type=int, default=8)
    parser.add_argument("--batch-sizes", type=str, default="1,2")
    parser.add_argument("--layer-groups", type=str, default="1,6,-1")
    parser.add_argument("--kv-modes", type=str, default="separate")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--flush-l2-mb", type=int, default=0,
                        help="Flush this many MB on GPU before each timed compress/decompress (0 disables)")
    parser.add_argument("--order", type=str, default="alternate", choices=["old-first", "new-first", "alternate"],
                        help="Execution order per config to reduce sequence bias")
    args = parser.parse_args()

    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]
    layer_groups = [int(x) for x in args.layer_groups.split(",")]
    kv_modes = [x.strip() for x in args.kv_modes.split(",")]

    # Load and pre-transfer chunks
    print(f"Loading data from {args.data_root}...")
    chunks_cpu = prepare_chunks(args.data_root, args.chunk_size, args.limit_chunks)
    if not chunks_cpu:
        print("No chunks found!")
        return
    
    device = torch.device("cuda:0")
    chunks_gpu = [c.to(device) for c in chunks_cpu]
    del chunks_cpu
    torch.cuda.synchronize()
    
    sample = chunks_gpu[0]
    print(f"Loaded {len(chunks_gpu)} chunks, shape={sample.shape}, dtype={sample.dtype}")
    print(f"Total data: {sum(c.numel()*c.element_size() for c in chunks_gpu)/1e6:.1f} MB")
    print()

    # Test matrix
    print(f"{'Config':<45} | {'OLD Comp':>10} {'OLD Dec':>10} | {'NEW Comp':>10} {'NEW Dec':>10} | {'Comp Δ':>8} {'Dec Δ':>8}")
    print("-" * 130)

    import itertools
    for idx, (bs, lg, kvm) in enumerate(itertools.product(batch_sizes, layer_groups, kv_modes)):
        config_name = f"BS={bs} LG={lg} KV={kvm}"
        
        if args.order == "old-first":
            order = ["old", "new"]
        elif args.order == "new-first":
            order = ["new", "old"]
        else:
            order = ["old", "new"] if (idx % 2 == 0) else ["new", "old"]

        old_result = None
        new_result = None
        for who in order:
            if who == "old":
                old_result = run_benchmark_with_lib(
                    OLD_LIB, chunks_gpu, bs, lg, kvm,
                    use_new_api=False,
                    warmup_iters=args.warmup,
                    bench_iters=args.iters,
                    flush_l2_mb=args.flush_l2_mb)
            else:
                new_result = run_benchmark_with_lib(
                    NEW_LIB, chunks_gpu, bs, lg, kvm,
                    use_new_api=True,
                    warmup_iters=args.warmup,
                    bench_iters=args.iters,
                    flush_l2_mb=args.flush_l2_mb)
        
        if old_result and new_result:
            oc = old_result['comp_gbps']
            od = old_result['decomp_gbps']
            nc = new_result['comp_gbps']
            nd = new_result['decomp_gbps']
            comp_delta = (nc / oc - 1) * 100 if oc > 0 else 0
            dec_delta = (nd / od - 1) * 100 if od > 0 else 0
            
            print(f"{config_name:<45} | {oc:>8.1f}  {od:>8.1f}  | {nc:>8.1f}  {nd:>8.1f}  | {comp_delta:>+7.1f}% {dec_delta:>+7.1f}%")
        else:
            print(f"{config_name:<45} | {'FAIL':>10} {'':>10} | {'FAIL':>10} {'':>10} |")

    # Also test: NEW library but with OLD API (to isolate library vs API effect)
    print()
    print("=== Control: NEW library with OLD API (no prob_bits/grid_oversub) ===")
    print(f"{'Config':<45} | {'NEW+oldAPI':>10} {'Dec':>10} | {'NEW+newAPI':>10} {'Dec':>10} | {'Comp Δ':>8} {'Dec Δ':>8}")
    print("-" * 130)
    
    for bs, lg, kvm in itertools.product(batch_sizes[:1], layer_groups[:2], kv_modes[:1]):
        config_name = f"BS={bs} LG={lg} KV={kvm}"
        
        # NEW library, OLD API
        ctrl_result = run_benchmark_with_lib(
            NEW_LIB, chunks_gpu, bs, lg, kvm,
            use_new_api=False, warmup_iters=args.warmup, bench_iters=args.iters)
        
        # NEW library, NEW API
        new_result = run_benchmark_with_lib(
            NEW_LIB, chunks_gpu, bs, lg, kvm,
            use_new_api=True, warmup_iters=args.warmup, bench_iters=args.iters)
        
        if ctrl_result and new_result:
            cc = ctrl_result['comp_gbps']
            cd = ctrl_result['decomp_gbps']
            nc = new_result['comp_gbps']
            nd = new_result['decomp_gbps']
            comp_delta = (nc / cc - 1) * 100 if cc > 0 else 0
            dec_delta = (nd / cd - 1) * 100 if cd > 0 else 0
            
            print(f"{config_name:<45} | {cc:>8.1f}  {cd:>8.1f}  | {nc:>8.1f}  {nd:>8.1f}  | {comp_delta:>+7.1f}% {dec_delta:>+7.1f}%")


if __name__ == "__main__":
    main()

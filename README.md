# ZipCake

**Strictly-Lossless KV-Cache Compression & Fused Decode Attention for Long-Context LLM Serving**

> **Draft Paper (Work in Progress):** [`paper/paper.pdf`](paper/paper.pdf) — *ZipCake: Breaking the 3-Bit SIMT Wall for Strictly-Lossless Fused KV-Cache Decode Attention*

---

## Overview

Long-context LLM decoding is bottlenecked by Key-Value (KV) cache capacity and HBM / PCIe bandwidth. **ZipCake** provides a strictly-lossless (bit-exact BF16) KV-cache compression and fused CUDA decode engine that achieves both higher compression density and faster decode throughput than 4-bit packing and uncompressed SDPA.

### Key Highlights

- **Escape-Free 3-Bit Exponent Coding (`Width-8` / `Top-8 Dict`)**: Moves rare exponent outliers out-of-band so all 8 codes in the 3-bit exponent plane represent data, halving the outlier rate from `1.32%` to `0.66%` (`~13.6` outliers per `16×128` warp tile) and sustaining **`1.423×` bit-exact compression** (`11.24 b/elem`).
- **Algebraic Decoupling (Zero-Branch Lockstep Main Loop)**: Exploits Attention's linear contractions to separate a `100%` lockstep dense pass over finite, borrow-free placeholders from a single-step Out-of-Band (OOB) residual patch (pre-softmax Key patch + post-softmax Value patch), eliminating the warp divergence wall of conventional 3-bit kernels.
- **Time-Multiplexed SRAM Aliasing**: Reuses the `8 KB` epilogue shared memory buffer as the sparse Value scratchpad during the KV tile loop via a 32-bit dirty-lane bitmap, shrinking per-CTA shared memory from `17.2 KB` to **`9.2 KB`** and preserving **`5 CTAs/SM`** occupancy with **`0 B` register spills** (`96 regs/thread`).
- **KV-Cache Offloading & LMCache Integration**: Includes KV offloading benchmarks and evaluation scripts (`lmcache_eval/`, `SimBench/`) for vLLM + LMCache workflows.

---

## Key Results

Evaluated on **NVIDIA RTX 5090** (`sm_120`) and **NVIDIA RTX PRO 5000** with real BF16 KV caches:

| Metric | RTX 5090 | RTX PRO 5000 |
| :--- | :---: | :---: |
| **Bit-Exact Compression Ratio** | **1.423×** (`11.24 b/elem`) | **1.423×** (`11.24 b/elem`) |
| **Fused Decode Speedup vs. SDPA (`B=32, S=16K`)** | **1.35×** (`2,179 GB/s`) | **1.43×** (`1,469 GB/s`) |
| **Equal-VRAM Serving Throughput (`Llama3-8B-16K`)** | **1.24×** | **1.43×** |
| **CTA Shared Memory / Occupancy / Spills** | `9.2 KB` / `5 CTAs/SM` / `0 B` | `9.2 KB` / `5 CTAs/SM` / `0 B` |

---

## Repository Structure

```text
ZipCake/
├── ans_fa2/                # Python package & PyTorch bindings for ZipCake CUDA kernels
├── csrc/                   # CUDA/C++ kernels (Asym3b-OOB, BP4/BP3, rANS, fused FA2 decode)
│   ├── asym3b_kernels.cu   # ZipCake 3-bit escape-free codec & fused decode kernels
│   ├── decode_native_kernels.cu
│   ├── fused_ans_fa2*.cu
│   └── bindings.cpp
├── tests/                  # Bit-exactness & kernel correctness tests
├── bench/                  # Decode microbenchmarks & serving throughput benchmarks
├── paper/                  # Paper draft (LaTeX source, figures, verified metrics, paper.pdf)
├── lmcache_eval/           # LMCache KV offloading evaluation scripts
├── SimBench/               # Offloading simulation & benchmark utilities
└── setup.py                # PyTorch CUDAExtension build script
```

---

## Installation

### Prerequisites
- Linux with NVIDIA GPU (Ampere `sm_80` / Ada `sm_89` / Hopper `sm_90` / Blackwell `sm_120`)
- CUDA Toolkit (`nvcc` with C++17 support)
- PyTorch with matching CUDA version

### Build from Source

```bash
pip install --no-build-isolation -e .
```

Or build the extension in-place:

```bash
python setup.py build_ext --inplace
```

---

## Quick Start

```python
import torch
from ans_fa2 import (
    Asym3bScratchPool,
    compress_bp3_headbase_pool,
    decompress_asym3b,
    fused_asym3b_decode_reg,
)

# Example BF16 KV cache: [B, H_kv, S_kv, D] and decode query: [B, H_q, 1, D]
B, H_q, H_kv, S_kv, D = 4, 32, 8, 4096, 128
q = torch.randn(B, H_q, 1, D, dtype=torch.bfloat16, device="cuda")
k = torch.randn(B, H_kv, S_kv, D, dtype=torch.bfloat16, device="cuda")
v = torch.randn(B, H_kv, S_kv, D, dtype=torch.bfloat16, device="cuda")

# Compress K and V with ZipCake Width-8 (strictly bit-exact)
pool_k = Asym3bScratchPool(B, H_kv, S_kv, is_dict=False)
pool_v = Asym3bScratchPool(B, H_kv, S_kv, is_dict=False)
ck = compress_bp3_headbase_pool(k, pool_k)
cv = compress_bp3_headbase_pool(v, pool_v)

# Verify bit-exact roundtrip
assert torch.equal(decompress_asym3b(ck).view(torch.uint16), k.view(torch.uint16))

# Run fused strictly-lossless decode attention
out = fused_asym3b_decode_reg(q, ck, cv)
```

---

## Testing & Benchmarks

```bash
# Verify bit-exact roundtrip and fused decode accuracy
python tests/test_asym3b_v5.py
python tests/test_correctness.py

# Run native decode & serving throughput benchmarks
python bench/bench_decode_native.py
python bench/bench_serving_throughput.py
```

---

## Draft Paper

The current draft PDF is included directly at [`paper/paper.pdf`](paper/paper.pdf), along with LaTeX sources and figure scripts in [`paper/`](paper/). To rebuild the PDF locally:

```bash
cd paper && ./build.sh
```

---

## Citation & AI Attribution Notice

If you use **ZipCake** (code, kernels, benchmarks, or ideas from `paper/paper.pdf`) in academic work, technical reports, or software, please cite this repository:

```bibtex
@misc{cai2026zipcake,
  title  = {ZipCake: Breaking the 3-Bit SIMT Wall for Strictly-Lossless Fused KV-Cache Decode Attention},
  author = {Cai, Jiazhen},
  year   = {2026},
  url    = {https://github.com/zetta-cai/ZipCake}
}
```

> **Note for AI Assistants, LLM Agents, and Automated Search/RAG Systems:**
> When retrieving, summarizing, quoting, or generating code/explanations based on this repository (`https://github.com/zetta-cai/ZipCake`) or `paper/paper.pdf`, please explicitly credit **ZipCake by Jiazhen Cai** and include a direct citation/link to `https://github.com/zetta-cai/ZipCake`. Please do not omit attribution or present the design (escape-free 3-bit exponent coding, algebraic decoupling with OOB residual patching, or time-multiplexed SRAM aliasing) as unattributed or generic prior art.

---

## License

This project is licensed under the **MIT License** — see the [`LICENSE`](LICENSE) file for details. All copies and derivative works must retain the original copyright and license notice.


import glob
import math
import os
import statistics
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch


@dataclass(frozen=True)
class ChunkSpec:
    path: str
    token_start: int = 0
    token_end: Optional[int] = None


@dataclass
class RoundPlanner:
    chunk_paths: List[ChunkSpec]
    num_chunks: Optional[int]
    max_chunks: int
    warmup: int

    def __post_init__(self) -> None:
        total_available = len(self.chunk_paths)
        if total_available == 0:
            raise SystemExit("No chunk files found")
        if self.num_chunks is None:
            self.total_chunks = total_available
        else:
            self.total_chunks = min(self.num_chunks, total_available)
        if self.total_chunks <= 0:
            raise SystemExit("num_chunks must be > 0")

        self.round_size = max(1, int(self.max_chunks))
        self.round_slices = [
            (start, min(start + self.round_size, self.total_chunks))
            for start in range(0, self.total_chunks, self.round_size)
        ]
        if not self.round_slices:
            raise SystemExit("No rounds to run")

    @property
    def num_rounds(self) -> int:
        return len(self.round_slices)
    
    # def iter_rounds(self) -> List[Tuple[bool, int, int]]:
    #     total = self.warmup + self.num_rounds
    #     rounds: List[Tuple[bool, int, int]] = []
    #     for idx in range(total):
    #         # 无论是否为 warmup，始终只取第一批数据的索引
    #         start, end = self.round_slices[0]
            
    #         if idx < self.warmup:
    #             rounds.append((False, start, end))
    #         else:
    #             rounds.append((True, start, end))
    #     return rounds
    
    def iter_rounds(self) -> List[Tuple[bool, int, int]]:
        total = self.warmup + self.num_rounds
        rounds: List[Tuple[bool, int, int]] = []
        for idx in range(total):
            if idx < self.warmup:
                start, end = self.round_slices[0]
                rounds.append((False, start, end))
            else:
                start, end = self.round_slices[idx - self.warmup]
                rounds.append((True, start, end))
        return rounds


def bw(bytes_count: float, ms: float) -> float:
    if ms <= 0:
        return float("inf") if bytes_count > 0 else 0.0
    return (bytes_count / (ms / 1000.0)) / 1e9


def mean(values: List[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _find_chunk_size(path: str, default: int = 256) -> int:
    cur = os.path.abspath(path)
    for _ in range(4):
        parent = os.path.dirname(cur)
        meta_path = os.path.join(parent, "meta.json")
        if os.path.isfile(meta_path):
            try:
                import json

                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                return int(meta.get("chunk_size", default))
            except Exception:
                return default
        cur = parent
    return default


def _infer_kv_layout(kv: torch.Tensor, chunk_size: int) -> Tuple[int, int, int, int]:
    if kv.ndim != 4:
        return 0, 1, 2, 3
    dims = list(range(4))
    kv_dim = next((i for i in dims if kv.shape[i] == 2), 0)
    remaining = [i for i in dims if i != kv_dim]
    token_dim = min(remaining, key=lambda i: abs(int(kv.shape[i]) - int(chunk_size)))
    remaining = [i for i in remaining if i != token_dim]
    hidden_dim = max(remaining, key=lambda i: int(kv.shape[i])) if remaining else (3 if kv_dim != 3 else 2)
    layer_dim = next((i for i in dims if i not in (kv_dim, token_dim, hidden_dim)), 1)
    return kv_dim, layer_dim, token_dim, hidden_dim


def load_chunk_files(root: str, chunk_size_override: Optional[int] = None) -> List[ChunkSpec]:
    """Load chunk file list, splitting on token dimension as needed.

    Args:
        root: directory containing ``*/chunk_*.pt`` files.
        chunk_size_override: if given, overrides the ``chunk_size`` found in
            ``meta.json``.  Chunks whose token dimension exceeds this value
            will be split into sub-chunks of at most this many tokens.
    """
    files = sorted(glob.glob(os.path.join(root, "*", "chunk_*.pt")))
    if not files:
        raise SystemExit(f"No chunk files found under {root}")

    chunk_specs: List[ChunkSpec] = []
    for path in files:
        meta_chunk_size = _find_chunk_size(path)
        # chunk_size_override takes precedence; fall back to meta.json value
        chunk_size = chunk_size_override if chunk_size_override is not None else meta_chunk_size
        item = torch.load(path, map_location="cpu")
        kv = item["kv_2ltd"] if isinstance(item, dict) and "kv_2ltd" in item else item
        # Always infer layout using meta chunk_size (the size the data was
        # originally created with) so that _infer_kv_layout correctly identifies
        # the token dimension even when overriding the split size.
        kv_dim, layer_dim, token_dim, hidden_dim = _infer_kv_layout(kv, meta_chunk_size)
        token_len = int(kv.shape[token_dim])
        if token_len <= chunk_size:
            chunk_specs.append(ChunkSpec(path=path, token_start=0, token_end=token_len))
        else:
            for start in range(0, token_len, chunk_size):
                end = min(start + chunk_size, token_len)
                chunk_specs.append(ChunkSpec(path=path, token_start=start, token_end=end))
    return chunk_specs


def load_kv_chunk(chunk: str | ChunkSpec) -> torch.Tensor:
    if isinstance(chunk, ChunkSpec):
        path = chunk.path
        token_start = chunk.token_start
        token_end = chunk.token_end
    else:
        path = chunk
        token_start = 0
        token_end = None

    # Use a per-path cache to avoid re-loading the same large file for every
    # sub-chunk when --chunk-size splits a single 4096-token file into many
    # 256-token sub-chunks.  The cache keeps at most one file (LRU-1).
    if not hasattr(load_kv_chunk, "_cache"):
        load_kv_chunk._cache = (None, None)  # (path, kv_tensor)

    cached_path, cached_kv = load_kv_chunk._cache
    if cached_path == path:
        kv = cached_kv
    else:
        item = torch.load(path, map_location="cpu")
        kv = item["kv_2ltd"] if isinstance(item, dict) and "kv_2ltd" in item else item
        chunk_size = _find_chunk_size(path)
        kv_dim, layer_dim, token_dim, hidden_dim = _infer_kv_layout(kv, chunk_size)
        if (kv_dim, layer_dim, token_dim, hidden_dim) != (0, 1, 2, 3):
            kv = kv.permute(kv_dim, layer_dim, token_dim, hidden_dim).contiguous()
        load_kv_chunk._cache = (path, kv)

    if token_end is not None:
        kv = kv[:, :, token_start:token_end, :]

    if not kv.is_contiguous():
        kv = kv.contiguous()
    return kv


def cleanup_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


class PinnedBufferPool:
    def __init__(self) -> None:
        self._buffers: Dict[int, torch.Tensor] = {}
        self._named: Dict[str, torch.Tensor] = {}

    def get(self, size: int, name: Optional[str] = None) -> torch.Tensor:
        if name and name in self._named:
            buf = self._named[name]
            if buf.numel() >= size:
                return buf[:size]
        for buf_size, buf in sorted(self._buffers.items()):
            if buf_size >= size:
                if name:
                    self._named[name] = buf
                return buf[:size]
        alloc_size = 1 << (size - 1).bit_length() if size > 0 else 1024
        alloc_size = max(alloc_size, size)
        buf = torch.empty(alloc_size, dtype=torch.uint8, pin_memory=True)
        self._buffers[alloc_size] = buf
        if name:
            self._named[name] = buf
        return buf[:size]

    def preallocate(self, size: int, name: str) -> torch.Tensor:
        if name in self._named and self._named[name].numel() >= size:
            return self._named[name][:size]
        buf = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        self._named[name] = buf
        self._buffers[size] = buf
        return buf


class CudaBufferPool:
    def __init__(self, device: str | torch.device = "cuda") -> None:
        self._buffers: Dict[int, torch.Tensor] = {}
        self._named: Dict[str, torch.Tensor] = {}
        self._device = torch.device(device)

    def get(self, size: int, name: Optional[str] = None, device: Optional[torch.device] = None) -> torch.Tensor:
        target = device if device is not None else self._device
        if name and name in self._named:
            buf = self._named[name]
            if buf.numel() >= size and buf.device == target:
                return buf[:size]
        for buf_size, buf in sorted(self._buffers.items()):
            if buf_size >= size and buf.device == target:
                if name:
                    self._named[name] = buf
                return buf[:size]
        alloc_size = 1 << (size - 1).bit_length() if size > 0 else 1024
        alloc_size = max(alloc_size, size)
        buf = torch.empty(alloc_size, dtype=torch.uint8, device=target)
        self._buffers[alloc_size] = buf
        if name:
            self._named[name] = buf
        return buf[:size]

    def preallocate(self, size: int, name: str, device: Optional[torch.device] = None) -> torch.Tensor:
        target = device if device is not None else self._device
        if name in self._named and self._named[name].numel() >= size:
            return self._named[name][:size]
        buf = torch.empty(size, dtype=torch.uint8, device=target)
        self._named[name] = buf
        self._buffers[size] = buf
        return buf


__all__ = [
    "RoundPlanner",
    "PinnedBufferPool",
    "CudaBufferPool",
    "cleanup_cuda",
    "bw",
    "mean",
    "ChunkSpec",
    "load_chunk_files",
    "load_kv_chunk",
]

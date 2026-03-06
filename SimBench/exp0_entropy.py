import argparse
import csv
import glob
import os
import sys
from typing import Dict, List, Tuple

import torch


def analyze_tensor_shape(tensor: torch.Tensor, name: str = "tensor") -> None:
    shape = tensor.shape
    dtype = tensor.dtype
    print(f"\n[{name}] Shape: {shape} | Dtype: {dtype}", file=sys.stderr)

    if len(shape) == 4 and shape[0] == 2:
        print("  > Dim 0 (size=2): KV pair (Key, Value)", file=sys.stderr)
        print(f"  > Dim 1 (size={shape[1]}): Layers (L)", file=sys.stderr)
        print(f"  > Dim 2 (size={shape[2]}): Tokens (T)", file=sys.stderr)
        print(f"  > Dim 3 (size={shape[3]}): Hidden Dimension (D)", file=sys.stderr)
    elif len(shape) == 3:
        print(f"  > Dim 0 (size={shape[0]}): Unknown (Maybe Layers or Batch?)", file=sys.stderr)
        print(f"  > Dim 1 (size={shape[1]}): Unknown (Maybe Tokens?)", file=sys.stderr)
        print(f"  > Dim 2 (size={shape[2]}): Unknown (Maybe Hidden Dim?)", file=sys.stderr)
    else:
        print("  > Structure not recognized as standard [2, L, T, D]", file=sys.stderr)

def _load_kv_chunk(path: str) -> torch.Tensor:
    item = torch.load(path, map_location="cpu")
    if isinstance(item, dict) and "kv_2ltd" in item:
        kv = item["kv_2ltd"]
    else:
        kv = item
    if not kv.is_contiguous():
        kv = kv.contiguous()
    return kv


def _find_chunk_files(data_root: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(data_root, "*", "chunk_*.pt")))
    if not files:
        files = sorted(glob.glob(os.path.join(data_root, "chunk_*.pt")))
    return files


def _parse_data_roots(raw_roots: List[str]) -> List[str]:
    roots: List[str] = []
    for entry in raw_roots:
        if "," in entry:
            roots.extend([x.strip() for x in entry.split(",") if x.strip()])
        else:
            roots.append(entry)
    return roots


def estimate_entropy(tensor: torch.Tensor, bins: int = 1000) -> float:
    if tensor.element_size() == 1:
        t_uint8 = tensor.reshape(-1).view(torch.uint8)
        counts = torch.bincount(t_uint8.long(), minlength=256)
        probs = counts.float() / counts.sum()
        probs = probs[probs > 0]
        entropy = -torch.sum(probs * torch.log2(probs))
        return entropy.item()
    if tensor.element_size() == 2:
        t_int = tensor.reshape(-1).view(torch.uint16).float()
        counts = torch.bincount(t_int.long(), minlength=65536)
        probs = counts.float() / counts.sum()
        probs = probs[probs > 0]
        entropy = -torch.sum(probs * torch.log2(probs))
        return entropy.item()

    t = tensor.float().view(-1)
    hist = torch.histc(t, bins=bins, min=t.min(), max=t.max())
    probs = hist / hist.sum()
    probs = probs[probs > 0]
    entropy = -torch.sum(probs * torch.log2(probs))
    return entropy.item()


def analyze_segment(kv_slice: torch.Tensor) -> Tuple[float, float, int, int]:
    if kv_slice.ndim != 4 or kv_slice.shape[0] != 2:
        raise ValueError(f"Unexpected KV shape {kv_slice.shape} (expected [2, L, T, D])")

    _, layers, tokens, _ = kv_slice.shape
    k_cache = kv_slice[0]
    v_cache = kv_slice[1]

    combined = torch.cat([k_cache, v_cache], dim=2).contiguous()
    combined_entropy = estimate_entropy(combined)

    per_layer_entropy_sum = 0.0
    per_layer_count = 0
    for layer_idx in range(layers):
        k_layer = k_cache[layer_idx].contiguous()
        v_layer = v_cache[layer_idx].contiguous()
        per_layer_entropy_sum += estimate_entropy(k_layer)
        per_layer_entropy_sum += estimate_entropy(v_layer)
        per_layer_count += 2

    per_layer_avg = per_layer_entropy_sum / per_layer_count if per_layer_count else 0.0
    chunk_bytes = kv_slice.numel() * kv_slice.element_size()
    return combined_entropy, per_layer_avg, layers, tokens, chunk_bytes


def summarize_bits(bit_width_counts: Dict[int, int]) -> str:
    if not bit_width_counts:
        return "unknown"
    parts = [f"{bits}-bit x{count}" for bits, count in sorted(bit_width_counts.items())]
    return ", ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="exp0: compare entropy (per-layer+KV separate) vs (all combined)"
    )
    parser.add_argument(
        "--data-roots",
        nargs="+",
        required=True,
        help="One or more data roots (space-separated or comma-separated)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=256,
        help="Token count used per chunk (default: 256)",
    )
    parser.add_argument(
        "--limit-chunks",
        type=int,
        default=1,
        help="Number of chunks to analyze per data root",
    )
    args = parser.parse_args()

    data_roots = _parse_data_roots(args.data_roots)
    if not data_roots:
        print("No valid data roots provided", file=sys.stderr)
        return

    rows: List[List[str]] = []

    for data_root in data_roots:
        files = _find_chunk_files(data_root)
        if not files:
            print(f"No chunk files found in {data_root}", file=sys.stderr)
            continue

        files = files[: args.limit_chunks]
        combined_entropy_sum = 0.0
        combined_count = 0
        per_layer_entropy_sum = 0.0
        per_layer_count = 0
        bit_width_counts: Dict[int, int] = {}
        total_layers = 0
        total_tokens = 0
        total_chunk_bytes = 0

        printed_shape = False
        for fpath in files:
            try:
                kv_chunk = _load_kv_chunk(fpath)
            except Exception as exc:
                print(f"Failed to load {fpath}: {exc}")
                continue

            if not printed_shape:
                analyze_tensor_shape(kv_chunk, f"Sample chunk from {os.path.basename(data_root)}")
                printed_shape = True

            if kv_chunk.ndim != 4 or kv_chunk.shape[0] != 2:
                print(f"Skipping {fpath}: unexpected shape {kv_chunk.shape}", file=sys.stderr)
                continue

            if args.chunk_size <= 0:
                print(f"Skipping {fpath}: invalid chunk_size {args.chunk_size}", file=sys.stderr)
                continue

            _, layers, tokens, _ = kv_chunk.shape
            full_segments = tokens // args.chunk_size
            if full_segments == 0:
                print(
                    f"Skipping {fpath}: tokens={tokens} < chunk_size={args.chunk_size}",
                    file=sys.stderr,
                )
                continue

            bit_width = kv_chunk.element_size() * 8

            for seg_idx in range(full_segments):
                if combined_count >= args.limit_chunks:
                    break
                start = seg_idx * args.chunk_size
                end = start + args.chunk_size
                kv_slice = kv_chunk[:, :, start:end, :].contiguous()
                try:
                    combined_entropy, per_layer_avg, seg_layers, seg_tokens, chunk_bytes = analyze_segment(
                        kv_slice
                    )
                except Exception as exc:
                    print(f"Skipping {fpath} segment {seg_idx}: {exc}", file=sys.stderr)
                    continue

                combined_entropy_sum += combined_entropy
                combined_count += 1
                per_layer_entropy_sum += per_layer_avg
                per_layer_count += 1
                total_layers += seg_layers
                total_tokens += seg_tokens
                total_chunk_bytes += chunk_bytes
                bit_width_counts[bit_width] = bit_width_counts.get(bit_width, 0) + 1

            if combined_count >= args.limit_chunks:
                break

        if combined_count == 0:
            print(f"No valid chunks analyzed for {data_root}", file=sys.stderr)
            continue

        combined_avg = combined_entropy_sum / combined_count
        per_layer_avg = per_layer_entropy_sum / per_layer_count
        diff = per_layer_avg - combined_avg

        avg_layers = total_layers / combined_count if combined_count else 0
        avg_tokens = total_tokens / combined_count if combined_count else 0
        avg_chunk_bytes = total_chunk_bytes / combined_count if combined_count else 0

        rows.append(
            [
                data_root,
                str(combined_count),
                summarize_bits(bit_width_counts),
                f"{avg_layers:.2f}",
                f"{avg_tokens:.2f}",
                f"{avg_chunk_bytes:.0f}",
                f"{combined_avg:.6f}",
                f"{per_layer_avg:.6f}",
                f"{diff:.6f}",
            ]
        )

    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "data_root",
            "chunks_analyzed",
            "precision",
            "avg_layers",
            "avg_tokens",
            "avg_chunk_bytes",
            "combined_entropy",
            "per_layer_kv_separate_entropy",
            "diff_per_layer_minus_combined",
        ]
    )
    for row in rows:
        writer.writerow(row)


if __name__ == "__main__":
    main()

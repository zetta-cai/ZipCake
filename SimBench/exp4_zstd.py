import os
import sys
import torch
import zstandard as zstd
from pathlib import Path
from typing import Dict, Tuple, Optional
import math

# ======================== Core Configuration ========================
RAW_DATA_DIR = "/home/jzcai/CompressTransformer/SimBench/raw_kvcache/llama2_fp8_e5m2/"
SAMPLE_FILE = "048e82b64b5651b74d452db7151c2110a718128dfd12a774/chunk_000000_004096.pt"
SAMPLE_TOKENS = 256
TEMP_DIR = Path("./temp_compress_test")

# ======================== Utility Functions ========================
def init_temp_dir():
    """Initialize temporary directory for raw and compressed files."""
    TEMP_DIR.mkdir(exist_ok=True)
    print(f"Temporary directory initialized: {TEMP_DIR.absolute()}")

def find_fp8_tensor(data) -> torch.Tensor:
    """
    Recursively find the FP8 tensor inside the loaded data (handles dict/list nesting).
    """
    if isinstance(data, torch.Tensor):
        if "float8" in str(data.dtype):
            return data
        else:
            raise ValueError(f"Found tensor but not FP8 type, dtype: {data.dtype}")
    elif isinstance(data, dict):
        for key, value in data.items():
            try:
                tensor = find_fp8_tensor(value)
                if tensor is not None:
                    print(f"Found FP8 tensor from dict key '{key}'")
                    return tensor
            except:
                continue
        raise ValueError("No FP8 tensor found in dict")
    elif isinstance(data, (list, tuple)):
        for idx, item in enumerate(data):
            try:
                tensor = find_fp8_tensor(item)
                if tensor is not None:
                    print(f"Found FP8 tensor from list index '{idx}'")
                    return tensor
            except:
                continue
        raise ValueError("No FP8 tensor found in list/tuple")
    else:
        raise ValueError(f"Unsupported data type: {type(data)}. Check .pt file format.")

def load_and_sample_fp8_data(file_path: str) -> Tuple[Path, bytes]:
    """
    Load the .pt file, sample the first SAMPLE_TOKENS tokens, and return raw binary data.
    """
    print(f"\nLoading data file: {file_path}")
    data = torch.load(file_path, map_location="cpu")
    tensor = find_fp8_tensor(data)
    print(f"Original tensor shape: {tensor.shape} | dtype: {tensor.dtype}")

    if len(tensor.shape) != 4:
        raise ValueError(f"Tensor dimension not 4, got {len(tensor.shape)}")
    if tensor.shape[2] < SAMPLE_TOKENS:
        raise ValueError(f"Token dimension too small (need >= {SAMPLE_TOKENS}), got {tensor.shape[2]}")

    sampled_tensor = tensor[:, :, :SAMPLE_TOKENS, :].contiguous()
    print(f"Sampled tensor shape: {sampled_tensor.shape}")

    # Extract raw bytes
    try:
        sampled_uint8 = sampled_tensor.view(torch.uint8)
        binary_data = sampled_uint8.cpu().numpy().tobytes()
    except Exception as e:
        print(f"View conversion failed, using fallback: {e}")
        binary_data = bytes(sampled_tensor.cpu().flatten().tolist())

    print(f"Sampled binary data size: {len(binary_data) / 1024 / 1024:.2f} MB")

    raw_bin_path = TEMP_DIR / "fp8_256tokens.raw"
    with open(raw_bin_path, "wb") as f:
        f.write(binary_data)

    return raw_bin_path, binary_data

def zstd_compress_with_params(
    raw_data: bytes,
    output_file: Path,
    block_size: Optional[int] = None,
    window_size: Optional[int] = None
) -> Tuple[float, float, float]:
    """
    Compress raw_data using zstandard.
    If block_size is provided, manually split data into blocks and compress each block separately,
    then concatenate the compressed blocks. This simulates zstd's block size control.
    window_size controls the LZ77 window (in bytes); set to 0 to disable LZ77 (if supported).
    Returns: raw_size(MB), compressed_size(MB), compression_factor (raw/comp, higher is better)
    """
    # Build compression parameters (only window_log is used)
    kwargs = {}
    if window_size is not None:
        if window_size == 0:
            kwargs['window_log'] = 0
            kwargs['chain_log'] = 0
            kwargs['hash_log'] = 0
        else:
            window_log = math.floor(math.log2(window_size))
            kwargs['window_log'] = window_log

    params = zstd.ZstdCompressionParameters(**kwargs)
    compressor = zstd.ZstdCompressor(compression_params=params)

    if block_size is None:
        # Whole-file compression
        compressed_data = compressor.compress(raw_data)
    else:
        # Manual block compression
        blocks = []
        total_compressed = 0
        for i in range(0, len(raw_data), block_size):
            chunk = raw_data[i:i+block_size]
            compressed_chunk = compressor.compress(chunk)
            blocks.append(compressed_chunk)
            total_compressed += len(compressed_chunk)
        compressed_data = b''.join(blocks)

    # Write to output file
    with open(output_file, "wb") as f:
        f.write(compressed_data)

    raw_size = len(raw_data) / 1024 / 1024
    comp_size = len(compressed_data) / 1024 / 1024
    compression_factor = raw_size / comp_size   # higher is better

    # Print parameters
    block_desc = f"{block_size/1024:.0f}K" if block_size else "default"
    window_desc = (
        f"{window_size/1024:.0f}K" if window_size and window_size > 0
        else ("disabled" if window_size == 0 else "default")
    )
    print(f"Compression parameters -> Block: {block_desc} | Window: {window_desc}")
    print(f"Raw size: {raw_size:.4f} MB")
    print(f"Compressed size: {comp_size:.4f} MB")
    print(f"Compression factor: {compression_factor:.2f}x")

    return raw_size, comp_size, compression_factor

def run_all_experiments(raw_data: bytes):
    """Run all comparison experiments using zstd with manual block splitting."""
    K = 1024
    MB = 1024 * K

    experiments = {
        # Experiment 1: Vary window size, fixed block size (64K)
        "Exp1 - Window 1K": {
            "block_size": 64 * K,
            "window_size": 1 * K,
            "output": TEMP_DIR / "comp1.zst"
        },
        "Exp1 - Window 1MB": {
            "block_size": 64 * K,
            "window_size": 1 * MB,
            "output": TEMP_DIR / "comp2.zst"
        },
        "Exp1 - Window 128MB": {
            "block_size": 64 * K,
            "window_size": 128 * MB,
            "output": TEMP_DIR / "comp3.zst"
        },

        # Experiment 2: Vary block size, fixed window (4MB)
        "Exp2 - Block 4K": {
            "block_size": 4 * K,
            "window_size": 4 * MB,
            "output": TEMP_DIR / "comp4.zst"
        },
        "Exp2 - Block 32K": {
            "block_size": 32 * K,
            "window_size": 4 * MB,
            "output": TEMP_DIR / "comp5.zst"
        },
        "Exp2 - Block 256K": {
            "block_size": 256 * K,
            "window_size": 4 * MB,
            "output": TEMP_DIR / "comp6.zst"
        },
    }

    results = {}
    print("\n" + "=" * 80)
    print("Starting all comparison experiments (zstandard with manual block splitting)")
    print("=" * 80)

    for exp_name, config in experiments.items():
        print(f"\n{'=' * 40} {exp_name} {'=' * 40}")
        raw_size, comp_size, factor = zstd_compress_with_params(
            raw_data=raw_data,
            output_file=config["output"],
            block_size=config["block_size"],
            window_size=config["window_size"]
        )
        results[exp_name] = {
            "raw_size": raw_size,
            "comp_size": comp_size,
            "factor": factor
        }

    # Summary table
    print("\n" + "=" * 80)
    print("Experiment Summary (higher compression factor is better)")
    print("=" * 80)
    print(f"{'Experiment':<30} | {'Raw (MB)':<12} | {'Comp (MB)':<12} | {'Factor (x)':<8}")
    print("-" * 80)
    for exp_name, res in results.items():
        print(f"{exp_name:<30} | {res['raw_size']:<12.4f} | {res['comp_size']:<12.4f} | {res['factor']:<8.2f}")

    # Simple conclusions
    print("\n" + "=" * 80)
    print("Preliminary conclusions")
    print("=" * 80)

    # Window effect: larger window should increase factor
    f_small = results["Exp1 - Window 1K"]["factor"]
    f_large = results["Exp1 - Window 128MB"]["factor"]
    window_improvement = (f_large - f_small) / f_small * 100
    if window_improvement > 5:
        print(f"✅ Increasing window improves factor by {window_improvement:.2f}% → LZ77 (repetition) is significant.")
    else:
        print(f"❌ Increasing window only improves factor by {window_improvement:.2f}% → repetition not important.")

    # Block size effect
    f_block_small = results["Exp2 - Block 4K"]["factor"]
    f_block_large = results["Exp2 - Block 256K"]["factor"]
    block_impact = abs(f_block_large - f_block_small) / f_block_small * 100
    if block_impact < 2:
        print(f"✅ Block size changes affect factor by only {block_impact:.2f}% → block size not a major factor.")
    else:
        print(f"❌ Block size changes affect factor by {block_impact:.2f}% → block size contributes.")

def main():
    # Check if zstandard is available
    try:
        import zstandard
        print(f"Using zstandard version: {zstandard.__version__}")
    except ImportError:
        print("zstandard library not installed. Please install: pip install zstandard")
        sys.exit(1)

    init_temp_dir()
    full_data_path = Path(RAW_DATA_DIR) / SAMPLE_FILE
    if not full_data_path.exists():
        print(f"Data file not found: {full_data_path}")
        sys.exit(1)

    try:
        raw_bin_file, raw_data = load_and_sample_fp8_data(str(full_data_path))
    except Exception as e:
        print(f"Failed to load/sample data: {str(e)}")
        sys.exit(1)

    run_all_experiments(raw_data)

    print(f"\nTest completed. Temporary files are in: {TEMP_DIR.absolute()}")
    print("To clean up, run: rm -rf", TEMP_DIR.absolute())

if __name__ == "__main__":
    main()
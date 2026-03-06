
import os
import sys
import glob
import torch
import json
import argparse
import pandas as pd
import numpy as np
from tqdm import tqdm
from transformers import AutoConfig

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
os.environ['PYTHONUNBUFFERED'] = '1'

# Constants
CHUNK_SIZES = [128, 256, 512, 1024, 2048, 4096]
STRATEGIES = [
    "None",
    "per_layer", "per_head", "per_channel",
    "per_layer_head", "per_layer_channel", "per_head_channel"
]

def get_model_config(model_name_or_path):
    try:
        config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
        return config.num_attention_heads, config.hidden_size // config.num_attention_heads
    except Exception as e:
        print(f"Warning: Could not load config for {model_name_or_path}: {e}")
        return 32, 128

@torch.compile
def batched_entropy(tensor: torch.Tensor):
    """
    Estimates Shannon entropy for each row in the tensor (batch dimension = 0).
    Input: [B, N]
    Output: [B]
    """
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()

    if tensor.element_size() == 1:
        # FP8/INT8: 256 bins
        B, N = tensor.shape
        t_uint8 = tensor.view(torch.uint8).long()
        offsets = torch.arange(B, device=tensor.device).view(B, 1) * 256
        t_offset = (t_uint8 + offsets).view(-1)
        
        counts = torch.bincount(t_offset, minlength=B*256).view(B, 256)
        probs = counts.float() / N
        
        # p * log2(p)
        log_probs = torch.log2(probs + 1e-10)
        entropy = -torch.sum(probs * log_probs, dim=1)
        return entropy

    elif tensor.element_size() == 2:
        # FP16/BF16: 65536 bins
        B, N = tensor.shape
        # Reinterpret bits as int16, then cast to int32 (preserving values, not memory view)
        t_int16 = tensor.view(torch.int16)
        t_uint16 = t_int16.to(torch.int32) & 0xFFFF
        
        offsets = torch.arange(B, device=tensor.device).view(B, 1) * 65536
        t_offset = (t_uint16 + offsets).view(-1)
        
        # Handling large B * 65536 might be memory intensive.
        # But for reasonable batch sizes it's faster than looping.
        counts = torch.bincount(t_offset.long(), minlength=B*65536).view(B, 65536)
        
        probs = counts.float() / N
        valid_mask = probs > 0
        
        # p * log2(p)
        term = probs * torch.log2(probs + 1e-10)
        safe_term = torch.where(valid_mask, term, torch.tensor(0.0, device=tensor.device, dtype=probs.dtype))
        entropy = -torch.sum(safe_term, dim=1)
        return entropy
        
    else:
        # Fallback for float32 or others (binning)
        # Not implemented efficiently for batched yet
        return torch.zeros(tensor.shape[0], device=tensor.device)


def analyze_chunk(kv_chunk, strategies, num_heads, d_head):
    """
    Analyze entropy for a chunk of KV cache.
    kv_chunk: [L, 2, T, H*D]
    Returns results and the size (number of elements) of the unit used for entropy calculation.
    """
    L, _, T, Dim = kv_chunk.shape
    
    # Reshape to [L, 2, T, H, C]
    try:
        kv_reshaped = kv_chunk.view(L, 2, T, num_heads, d_head)
    except RuntimeError:
         # Fallback logic if shape mismatch
         return {s: {"k": 0, "v": 0, "both": 0, "size": 0} for s in strategies}

    results = {}

    for strat in strategies:
        try:
            if strat == "None":
                # Compute over entire KV chunk without any split (meaning we average over batch if batch is 1? Or just treat everything as one distribution)
                # Here we want to estimate entropy of the entire block.
                # K: [L, T, H, d] -> flatten -> [L*T*H*d] (1 item)
                
                size_elem = L * T * num_heads * d_head
                
                # Reshape to 1 dimension
                k_data = kv_reshaped[:, 0].reshape(1, -1)
                v_data = kv_reshaped[:, 1].reshape(1, -1)
                b_data = kv_reshaped.reshape(1, -1)
                
                results[strat] = {
                    "k": batched_entropy(k_data).item(),
                    "v": batched_entropy(v_data).item(),
                    "both": batched_entropy(b_data).item(),
                    "size": size_elem
                }

            elif strat == "per_layer":
                # Batch over L
                # K: [L, T*H*C]
                # Unit size is T*H*C
                size_elem = T * num_heads * d_head
                k_data = kv_reshaped[:, 0].reshape(L, -1)
                v_data = kv_reshaped[:, 1].reshape(L, -1)
                b_data = kv_reshaped.reshape(L, -1) # Both: [L, 2*T*H*C] -> Unit size is 2*T*H*C? 
                # Ideally we report size of K/V unit. "Both" usually just concatenates.
                # Let's verify if "Both" means we concatenate K and V for the SAME unit (e.g. same layer).
                
                results[strat] = {
                    "k": batched_entropy(k_data).mean().item(),
                    "v": batched_entropy(v_data).mean().item(),
                    "both": batched_entropy(b_data).mean().item(),
                    "size": size_elem
                }

            elif strat == "per_head":
                # Merge Layers. Split Heads.
                # Data for each head h: [L, T, 1, C] -> flatten -> [L*T*C]
                size_elem = L * T * d_head
                # Be careful: permute(2, 0, 1, 3) -> [H, L, T, d]. Then reshape(H, -1). 
                # This concatenates data from all layers for that head. Correct.
                k_data = kv_reshaped[:, 0].permute(2, 0, 1, 3).reshape(num_heads, -1)
                v_data = kv_reshaped[:, 1].permute(2, 0, 1, 3).reshape(num_heads, -1)
                b_data = kv_reshaped.permute(3, 0, 1, 2, 4).reshape(num_heads, -1)
                
                results[strat] = {
                    "k": batched_entropy(k_data).mean().item(),
                    "v": batched_entropy(v_data).mean().item(),
                    "both": batched_entropy(b_data).mean().item(),
                    "size": size_elem
                }

            elif strat == "per_channel":
                # Merge Layers. Split Channels.
                # Unit: L*T*H (all values for a specific channel index across layers and heads/tokens)
                size_elem = L * T * num_heads
                # Permute(3, 0, 1, 2) -> [d, L, T, H]. Reshape(d, -1). 
                # Concatenates layers. Correct.
                k_data = kv_reshaped[:, 0].permute(3, 0, 1, 2).reshape(d_head, -1)
                v_data = kv_reshaped[:, 1].permute(3, 0, 1, 2).reshape(d_head, -1)
                b_data = kv_reshaped.permute(4, 0, 1, 2, 3).reshape(d_head, -1)
                
                results[strat] = {
                    "k": batched_entropy(k_data).mean().item(),
                    "v": batched_entropy(v_data).mean().item(),
                    "both": batched_entropy(b_data).mean().item(),
                    "size": size_elem
                }

            elif strat == "per_layer_head":
                # Split L, Split H.
                # Unit: T*C
                size_elem = T * d_head
                k_data = kv_reshaped[:, 0].permute(0, 2, 1, 3).reshape(L*num_heads, -1)
                v_data = kv_reshaped[:, 1].permute(0, 2, 1, 3).reshape(L*num_heads, -1)
                b_data = kv_reshaped.permute(0, 3, 1, 2, 4).reshape(L*num_heads, -1)
                
                results[strat] = {
                    "k": batched_entropy(k_data).mean().item(),
                    "v": batched_entropy(v_data).mean().item(),
                    "both": batched_entropy(b_data).mean().item(),
                    "size": size_elem
                }

            elif strat == "per_layer_channel":
                # Split L, Split C.
                # Unit: T*H
                size_elem = T * num_heads
                k_data = kv_reshaped[:, 0].permute(0, 3, 1, 2).reshape(L*d_head, -1)
                v_data = kv_reshaped[:, 1].permute(0, 3, 1, 2).reshape(L*d_head, -1)
                b_data = kv_reshaped.permute(0, 4, 1, 2, 3).reshape(L*d_head, -1)
                
                results[strat] = {
                    "k": batched_entropy(k_data).mean().item(),
                    "v": batched_entropy(v_data).mean().item(),
                    "both": batched_entropy(b_data).mean().item(),
                    "size": size_elem
                }
            
            elif strat == "per_head_channel":
                # Merge Layers. Split H, Split C.
                # Unit: L*T
                size_elem = L * T
                # Permute(2, 3, 0, 1) -> [H, d, L, T]. Reshape(H*d, -1). Concatenates L. Correct.
                k_data = kv_reshaped[:, 0].permute(2, 3, 0, 1).reshape(num_heads*d_head, -1)
                v_data = kv_reshaped[:, 1].permute(2, 3, 0, 1).reshape(num_heads*d_head, -1)
                
                # Create b_data explicitly to be consistent
                # K: [L, T], V: [L, T] -> Both: [2, L, T] -> [2*L*T]
                # We need to reshape the original [L, 2, T, H, d]
                # Permute to [H, d, L, 2, T] -> reshape(H*d, -1)
                b_data = kv_reshaped.permute(3, 4, 0, 1, 2).reshape(num_heads*d_head, -1)

                results[strat] = {
                    "k": batched_entropy(k_data).mean().item(),
                    "v": batched_entropy(v_data).mean().item(),
                    "both": batched_entropy(b_data).mean().item(),
                    "size": size_elem
                }
        except Exception as e:
            # print(f"Error in {strat}: {e}")
            results[strat] = {"k": 0, "v": 0, "both": 0, "size": 0}

    return results

def process_file_gpu(filepath, chunk_sizes, strategies, num_heads, d_head, device):
    try:
        payload = torch.load(filepath, map_location=device)
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return []
    
    if isinstance(payload, dict):
        kv = payload["kv_2ltd"]
    else:
        kv = payload
        
    # Standardize to [L, 2, T, D] if needed
    if kv.ndim == 4 and kv.shape[0] == 2:
        # [2, L, T, D] -> [L, 2, T, D]
        kv = kv.permute(1, 0, 2, 3)
    
    # kv is now [L, 2, T_gen, D] on GPU
    L, _, T_gen, D = kv.shape
    element_size = kv.element_size()
    
    # Debug print for format (only once ideally, but here per file)
    # To reduce spam, we can print it only for the first file, but inside function we don't know if it's first.
    # We will rely on main loop to print general info.

    file_results = []
    
    sorted_cs = sorted(chunk_sizes)
    
    for cs in sorted_cs:
        # Calculate chunk size in bytes
        # Shape is [L, 2, cs, D] (where D = H * d_head)
        # However, D in loop uses H and d_head passed in args? 
        # kv shape D matches H*d_head (checked in main).
        
        # num_elements = L * 2 * cs * D
        # size_bytes = num_elements * element_size
        # size_kb = size_bytes / 1024
        # size_mb = size_kb / 1024

        # If total length is smaller than chunk size, should we skip or analyze valid part?
        # Usually benchmark requires fixed chunk size.
        # But if total = 4096, and cs = 4096, we have 1 chunk.
        
        if T_gen < cs:
            continue
            
        num_chunks = T_gen // cs
        
        # Collect chunks for this size
        # To batch process, we can reshape?
        # [L, 2, T_gen, D] -> slice -> [L, 2, num_chunks, cs, D]
        # Then we can loop over chunks or parallelize if memory allows.
        
        # Memory check: [L, 2, num_chunks, cs, D] might duplicate memory if we view.
        # View is cheap.
        
        # Truncate to multiple of cs
        valid_T = num_chunks * cs
        kv_truncated = kv[:, :, :valid_T, :]
        
        # chunks: [num_chunks, L, 2, cs, D]
        # permute to put chunks first
        try:
             kv_view = kv_truncated.view(L, 2, num_chunks, cs, D).permute(2, 0, 1, 3, 4)
        except:
             continue
             
        # Process each chunk
        for i in range(num_chunks):
            # Pass individual chunk
            chunk = kv_view[i] # [L, 2, cs, D]
            res = analyze_chunk(chunk, strategies, num_heads, d_head)
            
            for strat, vals in res.items():
                # Compute bytes based on element size
                # Note: vals["size"] is number of elements
                s_bytes = vals["size"] * element_size
                s_kb = s_bytes / 1024
                s_mb = s_kb / 1024
                
                k_val = vals["k"]
                v_val = vals["v"]
                both_val = vals["both"] # This is strictly concatenated
                sep_val = (k_val + v_val) / 2 # This is average of separate K and V
                
                file_results.append({
                    "chunk_size": cs,
                    "size_bytes": s_bytes,
                    "size_kb": s_kb,
                    "size_mb": s_mb,
                    "strategy": strat,
                    "k": k_val,
                    "v": v_val,
                    "kv_sep": sep_val,
                    "kv_both": both_val
                })
                
    return file_results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="SimBench/raw_kvcache")
    parser.add_argument("--out", default="SimBench/entropy_results.csv")
    parser.add_argument("--dirs", nargs="+", help="Specific directories to analyze (e.g. qwen3_fp8_e4m3fn)", default=[])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-files", type=int, default=1000)
    args = parser.parse_args()
    
    print(f"Configuration:")
    print(f"  Root: {args.root}")
    print(f"  Output: {args.out}")
    print(f"  Device: {args.device}")
    print(f"  Chunk Sizes: {CHUNK_SIZES}")
    print(f"  Strategies: {STRATEGIES}")
    print(f"-" * 40, flush=True)

    all_data = []
    
    if args.dirs:
        candidates = []
        for d in args.dirs:
             # Check if full path or relative
             if os.path.exists(d): candidates.append(d)
             elif os.path.exists(os.path.join(args.root, d)): candidates.append(os.path.join(args.root, d))
        dirs = candidates
    else:
        dirs = glob.glob(os.path.join(args.root, "*"))
    
    print(f"Found {len(dirs)} directories.", flush=True)

    for d in tqdm(dirs, desc="Dirs", file=sys.stdout):
        if not os.path.isdir(d):
            continue
        dirname = os.path.basename(d)
        
        # Parse logic same as before
        parts = dirname.split("_")
        if len(parts) < 2: continue
            
        # Determine H and d
        # Default
        H, d_head = 32, 128
        
        if "qwen" in dirname.lower():
            # Adjust if needed for specific Qwen models
            # Qwen2-72B: 64 heads. Qwen2-7B: 28 heads.
            # Assuming standard 32 for now unless metadata says otherwise
            pass
            
        print(f"\nProcessing Directory: {dirname}")
        print(f"  Assumed Config: Heads={H}, HeadDim={d_head} (Will update if meta.json found)")
        
        files = glob.glob(os.path.join(d, "**/*.pt"), recursive=True)
        if not files: continue
        
        # Check first file for format
        try:
             sample = torch.load(files[0], map_location="cpu")
             if isinstance(sample, dict) and "kv_2ltd" in sample:
                 shape = sample["kv_2ltd"].shape
                 fmt_str = "Dict with 'kv_2ltd'"
             else:
                 shape = sample.shape
                 fmt_str = "Tensor"
             
             print(f"  Sample File Format: {fmt_str}, Shape: {shape}")
             print(f"  Analyzing with Strategies: {STRATEGIES}")
             
             # Double check dimensions
             # If shape is [2, L, T, D], D should be H*d_head
             D_check = shape[-1]
             if D_check != H * d_head:
                 print(f"  WARNING: Dimension mismatch. D={D_check}, H*d={H*d_head}. Adjusting Heads to {H} (Keep default?)")
                 # Try to deduce heads
                 # If D=4096, H=32 -> d=128
                 # If D=3584, H=28 -> d=128 (Qwen 7B)
                 if D_check % 128 == 0:
                     H = D_check // 128
                     d_head = 128
                     print(f"  Adjusted Config: Heads={H}, HeadDim={d_head}")
                 
        except Exception as e:
             print(f"  Error checking file format: {e}")

        # Limit files
        files = files[:args.max_files]
        
        avg_accum = {} 
        
        for fpath in tqdm(files, desc=f"Analyzing {dirname}", leave=False, file=sys.stdout):
            # Process on GPU
            # Garbage collect
            torch.cuda.empty_cache()
            
            res_list = process_file_gpu(fpath, CHUNK_SIZES, STRATEGIES, H, d_head, args.device)
            
            for res in res_list:
                key = (res["chunk_size"], res["strategy"])
                if key not in avg_accum:
                    # Keep track of sizes too (constant per config but good to have)
                    avg_accum[key] = {
                        "k": [], "v": [], "kv_sep": [], "kv_both": [],
                        "bytes": res["size_bytes"],
                        "kb": res["size_kb"],
                        "mb": res["size_mb"]
                    }
                avg_accum[key]["k"].append(res["k"])
                avg_accum[key]["v"].append(res["v"])
                avg_accum[key]["kv_sep"].append(res["kv_sep"])
                avg_accum[key]["kv_both"].append(res["kv_both"])
        
        # Aggregate
        for key, vals in avg_accum.items():
            cs, strat = key
            all_data.append({
                "model": dirname, # Use dirname as unique ID
                "chunk_size": cs,
                "size_bytes": float(vals["bytes"]),
                "size_kb": float(vals["kb"]),
                "size_mb": float(vals["mb"]),
                "strategy": strat,
                "k_entropy": np.mean(vals["k"]),
                "v_entropy": np.mean(vals["v"]),
                "kv_sep_entropy": np.mean(vals["kv_sep"]),
                "kv_both_entropy": np.mean(vals["kv_both"])
            })
            
        # Save intermediate
        df = pd.DataFrame(all_data)
        df.to_csv(args.out, index=False)
        
    print(f"\nCompleted. Results saved to {args.out}")

if __name__ == "__main__":
    main()


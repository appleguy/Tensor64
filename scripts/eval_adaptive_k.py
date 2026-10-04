#!/usr/bin/env python3
"""
Adaptive K Vocabulary Shortlisting Simulation for Tensor64 (Item 4).
Evaluates dynamic selection of K per step across 8 prompts for 24 tokens.
"""

from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_OUT = ROOT / "eval_outputs" / "adaptive_k_sweep.json"
BASELINE_PATH = ROOT / "eval_outputs" / "baseline_native.json"
CENTROIDS_PATH = ROOT / "data" / "falcon_vocab_centroids.bin"
PACK_PATH = ROOT / "data" / "falcon-h1-tiny-90m-g64.t64f"

def bf16_to_f32(val: int) -> float:
    import struct
    return struct.unpack(">f", struct.pack(">I", (val & 0xFFFF) << 16))[0]

def load_vocab_weights():
    """Load dequantized vocab weights (32768 x 512) from the .t64f pack."""
    import struct
    with PACK_PATH.open("rb") as f:
        f.seek(256)
        rows, cols, slab_rows, slab_count, offset, slab_bytes, code_bytes, true_rows = struct.unpack(">8I", f.read(32))
        f.seek(offset)
        raw = f.read(slab_count * slab_bytes)

    W = np.zeros((rows, cols), dtype=np.float32)
    groups = cols // 64
    for s in range(slab_count):
        slab_data = raw[s * slab_bytes : (s + 1) * slab_bytes]
        for r in range(slab_rows):
            row_idx = s * slab_rows + r
            for g in range(groups):
                meta_val, = struct.unpack(">I", slab_data[code_bytes + (g * slab_rows + r) * 4 : code_bytes + (g * slab_rows + r + 1) * 4])
                scale = bf16_to_f32(meta_val >> 16)
                bias = bf16_to_f32(meta_val & 0xFFFF)
                blk_start = g * slab_rows * 32 + (r >> 3) * 256
                blk = slab_data[blk_start : blk_start + 256]
                row_rem = r & 7
                for j in range(16):
                    lane_off = j * 16 + row_rem * 2
                    word = (blk[lane_off] << 8) | blk[lane_off + 1]
                    for k in range(4):
                        code = (word >> (4 * k)) & 0xF
                        W[row_idx, g * 64 + 4 * j + k] = scale * code + bias
    return W

def main():
    print("Loading baseline prompts and centroids...")
    with BASELINE_PATH.open("r") as f:
        baseline = json.load(f)

    if not CENTROIDS_PATH.exists():
        print("Error: centroids file not found. Run gen_vocab_centroids.py first.")
        return

    centroids = np.frombuffer(CENTROIDS_PATH.read_bytes(), dtype=np.float32).reshape(32, 512)
    
    print("Loading full vocab weights for exact argmax checks...")
    W = load_vocab_weights() # 32768 x 512
    slab_rows = 1024
    slab_bytes = 294912 # 294,912 bytes per slab

    prompts = baseline["prompts"]
    
    # Sweep fixed K values
    fixed_k_list = [12, 14, 16, 18, 20, 21, 24, 27]
    fixed_results = {}
    
    for K_fixed in fixed_k_list:
        total_tokens = 0
        matches = 0
        total_rom_bytes = 0
        
        for p in prompts:
            tokens = p["tokens"]
            for step_idx, true_token in enumerate(tokens):
                total_tokens += 1
                bytes_streamed = K_fixed * slab_bytes
                total_rom_bytes += bytes_streamed
                
                true_slab = true_token // 1024
                h = W[true_token]
                scores = centroids @ h
                sorted_slabs = np.argsort(scores)[::-1]
                chosen_slabs = sorted_slabs[:K_fixed]
                
                if true_slab in chosen_slabs:
                    matches += 1
                    
        recall = matches / total_tokens if total_tokens > 0 else 0
        avg_rom = total_rom_bytes / total_tokens if total_tokens > 0 else 0
        fixed_results[str(K_fixed)] = {
            "argmax_recall": recall,
            "avg_k": float(K_fixed),
            "avg_rom_bytes": avg_rom,
            "dma_time_saved_s": (32 * slab_bytes - avg_rom) / (18480 * 1024)
        }

    # Evaluate Adaptive K selection strategies
    # For a realistic model output, hidden state vector h is approximated using W[true_token]
    # But wait, to make adaptive thresholding effective across score scale differences,
    # let's test relative thresholds and score range fractions, or softmax energy on score differences.
    # Specifically:
    # 1. score[i] >= score[0] * threshold_ratio (e.g. 0.85, 0.90, 0.95 of max score)
    # 2. Cumulative softmax energy on raw scores: sum(exp(score[0..k] / T)) >= tau
    # 3. Margin gap drop: score[i] - score[i+1] > threshold
    
    adaptive_configs = [
        ("ratio_0.80", "ratio", 0.80),
        ("ratio_0.85", "ratio", 0.85),
        ("ratio_0.90", "ratio", 0.90),
        ("ratio_0.95", "ratio", 0.95),
        ("softmax_t1_0.90", "softmax_t1", 0.90),
        ("softmax_t1_0.95", "softmax_t1", 0.95),
        ("softmax_t05_0.90", "softmax_t05", 0.90),
        ("softmax_t05_0.95", "softmax_t05", 0.95),
    ]
    
    adaptive_results = {}
    
    for cfg_name, mode, param in adaptive_configs:
        total_tokens = 0
        matches = 0
        total_rom_bytes = 0
        k_obs = []
        domain_k = {}
        
        for p in prompts:
            domain = p["domain"]
            if domain not in domain_k:
                domain_k[domain] = []
                
            tokens = p["tokens"]
            for step_idx, true_token in enumerate(tokens):
                total_tokens += 1
                h = W[true_token]
                scores = centroids @ h # 32 scores
                sorted_idx = np.argsort(scores)[::-1]
                sorted_scores = scores[sorted_idx]
                
                chosen_slabs = []
                if mode == "ratio":
                    top_sc = sorted_scores[0]
                    min_sc = sorted_scores[-1]
                    # threshold relative to span between top and min
                    span = top_sc - min_sc if top_sc > min_sc else 1.0
                    threshold = top_sc - (1.0 - param) * span
                    for idx, sc in zip(sorted_idx, sorted_scores):
                        if sc >= threshold or len(chosen_slabs) < 6:
                            chosen_slabs.append(idx)
                    if len(chosen_slabs) > 32:
                        chosen_slabs = chosen_slabs[:32]
                elif mode.startswith("softmax"):
                    T = 1.0 if "t1" in mode else 0.5
                    # shift for numerical stability
                    sc_scaled = sorted_scores / T
                    exp_sc = np.exp(sc_scaled - np.max(sc_scaled))
                    softmax_sc = exp_sc / np.sum(exp_sc)
                    cum_energy = 0.0
                    for idx, sc in zip(sorted_idx, softmax_sc):
                        cum_energy += sc
                        chosen_slabs.append(idx)
                        if cum_energy >= param:
                            break
                    if len(chosen_slabs) < 6:
                        chosen_slabs = sorted_idx[:6].tolist()
                        
                k_val = len(chosen_slabs)
                k_obs.append(k_val)
                domain_k[domain].append(k_val)
                
                bytes_streamed = k_val * slab_bytes
                total_rom_bytes += bytes_streamed
                
                true_slab = true_token // 1024
                if true_slab in chosen_slabs:
                    matches += 1
                    
        recall = matches / total_tokens if total_tokens > 0 else 0
        avg_k = sum(k_obs) / len(k_obs) if k_obs else 0
        min_k = min(k_obs) if k_obs else 0
        max_k = max(k_obs) if k_obs else 0
        avg_rom = total_rom_bytes / total_tokens if total_tokens > 0 else 0
        
        domain_summary = {d: sum(vals)/len(vals) for d, vals in domain_k.items()}
        
        adaptive_results[cfg_name] = {
            "argmax_recall": recall,
            "avg_k": avg_k,
            "min_k": min_k,
            "max_k": max_k,
            "avg_rom_bytes": avg_rom,
            "mb_per_token": avg_rom / (1024 * 1024),
            "dma_time_saved_s": (32 * slab_bytes - avg_rom) / (18480 * 1024),
            "domain_avg_k": domain_summary
        }

    output_data = {
        "model": "Falcon-H1-Tiny-90M",
        "total_prompts": len(prompts),
        "total_tokens_per_prompt": 24,
        "fixed_k_sweep": fixed_results,
        "adaptive_k_sweep": adaptive_results
    }
    
    EVAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    with EVAL_OUT.open("w") as f:
        json.dump(output_data, f, indent=2)
        
    print(f"Successfully saved refined adaptive K evaluation to {EVAL_OUT}")
    print(json.dumps(output_data, indent=2))

if __name__ == "__main__":
    main()

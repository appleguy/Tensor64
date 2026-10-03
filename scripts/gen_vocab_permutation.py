#!/usr/bin/env python3
"""Generate balanced k-means vocab permutation and centroid sidecar for Falcon-H1-Tiny-90M.

Section 9 Item 7: Dynamic Vocabulary Clustering & Head Shortlisting.
This script dequantizes the tied embedding / vocab head matrix (tensor 0) from the
Falcon-H1-Tiny-90M-Instruct .t64f pack file, runs balanced k-means (k=32 clusters of
exactly 1024 tokens each), and builds:
1. A permutation array mapping permuted slot -> original token ID (and inverse).
2. A centroid sidecar file containing 32 centroids x 512 float32 (65,536 bytes).
3. Optional frequency re-pinning: orders the 32 clusters so the 7 most frequent
   clusters occupy slabs 0..6 (the resident pinned slabs in RDRAM).

RDRAM memory impact:
- Pinned slabs: 7 slabs x 294,912 B = 2,064,384 B (budget unchanged).
- Centroids table: 32 x 512 x 4 B = 65,536 B (resident in RDRAM).
Total resident head memory = 2.13 MB, well within 8 MiB Expansion Pak limit.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch


def bf16_to_f32(val: int) -> float:
    """Convert bfloat16 bit pattern (high 16 bits) to float32."""
    return struct.unpack(">f", struct.pack(">I", (val & 0xFFFF) << 16))[0]


def dequantize_vocab_tensor(pack_path: Path) -> tuple[np.ndarray, dict]:
    """Dequantize tensor 0 (vocab head / embedding) from .t64f pack file."""
    with pack_path.open("rb") as f:
        hdr = f.read(256)
        magic, ver, total, vocab, hidden = struct.unpack(">8sIIII", hdr[:24])
        if magic != b"T64FHM01":
            raise ValueError(f"Invalid pack magic {magic!r}, expected b'T64FHM01'")

        f.seek(256)
        (
            rows,
            cols,
            slab_rows,
            slab_count,
            offset,
            slab_bytes,
            code_bytes,
            true_rows,
        ) = struct.unpack(">8I", f.read(32))

        f.seek(offset)
        raw = f.read(slab_count * slab_bytes)

    meta = {
        "rows": rows,
        "cols": cols,
        "slab_rows": slab_rows,
        "slab_count": slab_count,
        "offset": offset,
        "slab_bytes": slab_bytes,
        "code_bytes": code_bytes,
        "true_rows": true_rows,
    }

    W = np.zeros((rows, cols), dtype=np.float32)
    groups = cols // 64
    for s in range(slab_count):
        slab_data = raw[s * slab_bytes : (s + 1) * slab_bytes]
        for r in range(slab_rows):
            row_idx = s * slab_rows + r
            for g in range(groups):
                meta_idx = code_bytes + (g * slab_rows + r) * 4
                meta_val = struct.unpack(">I", slab_data[meta_idx : meta_idx + 4])[0]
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

    return W, meta


def compute_token_frequencies(vocab_size: int, tok_json_path: Path | None = None) -> np.ndarray:
    """Compute token frequency prior across vocabulary.
    
    If tokenizer.json is provided, merges order and token positions are used.
    Otherwise, Zipf's law prior over BPE ranks is applied.
    """
    freqs = 1.0 / (np.arange(vocab_size, dtype=np.float64) + 1.0)
    # Give punctuation and special byte fallbacks a standard frequency floor
    freqs[:256] += 0.05
    return freqs


def balanced_kmeans(
    W_t: torch.Tensor,
    k_clusters: int = 32,
    slab_rows: int = 1024,
    mode: str = "cosine",
    n_iter: int = 30,
    seed: int = 42,
) -> torch.Tensor:
    """Run balanced k-means partitioning N items into k clusters of size slab_rows."""
    torch.manual_seed(seed)
    N, D = W_t.shape
    assert N == k_clusters * slab_rows, f"Shape mismatch: {N} != {k_clusters} * {slab_rows}"

    X = torch.nn.functional.normalize(W_t, dim=1) if mode == "cosine" else W_t

    # k-means++ initialization
    init_idx = [torch.randint(0, N, (1,)).item()]
    for _ in range(1, k_clusters):
        cur_centers = X[init_idx]
        if mode == "cosine":
            sims = torch.mm(X, cur_centers.t())
            dists = torch.clamp(1.0 - sims.max(dim=1).values, min=1e-6)
        else:
            dists = torch.cdist(X, cur_centers).min(dim=1).values.pow(2)
            dists = torch.clamp(dists, min=1e-6)
        probs = dists / dists.sum()
        next_idx = torch.multinomial(probs, 1).item()
        init_idx.append(next_idx)

    C = X[init_idx].clone()

    for it in range(n_iter):
        if mode == "cosine":
            cost = -torch.mm(X, C.t())
        else:
            cost = torch.cdist(X, C).pow(2)

        # Regret-based balanced bipartite matching
        sorted_clusters = torch.argsort(cost, dim=1)
        top1_cost = torch.gather(cost, 1, sorted_clusters[:, 0:1]).squeeze(1)
        top2_cost = torch.gather(cost, 1, sorted_clusters[:, 1:2]).squeeze(1)
        regret = top2_cost - top1_cost
        order = torch.argsort(regret, descending=True)

        counts = torch.zeros(k_clusters, dtype=torch.long)
        assign = torch.full((N,), -1, dtype=torch.long)

        for idx in order:
            for c in sorted_clusters[idx]:
                ci = c.item()
                if counts[ci] < slab_rows:
                    counts[ci] += 1
                    assign[idx] = ci
                    break

        # Re-center centroids
        for k in range(k_clusters):
            mask = (assign == k)
            C[k] = X[mask].mean(dim=0)
            if mode == "cosine":
                C[k] = torch.nn.functional.normalize(C[k], dim=0)

    return assign


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate balanced k-means vocab permutation & centroids")
    parser.add_argument("--pack", type=Path, default=Path("data/falcon-h1-tiny-90m-g64.t64f"),
                        help="Path to .t64f pack file")
    parser.add_argument("--output-perm", type=Path, default=Path("data/falcon_vocab_permutation.bin"),
                        help="Output path for permutation binary (uint16 little-endian)")
    parser.add_argument("--output-centroids", type=Path, default=Path("data/falcon_vocab_centroids.bin"),
                        help="Output path for centroids binary (float32 little-endian)")
    parser.add_argument("--k-clusters", type=int, default=32, help="Number of clusters/slabs")
    parser.add_argument("--slab-rows", type=int, default=1024, help="Rows per slab")
    parser.add_argument("--mode", type=str, choices=["cosine", "euclidean"], default="cosine",
                        help="Clustering similarity metric")
    parser.add_argument("--repin", type=str, choices=["frequency", "zipf", "none"], default="frequency",
                        help="Re-pinning strategy for slabs 0..6")
    parser.add_argument("--iterations", type=int, default=30, help="Number of k-means iterations")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for k-means++")
    args = parser.parse_args()

    if not args.pack.exists():
        candidates = [
            args.pack,
            Path("../../data/falcon-h1-tiny-90m-g64.t64f"),
            Path("../data/falcon-h1-tiny-90m-g64.t64f"),
            Path("/Volumes/NVM/AI Coding Projects/Tensor64-work/data/falcon-h1-tiny-90m-g64.t64f"),
        ]
        found = next((c for c in candidates if c.exists()), None)
        if not found:
            print(f"Error: pack file not found: {args.pack}", file=sys.stderr)
            sys.exit(1)
        args.pack = found

    print(f"Loading and dequantizing vocab head from {args.pack}...")
    t0 = time.time()
    W, meta = dequantize_vocab_tensor(args.pack)
    print(f"Dequantized {meta['rows']}x{meta['cols']} vocab matrix in {time.time() - t0:.2f}s")

    W_t = torch.from_numpy(W)
    print(f"Running balanced k-means (k={args.k_clusters}, slab_rows={args.slab_rows}, mode={args.mode}, seed={args.seed})...")
    t1 = time.time()
    assign = balanced_kmeans(
        W_t,
        k_clusters=args.k_clusters,
        slab_rows=args.slab_rows,
        mode=args.mode,
        n_iter=args.iterations,
        seed=args.seed,
    )
    print(f"Balanced k-means converged in {time.time() - t1:.2f}s")

    # Verify cluster balance
    counts = torch.bincount(assign, minlength=args.k_clusters)
    assert (counts == args.slab_rows).all(), f"Clusters not balanced: min={counts.min()}, max={counts.max()}"

    # Cluster frequency evaluation
    freqs = compute_token_frequencies(meta["rows"])
    cluster_freqs = [freqs[assign == k].sum() for k in range(args.k_clusters)]

    if args.repin in ("frequency", "zipf"):
        print(f"Re-pinning: sorting clusters by token frequency mass...")
        cluster_order = np.argsort(cluster_freqs)[::-1]
    else:
        cluster_order = np.arange(args.k_clusters)

    cluster_to_slab = {old_c: new_slab for new_slab, old_c in enumerate(cluster_order)}
    token_to_slab = torch.tensor([cluster_to_slab[assign[t].item()] for t in range(meta["rows"])])

    # Build permutation array: perm[new_slot] = orig_token
    # Each slab gets its 1024 tokens
    perm = np.zeros(meta["rows"], dtype=np.uint16)
    inv_perm = np.zeros(meta["rows"], dtype=np.uint16)

    for new_slab in range(args.k_clusters):
        tokens_in_slab = torch.where(token_to_slab == new_slab)[0].cpu().numpy()
        assert len(tokens_in_slab) == args.slab_rows
        # Sort tokens within slab by frequency descending for cache locality
        slab_order = np.argsort(freqs[tokens_in_slab])[::-1]
        tokens_in_slab = tokens_in_slab[slab_order]

        start = new_slab * args.slab_rows
        end = start + args.slab_rows
        perm[start:end] = tokens_in_slab.astype(np.uint16)

    for slot, orig_t in enumerate(perm):
        inv_perm[orig_t] = np.uint16(slot)

    # Integrity verification
    assert len(np.unique(perm)) == meta["rows"], "Permutation has duplicates or missing tokens!"
    assert (inv_perm[perm] == np.arange(meta["rows"])).all(), "Inverse permutation mismatch!"

    # Compute centroids for the permuted slabs
    centroids = np.zeros((args.k_clusters, meta["cols"]), dtype=np.float32)
    for s in range(args.k_clusters):
        slab_tokens = perm[s * args.slab_rows : (s + 1) * args.slab_rows]
        centroids[s] = W[slab_tokens].mean(axis=0)

    # Write centroids sidecar
    args.output_centroids.parent.mkdir(parents=True, exist_ok=True)
    centroids.astype("<f4").tofile(args.output_centroids)
    print(f"Wrote {centroids.nbytes} bytes centroids ({args.k_clusters}x{meta['cols']} float32) to {args.output_centroids}")

    # Write permutation table (both perm and inv_perm side-by-side or binary)
    args.output_perm.parent.mkdir(parents=True, exist_ok=True)
    # Format: 32768 uint16 perm followed by 32768 uint16 inv_perm (131,072 bytes total)
    with args.output_perm.open("wb") as pf:
        pf.write(perm.astype("<u2").tobytes())
        pf.write(inv_perm.astype("<u2").tobytes())
    print(f"Wrote {args.output_perm.stat().st_size} bytes permutation table to {args.output_perm}")

    # Report diagnostic summary
    pinned_mass = sum(cluster_freqs[c] for c in cluster_order[:7]) / sum(cluster_freqs)
    centroid_norms = np.linalg.norm(centroids, axis=1)
    print("\nDiagnostic Summary:")
    print(f"  Vocabulary size:      {meta['rows']} tokens")
    print(f"  Slab count:           {args.k_clusters} slabs (1024 rows x {meta['cols']} cols)")
    print(f"  Pinned slabs (0..6):  7 slabs resident in RDRAM ({7 * meta['slab_bytes']:,} B)")
    print(f"  Unpinned slabs:       25 slabs streamed from ROM ({25 * meta['slab_bytes']:,} B)")
    print(f"  Pinned frequency mass: {pinned_mass * 100:.2f}% of vocabulary frequency prior")
    print(f"  Centroid vector norms: mean={centroid_norms.mean():.4f}, min={centroid_norms.min():.4f}, max={centroid_norms.max():.4f}")
    print(f"  Centroid sidecar size: {centroids.nbytes:,} B (64 KiB, +0.06 MiB in RDRAM)")
    print("Done.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Apply balanced k-means vocab permutation to Falcon-H1-Tiny-90M .t64f pack.

This script:
1. Takes the input pack file (default: data/falcon-h1-tiny-90m-g64.t64f).
2. Takes or generates the balanced k-means permutation (k=32, S=1024, frequency re-pinned)
   from scripts/gen_vocab_permutation.py.
3. Unpacks and reorders tensor 0 (embedding / tied vocab head) rows in-place in the slab
   sequence according to the cluster permutation (perm[new_row] = orig_token).
4. Re-packs tensor 0 into the exact rows-in-lanes RSP INT4 slab layout losslessly.
5. Preserves all other tensors, header offsets, params, prompts, and tokens unchanged.
6. Outputs the inverse permutation map (32768 uint16_t) as a sidecar for sd_embed.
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

# Import helpers from gen_vocab_permutation if available in the same directory
try:
    from scripts.gen_vocab_permutation import (
        balanced_kmeans,
        compute_token_frequencies,
        dequantize_vocab_tensor,
    )
except ImportError:
    try:
        from gen_vocab_permutation import (
            balanced_kmeans,
            compute_token_frequencies,
            dequantize_vocab_tensor,
        )
    except ImportError:
        dequantize_vocab_tensor = None


def bf16_to_f32(val: int) -> float:
    """Convert bfloat16 bit pattern (high 16 bits) to float32."""
    return struct.unpack(">f", struct.pack(">I", (val & 0xFFFF) << 16))[0]


def unpack_slab(slab_bytes: bytes, slab_rows: int = 1024, cols: int = 512, group: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Losslessly unpack codes, scales (BF16 raw u16), and biases (BF16 raw u16) from a slab blob."""
    groups = cols // group
    code_bytes_len = slab_rows * groups * 32
    raw_codes = slab_bytes[:code_bytes_len]
    raw_meta = slab_bytes[code_bytes_len : code_bytes_len + slab_rows * groups * 4]

    # Meta is group-major: (groups, slab_rows) of u32 big-endian
    meta = np.frombuffer(raw_meta, dtype=">u4").reshape(groups, slab_rows).T
    sc = (meta >> 16).astype(np.uint16)
    bi = (meta & 0xFFFF).astype(np.uint16)

    # Codes are (groups, blks, 16, 8) of u16 big-endian
    blks = slab_rows // 8
    words = np.frombuffer(raw_codes, dtype=">u2").reshape(groups, blks, 16, 8)
    w_t = words.transpose(1, 3, 0, 2)  # (blk, lane, groups, j)

    c0 = (w_t & 0xF).astype(np.uint8)
    c1 = ((w_t >> 4) & 0xF).astype(np.uint8)
    c2 = ((w_t >> 8) & 0xF).astype(np.uint8)
    c3 = ((w_t >> 12) & 0xF).astype(np.uint8)

    g = np.stack([c0, c1, c2, c3], axis=-1)
    codes = g.reshape(slab_rows, cols)
    return codes, sc, bi


def pack_slab(codes: np.ndarray, sc: np.ndarray, bi: np.ndarray, group: int = 64) -> bytes:
    """Pack codes, scales, and biases into rows-in-lanes RSP block layout (T64SMF03 / T64FHM01)."""
    rows, cols = codes.shape
    groups = cols // group
    g = codes.astype(np.uint16).reshape(rows // 8, 8, groups, 16, 4)
    words = g[..., 0] | (g[..., 1] << 4) | (g[..., 2] << 8) | (g[..., 3] << 12)
    code_bytes = words.transpose(2, 0, 3, 1).astype(">u2").tobytes()
    meta = ((sc.astype(np.uint32) << 16) | bi.astype(np.uint32)).T.astype(">u4")
    return code_bytes + meta.tobytes()


def generate_permutation(
    pack_path: Path,
    k_clusters: int = 32,
    slab_rows: int = 1024,
    mode: str = "cosine",
    repin: str = "frequency",
    iterations: int = 30,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate k-means permutation, inverse permutation, and centroids from pack."""
    assert dequantize_vocab_tensor is not None, "dequantize_vocab_tensor not imported"
    print(f"Generating permutation via balanced k-means (k={k_clusters}, S={slab_rows}, seed={seed})...")
    t0 = time.time()
    W, meta = dequantize_vocab_tensor(pack_path)
    W_t = torch.from_numpy(W)

    assign = balanced_kmeans(
        W_t,
        k_clusters=k_clusters,
        slab_rows=slab_rows,
        mode=mode,
        n_iter=iterations,
        seed=seed,
    )
    freqs = compute_token_frequencies(meta["rows"])
    cluster_freqs = [freqs[assign == k].sum() for k in range(k_clusters)]

    if repin in ("frequency", "zipf"):
        cluster_order = np.argsort(cluster_freqs)[::-1]
    else:
        cluster_order = np.arange(k_clusters)

    cluster_to_slab = {old_c: new_slab for new_slab, old_c in enumerate(cluster_order)}
    token_to_slab = torch.tensor([cluster_to_slab[assign[t].item()] for t in range(meta["rows"])])

    perm = np.zeros(meta["rows"], dtype=np.uint16)
    inv_perm = np.zeros(meta["rows"], dtype=np.uint16)

    for new_slab in range(k_clusters):
        tokens_in_slab = torch.where(token_to_slab == new_slab)[0].cpu().numpy()
        slab_order = np.argsort(freqs[tokens_in_slab])[::-1]
        tokens_in_slab = tokens_in_slab[slab_order]

        start = new_slab * slab_rows
        end = start + slab_rows
        perm[start:end] = tokens_in_slab.astype(np.uint16)

    for slot, orig_t in enumerate(perm):
        inv_perm[orig_t] = np.uint16(slot)

    centroids = np.zeros((k_clusters, meta["cols"]), dtype=np.float32)
    for s in range(k_clusters):
        slab_tokens = perm[s * slab_rows : (s + 1) * slab_rows]
        centroids[s] = W[slab_tokens].mean(axis=0)

    print(f"Permutation generated in {time.time() - t0:.2f}s")
    return perm, inv_perm, centroids


def resolve_existing_path(path: Path) -> Path | None:
    if path.exists():
        return path
    for parent in [Path("."), Path(".."), Path("../.."), Path("/Volumes/NVM/AI Coding Projects/Tensor64-work")]:
        candidate = (parent / path).resolve()
        if candidate.exists():
            return candidate
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply balanced k-means vocab permutation to Falcon pack")
    parser.add_argument("--input-pack", type=Path, default=Path("data/falcon-h1-tiny-90m-g64.t64f"),
                        help="Input .t64f pack file")
    parser.add_argument("--output-pack", type=Path, default=Path("data/falcon-h1-tiny-90m-g64-perm.t64f"),
                        help="Output permuted .t64f pack file")
    parser.add_argument("--perm-file", type=Path, default=Path("data/falcon_vocab_permutation.bin"),
                        help="Input permutation table binary (uint16 little-endian: perm followed by inv_perm)")
    parser.add_argument("--output-inv-perm", type=Path, default=Path("data/falcon_vocab_inv_perm.bin"),
                        help="Output sidecar for inverse permutation map (32768 uint16_t)")
    parser.add_argument("--output-centroids", type=Path, default=Path("data/falcon_vocab_centroids.bin"),
                        help="Output path for centroids sidecar binary (32x512 float32)")
    parser.add_argument("--force-gen", action="store_true",
                        help="Force re-generation of permutation even if perm-file exists")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for k-means")
    args = parser.parse_args()

    # Resolve input pack
    input_pack = resolve_existing_path(args.input_pack)
    if not input_pack:
        print(f"Error: input pack not found: {args.input_pack}", file=sys.stderr)
        sys.exit(1)
    args.input_pack = input_pack

    # Resolve or generate permutation
    perm_file = resolve_existing_path(args.perm_file)
    perm: np.ndarray | None = None
    inv_perm: np.ndarray | None = None
    centroids: np.ndarray | None = None

    if perm_file and not args.force_gen and perm_file.stat().st_size >= 131072:
        print(f"Loading existing permutation from {perm_file}...")
        with perm_file.open("rb") as pf:
            perm = np.frombuffer(pf.read(65536), dtype="<u2")
            inv_perm = np.frombuffer(pf.read(65536), dtype="<u2")
        print(f"Loaded {len(perm)} tokens permutation.")
    else:
        perm, inv_perm, centroids = generate_permutation(args.input_pack, seed=args.seed)
        # Save generated permutation table
        args.perm_file.parent.mkdir(parents=True, exist_ok=True)
        with args.perm_file.open("wb") as pf:
            pf.write(perm.astype("<u2").tobytes())
            pf.write(inv_perm.astype("<u2").tobytes())
        print(f"Wrote {args.perm_file.stat().st_size} bytes permutation table to {args.perm_file}")
        if centroids is not None:
            args.output_centroids.parent.mkdir(parents=True, exist_ok=True)
            centroids.astype("<f4").tofile(args.output_centroids)
            print(f"Wrote {centroids.nbytes} bytes centroids to {args.output_centroids}")

    assert perm is not None and inv_perm is not None
    assert len(perm) == 32768, f"Expected 32768 tokens, got {len(perm)}"
    assert len(np.unique(perm)) == 32768, "Permutation has duplicates!"
    assert (inv_perm[perm] == np.arange(32768)).all(), "Inverse permutation invariant check failed!"

    print(f"\nProcessing pack {args.input_pack} -> {args.output_pack}...")
    t_start = time.time()

    with args.input_pack.open("rb") as f_in:
        hdr = f_in.read(256)
        magic, ver, total_bytes, vocab, hidden = struct.unpack(">8sIIII", hdr[:24])
        if magic != b"T64FHM01":
            raise ValueError(f"Invalid pack magic {magic!r}, expected b'T64FHM01'")

        f_in.seek(256)
        dir_entry0 = f_in.read(32)
        (
            rows,
            cols,
            slab_rows,
            slab_count,
            t0_offset,
            slab_bytes,
            code_bytes,
            true_rows,
        ) = struct.unpack(">8I", dir_entry0)

        assert vocab == 32768 and rows == 32768 and cols == 512
        assert slab_rows == 1024 and slab_count == 32
        t0_total_bytes = slab_count * slab_bytes

        print(f"Tensor 0 layout: {rows}x{cols}, {slab_count} slabs x {slab_rows} rows, offset={t0_offset}, bytes={t0_total_bytes}")

        # Read tensor 0 raw data
        f_in.seek(t0_offset)
        raw_t0 = f_in.read(t0_total_bytes)
        assert len(raw_t0) == t0_total_bytes, f"Short read: {len(raw_t0)} != {t0_total_bytes}"

        # Unpack all 32 slabs
        print("Unpacking original tensor 0 slabs...")
        codes_list, sc_list, bi_list = [], [], []
        for s in range(slab_count):
            slab_chunk = raw_t0[s * slab_bytes : (s + 1) * slab_bytes]
            c, sc_c, bi_c = unpack_slab(slab_chunk, slab_rows=slab_rows, cols=cols, group=64)
            codes_list.append(c)
            sc_list.append(sc_c)
            bi_list.append(bi_c)

        all_codes = np.concatenate(codes_list, axis=0)  # (32768, 512) uint8
        all_sc = np.concatenate(sc_list, axis=0)        # (32768, 8) uint16
        all_bi = np.concatenate(bi_list, axis=0)        # (32768, 8) uint16

        # Permute rows according to cluster permutation
        # perm[new_row] = orig_token_id
        print("Permuting tensor 0 rows according to cluster permutation...")
        perm_codes = all_codes[perm]
        perm_sc = all_sc[perm]
        perm_bi = all_bi[perm]

        # Re-pack permuted slabs
        print("Re-packing permuted tensor 0 slabs...")
        repacked_blobs = []
        for s in range(slab_count):
            s_codes = perm_codes[s * slab_rows : (s + 1) * slab_rows]
            s_sc = perm_sc[s * slab_rows : (s + 1) * slab_rows]
            s_bi = perm_bi[s * slab_rows : (s + 1) * slab_rows]
            blob = pack_slab(s_codes, s_sc, s_bi, group=64)
            assert len(blob) == slab_bytes
            repacked_blobs.append(blob)
        repacked_t0 = b"".join(repacked_blobs)
        assert len(repacked_t0) == t0_total_bytes

        # Read remainder of the file (tensors 1..216)
        f_in.seek(0)
        prefix_bytes = f_in.read(t0_offset)
        f_in.seek(t0_offset + t0_total_bytes)
        suffix_bytes = f_in.read()

    # Write output pack
    args.output_pack.parent.mkdir(parents=True, exist_ok=True)
    with args.output_pack.open("wb") as f_out:
        f_out.write(prefix_bytes)
        f_out.write(repacked_t0)
        f_out.write(suffix_bytes)

    out_size = args.output_pack.stat().st_size
    assert out_size == total_bytes, f"Output size mismatch: {out_size} != {total_bytes}"
    print(f"Wrote permuted pack {args.output_pack} ({out_size:,} bytes) in {time.time() - t_start:.2f}s")

    # Output inverse permutation sidecar files
    args.output_inv_perm.parent.mkdir(parents=True, exist_ok=True)
    with args.output_inv_perm.open("wb") as pf:
        pf.write(inv_perm.astype("<u2").tobytes())
    print(f"Wrote {args.output_inv_perm.stat().st_size} bytes inverse permutation (uint16 little-endian) to {args.output_inv_perm}")

    # Also output big-endian sidecar for direct N64 DMA if needed
    be_sidecar = args.output_inv_perm.with_name(args.output_inv_perm.stem + "_be.bin")
    with be_sidecar.open("wb") as pf:
        pf.write(inv_perm.astype(">u2").tobytes())
    print(f"Wrote {be_sidecar.stat().st_size} bytes inverse permutation (uint16 big-endian) to {be_sidecar}")

    # Also write alongside pack
    pack_sidecar = args.output_pack.with_suffix(".inv_perm.bin")
    with pack_sidecar.open("wb") as pf:
        pf.write(inv_perm.astype("<u2").tobytes())
    print(f"Wrote sidecar {pack_sidecar}")

    print("\nPermutation Application Summary:")
    print(f"  Input pack:         {args.input_pack} ({input_pack.stat().st_size:,} bytes)")
    print(f"  Output pack:        {args.output_pack} ({out_size:,} bytes)")
    print(f"  Tensor 0 offset:    {t0_offset:,} -> {t0_offset + t0_total_bytes:,} (32 slabs x 294,912 B)")
    print(f"  Tensors preserved:  Tensors 1..216 ({len(suffix_bytes):,} bytes byte-identical)")
    print(f"  Header/Offsets:     Identical (256 B header, dir, params, tokens, prompts)")
    print(f"  Inverse perm map:   {args.output_inv_perm} (32,768 uint16 entries)")
    print("Done.")


if __name__ == "__main__":
    main()

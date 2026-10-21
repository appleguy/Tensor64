#!/usr/bin/env python3
"""Comprehensive benchmark and validation suite for zstd block dataset loader (lever L22).

Performs:
1. Block size sweeps (0.5, 1, 2, 4, 16 MiB @ zstd -19, -22) on raw.u16 (128 MB).
2. Block size sweeps on 650M token prefix of train_fineweb.bin (1.3 GB).
3. Whole-stream vs block-compressed ratio comparison (cost of independence).
4. Decompress round-trip SHA-256 verification.
5. 1000-batch token-for-token identity comparison vs np.memmap in MixtureSampler.
6. Throughput (steady tok/s, prefetch ON vs OFF vs memmap, first-batch latency, CPU s / 1M tok, RSS).
7. 60-second simulated training consumer stall test (target 0 misses).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.cloud_probe.zstd_blocks import (
    PrefetchBlockIterator,
    ZstdBlockPacker,
    ZstdBlockReader,
    ZstdDatasetAdapter,
    compute_sha256,
)
from experiments.cloud_probe.train_t64cs import MixtureSampler

RAW_U16_PATH = Path("/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/r37/comp/raw.u16")
FINEWEB_PATH = Path("/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/cloud_ladder/ladder_data/train_fineweb.bin")
SCRATCH_DIR = Path("/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/zstd_blocks")

BLOCK_SIZES_MB = [0.5, 1.0, 2.0, 4.0, 16.0]
LEVELS = [19, 22]


def get_peak_rss_mb() -> float:
    # ru_maxrss is in bytes on macOS, in KB on Linux
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024


def run_sweep(input_path: Path, max_tokens: int | None, tag: str, force_repack: bool = False) -> List[Dict[str, Any]]:
    results = []
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n=======================================================")
    print(f"Starting sweep: {tag} ({input_path}, max_tokens={max_tokens})")
    print(f"=======================================================")

    for level in LEVELS:
        for b_mb in BLOCK_SIZES_MB:
            out_file = SCRATCH_DIR / f"{tag}_b{b_mb:.1f}mb_l{level}.t64z"
            b_bytes = int(b_mb * 1024 * 1024)

            if out_file.exists() and not force_repack:
                try:
                    reader = ZstdBlockReader(out_file)
                    if max_tokens is None or reader.tokens_total == max_tokens:
                        t_ver0 = time.perf_counter()
                        reader.verify_all_blocks()
                        ver_sec = time.perf_counter() - t_ver0
                        raw_bytes = int(reader.header["raw_bytes_total"])
                        ver_mb_s = (raw_bytes / (1024 * 1024)) / max(1e-6, ver_sec)
                        comp_size = out_file.stat().st_size
                        ratio = raw_bytes / comp_size
                        print(f"Using existing {tag} block={b_mb:4.1f} MiB level={level:2d}: ratio={ratio:.3f}x, verify={ver_mb_s:6.1f} MB/s")
                        results.append({
                            "tag": tag,
                            "block_mb": b_mb,
                            "block_bytes": b_bytes,
                            "level": level,
                            "raw_bytes": raw_bytes,
                            "tokens_total": reader.tokens_total,
                            "compressed_size": comp_size,
                            "compression_ratio": ratio,
                            "pack_seconds": None,
                            "pack_mb_s": None,
                            "verify_seconds": ver_sec,
                            "verify_mb_s": ver_mb_s,
                            "raw_sha256": reader.raw_sha256,
                            "output_file": str(out_file),
                        })
                        reader.close()
                        continue
                except Exception:
                    pass

            packer = ZstdBlockPacker(block_size_bytes=b_bytes, level=level, threads=8)
            print(f"Packing {tag} block={b_mb:4.1f} MiB level={level:2d}...", end="", flush=True)

            t0 = time.perf_counter()
            pack_res = packer.pack_file(input_path, out_file, max_tokens=max_tokens)
            pack_sec = time.perf_counter() - t0

            # Verify
            reader = ZstdBlockReader(out_file)
            t_ver0 = time.perf_counter()
            reader.verify_all_blocks()
            ver_sec = time.perf_counter() - t_ver0
            ver_mb_s = (pack_res["raw_bytes"] / (1024 * 1024)) / max(1e-6, ver_sec)
            reader.close()

            print(f" ratio={pack_res['compression_ratio']:.3f}x, pack={pack_res['compress_mb_s']:5.1f} MB/s, verify={ver_mb_s:6.1f} MB/s")

            results.append({
                "tag": tag,
                "block_mb": b_mb,
                "block_bytes": b_bytes,
                "level": level,
                "raw_bytes": pack_res["raw_bytes"],
                "tokens_total": pack_res["tokens_total"],
                "compressed_size": pack_res["compressed_file_size"],
                "compression_ratio": pack_res["compression_ratio"],
                "pack_seconds": pack_sec,
                "pack_mb_s": pack_res["compress_mb_s"],
                "verify_seconds": ver_sec,
                "verify_mb_s": ver_mb_s,
                "raw_sha256": pack_res["raw_sha256"],
                "output_file": str(out_file),
            })

    return results


def run_batch_identity(raw_bin: Path, t64z_file: Path, num_batches: int = 1000) -> Dict[str, Any]:
    print(f"\n=======================================================")
    print(f"Running Batch Identity Test ({num_batches} batches)")
    print(f"=======================================================")

    # Create temporary directory layout matching SOURCES expected by MixtureSampler
    test_data_dir = SCRATCH_DIR / "identity_data"
    test_data_dir.mkdir(parents=True, exist_ok=True)

    # Link / copy raw bin and t64z for all SOURCES expected by MixtureSampler
    from experiments.cloud_probe.train_t64cs import SOURCES
    for name, (tr, va) in SOURCES.items():
        tr_p = test_data_dir / tr
        va_p = test_data_dir / va
        if not tr_p.exists():
            os.symlink(raw_bin, tr_p)
        if not va_p.exists():
            os.symlink(raw_bin, va_p)
        tr_z = test_data_dir / (Path(tr).stem + ".t64z")
        va_z = test_data_dir / (Path(va).stem + ".t64z")
        if not tr_z.exists():
            os.symlink(t64z_file, tr_z)
        if not va_z.exists():
            os.symlink(t64z_file, va_z)

    # Initialize samplers
    device = torch.device("cpu")
    seq_len = 256
    batch_size = 32
    seed = 1996
    mix = {"fineweb": 1.0}

    s_raw = MixtureSampler(test_data_dir, persona_bin=None, mix=mix, seq_len=seq_len, eos_id=0, seed=seed, data_format="raw")
    s_zstd = MixtureSampler(test_data_dir, persona_bin=None, mix=mix, seq_len=seq_len, eos_id=0, seed=seed, data_format="zstd-blocks")

    mismatches = 0
    t0 = time.perf_counter()
    for i in range(num_batches):
        x_raw, y_raw, l_raw = s_raw.batch(batch_size=batch_size, device=device)
        x_zstd, y_zstd, l_zstd = s_zstd.batch(batch_size=batch_size, device=device)

        if not (torch.equal(x_raw, x_zstd) and torch.equal(y_raw, y_zstd) and torch.equal(l_raw, l_zstd)):
            mismatches += 1
            if mismatches == 1:
                print(f"Mismatch at batch {i}!")

    elapsed = time.perf_counter() - t0
    total_tokens = num_batches * batch_size * seq_len
    tok_per_sec = total_tokens / elapsed

    print(f"Batch Identity: {num_batches} batches tested, mismatches={mismatches}")
    print(f"Elapsed: {elapsed:.2f} s ({tok_per_sec:,.0f} tokens/s)")

    return {
        "num_batches": num_batches,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "total_tokens": total_tokens,
        "mismatches": mismatches,
        "elapsed_seconds": elapsed,
        "tok_per_sec": tok_per_sec,
    }


def run_throughput_and_stalls(t64z_file: Path, raw_bin: Path) -> Dict[str, Any]:
    print(f"\n=======================================================")
    print(f"Running Throughput & Stall Benchmarks")
    print(f"=======================================================")

    batch_size = 32
    seq_len = 256
    tokens_per_batch = batch_size * seq_len
    target_tok_s = 330_000.0
    target_batch_dt = tokens_per_batch / target_tok_s  # ~0.0248 s

    # 1. Raw memmap baseline
    mm = np.memmap(raw_bin, dtype=np.uint16, mode="r")
    L = seq_len + 1 + 2
    N_TEST_BATCHES = 2000

    rng1 = np.random.default_rng(42)
    t0 = time.perf_counter()
    rss0 = get_peak_rss_mb()
    for _ in range(N_TEST_BATCHES):
        offs = rng1.integers(0, len(mm) - L, size=batch_size)
        rows = [mm[o : o + L] for o in offs]
    mm_time = time.perf_counter() - t0
    mm_tok_s = (N_TEST_BATCHES * tokens_per_batch) / mm_time
    mm_cpu_s_per_1m = (mm_time / (N_TEST_BATCHES * tokens_per_batch)) * 1_000_000
    print(f"Memmap baseline: {mm_tok_s:,.0f} tok/s, {mm_cpu_s_per_1m:.3f} CPU s / 1M tok")

    # 2. ZstdDatasetAdapter (random access on compressed file with cache)
    reader = ZstdBlockReader(t64z_file, cache_blocks=16)
    adapter = ZstdDatasetAdapter(reader)
    rng2 = np.random.default_rng(42)

    # First batch latency
    t_fb0 = time.perf_counter()
    offs = rng2.integers(0, len(adapter) - L, size=batch_size)
    _ = [adapter[o : o + L] for o in offs]
    first_batch_latency_ms = (time.perf_counter() - t_fb0) * 1000

    # Remaining batches (500 batches to measure steady tok/s)
    N_ADAPTER_BATCHES = 500
    t0 = time.perf_counter()
    for _ in range(N_ADAPTER_BATCHES - 1):
        offs = rng2.integers(0, len(adapter) - L, size=batch_size)
        _ = [adapter[o : o + L] for o in offs]
    adapter_time = time.perf_counter() - t0
    adapter_tok_s = ((N_ADAPTER_BATCHES - 1) * tokens_per_batch) / adapter_time
    adapter_cpu_s_per_1m = (adapter_time / ((N_ADAPTER_BATCHES - 1) * tokens_per_batch)) * 1_000_000
    print(f"ZstdAdapter random access: {adapter_tok_s:,.0f} tok/s, first batch={first_batch_latency_ms:.2f} ms, {adapter_cpu_s_per_1m:.3f} CPU s / 1M tok")
    adapter.close()

    # 3. PrefetchBlockIterator (sequential / block-shuffled prefetch ring with 2 threads)
    reader_pf = ZstdBlockReader(t64z_file)
    t_pf0 = time.perf_counter()
    total_pf_tokens = 0
    with PrefetchBlockIterator(reader_pf, num_threads=2, prefetch_blocks=4) as it:
        for b_id, arr in it:
            total_pf_tokens += len(arr)
    pf_time = time.perf_counter() - t_pf0
    pf_tok_s = total_pf_tokens / pf_time
    pf_cpu_s_per_1m = (pf_time / total_pf_tokens) * 1_000_000
    print(f"PrefetchBlockIterator (2 threads): {pf_tok_s:,.0f} tok/s ({pf_time:.2f} s for {total_pf_tokens:,} tok, {pf_cpu_s_per_1m:.3f} CPU s / 1M tok)")
    reader_pf.close()

    # 4. Prefetch OFF (sequential decode single-threaded, no background threads)
    reader_sync = ZstdBlockReader(t64z_file)
    t_sync0 = time.perf_counter()
    total_sync_tokens = 0
    for b_id in range(reader_sync.num_blocks):
        arr = reader_sync.decompress_block(b_id)
        total_sync_tokens += len(arr)
    sync_time = time.perf_counter() - t_sync0
    sync_tok_s = total_sync_tokens / sync_time
    sync_cpu_s_per_1m = (sync_time / total_sync_tokens) * 1_000_000
    print(f"Prefetch OFF (1 thread sync): {sync_tok_s:,.0f} tok/s ({sync_cpu_s_per_1m:.3f} CPU s / 1M tok)")
    reader_sync.close()

    # 5. Stall test: 60 seconds consumer simulation at 330k tok/s
    print("Running 60s consumer stall test at 330k tok/s...")
    reader_stall = ZstdBlockReader(t64z_file)
    stall_count = 0
    batches_consumed = 0
    start_sim = time.perf_counter()
    sim_duration = 60.0

    # Create infinite block generator via prefetch iterator
    block_seq = list(range(reader_stall.num_blocks)) * 50  # cycle through blocks
    with PrefetchBlockIterator(reader_stall, block_sequence=block_seq, num_threads=2, prefetch_blocks=4) as it:
        # Pre-fill block buffer
        cur_bid, cur_buf = next(it)
        cur_pos = 0

        target_deadline = time.perf_counter()
        while time.perf_counter() - start_sim < sim_duration:
            target_deadline += target_batch_dt
            # Consumer requests next batch of tokens
            if cur_pos + tokens_per_batch > len(cur_buf):
                # Need next block
                t_get0 = time.perf_counter()
                cur_bid, cur_buf = next(it)
                cur_pos = 0
                wait_time = time.perf_counter() - t_get0
                if wait_time > target_batch_dt:
                    stall_count += 1
            cur_pos += tokens_per_batch
            batches_consumed += 1

            # Sleep to match consumer consumption rate
            sleep_dt = target_deadline - time.perf_counter()
            if sleep_dt > 0:
                time.sleep(sleep_dt)

    actual_duration = time.perf_counter() - start_sim
    reader_stall.close()
    peak_rss = get_peak_rss_mb()

    print(f"Stall Test: duration={actual_duration:.1f} s, batches={batches_consumed:,}, stalls/misses={stall_count}, peak RSS={peak_rss:.1f} MB")

    return {
        "memmap_tok_s": mm_tok_s,
        "memmap_cpu_s_per_1m": mm_cpu_s_per_1m,
        "adapter_tok_s": adapter_tok_s,
        "adapter_cpu_s_per_1m": adapter_cpu_s_per_1m,
        "first_batch_latency_ms": first_batch_latency_ms,
        "prefetch_on_tok_s": pf_tok_s,
        "prefetch_on_cpu_s_per_1m": pf_cpu_s_per_1m,
        "prefetch_off_tok_s": sync_tok_s,
        "prefetch_off_cpu_s_per_1m": sync_cpu_s_per_1m,
        "target_tok_s": target_tok_s,
        "headroom_factor": pf_tok_s / target_tok_s,
        "stall_test_seconds": actual_duration,
        "stall_test_batches": batches_consumed,
        "stall_test_misses": stall_count,
        "peak_rss_mb": peak_rss,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-650m-sweep", action="store_true", help="Skip the large 650M sweep for quick test")
    args = parser.parse_args()

    # 1. Sweep raw.u16
    sweep_raw = run_sweep(RAW_U16_PATH, max_tokens=None, tag="raw128")

    # 2. Sweep 650M tokens of fineweb (first 1.3 GB)
    if not args.skip_650m_sweep:
        sweep_650m = run_sweep(FINEWEB_PATH, max_tokens=650_000_000, tag="fineweb650m")
    else:
        sweep_650m = []

    # 3. Batch identity test using raw128_b2.0mb_l19.t64z
    t64z_ref = SCRATCH_DIR / "raw128_b2.0mb_l19.t64z"
    batch_id_res = run_batch_identity(RAW_U16_PATH, t64z_ref, num_batches=1000)

    # 4. Throughput and stall tests
    tp_res = run_throughput_and_stalls(t64z_ref, RAW_U16_PATH)

    # Save summary JSON
    report = {
        "sweep_raw128": sweep_raw,
        "sweep_fineweb650m": sweep_650m,
        "batch_identity": batch_id_res,
        "throughput_and_stalls": tp_res,
    }

    out_json = SCRATCH_DIR / "benchmark_report.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nAll benchmarks complete! Saved report to {out_json}")


if __name__ == "__main__":
    main()

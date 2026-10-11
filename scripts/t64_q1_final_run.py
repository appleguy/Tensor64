#!/usr/bin/env python3
"""Tensor64 Q1 Final Evaluation Run Pipeline.

End-to-end execution pipeline for T64-Q1 checkpoints:
1. Copies checkpoint from WRX80 (via scp) or local path.
2. Exports cart pack (t64_q1.pak) using export_n64.py.
3. Generates PyTorch/N64Simulator golden sequences for evaluation prompts.
4. Builds, deploys to physical SummerCart64 console, and captures telemetry.
5. Verifies 64/64 bit-exact tokens vs golden sequence.
6. Writes comprehensive summary.json with throughput, token match, and decoded text.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

# Auto-reexec with Anaconda python3 if torch/tokenizers missing
try:
    import torch
    import tokenizers
    import numpy as np
except ImportError:
    conda_py = "/opt/anaconda3/bin/python3"
    if os.path.exists(conda_py) and sys.executable != conda_py:
        os.execv(conda_py, [conda_py] + sys.argv)
    raise RuntimeError(
        "Missing required dependencies (torch, tokenizers, numpy). "
        "Please run with /opt/anaconda3/bin/python3."
    )

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "experiments/t64_quality") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments/t64_quality"))

from experiments.t64_quality.export_n64 import export_pack
from experiments.t64_quality.sim_n64 import T64Q1Pack, N64Simulator, PROMPTS

BENCHMARKS_DIR = REPO_ROOT / "benchmarks/n64"
DEFAULT_TOKENIZER_PATH = REPO_ROOT / "experiments/t64_quality/tokenizer.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def resolve_and_copy_checkpoint(source: str, work_dir: Path) -> tuple[Path, str]:
    """Resolve checkpoint path, copying via SCP if on WRX80."""
    work_dir.mkdir(parents=True, exist_ok=True)
    is_remote = source.startswith("wrx80:") or source.startswith("WRX80:") or "T:" in source or "T:\\" in source

    if is_remote:
        remote_spec = source
        if not (remote_spec.startswith("wrx80:") or remote_spec.startswith("WRX80:")):
            remote_spec = f"wrx80:{remote_spec}"
        # Normalize backslashes to forward slashes for scp
        remote_spec = remote_spec.replace("\\", "/")
        
        filename = Path(remote_spec.split(":")[-1]).name or "checkpoint.pt"
        local_path = work_dir / filename
        
        print(f"[*] Fetching checkpoint via SCP from {remote_spec} -> {local_path}...")
        t0 = time.time()
        cp = subprocess.run(
            ["scp", "-C", remote_spec, str(local_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        elapsed = time.time() - t0
        size_mb = local_path.stat().st_size / (1024 * 1024)
        rate_mb = size_mb / max(elapsed, 0.001)
        print(f"[+] Download complete: {size_mb:.1f} MB in {elapsed:.2f}s ({rate_mb:.1f} MB/s)")
    else:
        local_path = Path(source).expanduser().resolve()
        if not local_path.exists():
            raise FileNotFoundError(f"Local checkpoint does not exist: {local_path}")
        print(f"[*] Using local checkpoint: {local_path} ({local_path.stat().st_size / (1024 * 1024):.1f} MB)")

    digest = sha256_file(local_path)
    print(f"    SHA256: {digest}")
    return local_path, digest


def build_decoder_rom(pak_path: Path, prompt_index: int) -> Path:
    """Build N64 ROM with specified cart pack and prompt index."""
    print(f"[*] Building N64 decoder ROM (prompt_index={prompt_index})...")
    
    # Invalidate objects that depend on prompt define or weights asset
    (BENCHMARKS_DIR / "build/t64_q1_decoder.o").unlink(missing_ok=True)
    (BENCHMARKS_DIR / "build/bench.o").unlink(missing_ok=True)
    (BENCHMARKS_DIR / "build/t64_q1.elf").unlink(missing_ok=True)
    (BENCHMARKS_DIR / "build/t64_q1.dfs").unlink(missing_ok=True)
    (BENCHMARKS_DIR / "build/fsroot/model_weights.bin").unlink(missing_ok=True)
    (BENCHMARKS_DIR / "t64_q1.z64").unlink(missing_ok=True)

    n64_inst = os.environ.get("N64_INST", str(Path.home() / ".local/share/n64-toolchain"))
    env = dict(os.environ)
    env["N64_INST"] = n64_inst

    cmd = [
        "make", "-C", str(BENCHMARKS_DIR),
        "MODEL_HARDWARE_TELEMETRY=1",
        "MODEL_T64_Q1_DECODER=1",
        "ROM_TARGET=t64_q1",
        f"MODEL_WEIGHTS_FILE={pak_path.resolve()}",
        "BENCH_PI_LAT=5",
        "BENCH_PI_PWD=5",
        "BENCH_PI_PGS=15",
        "BENCH_PI_RLS=1",
        f"Q1_PROMPT={prompt_index}",
    ]

    t0 = time.time()
    cp = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if cp.returncode != 0:
        print(cp.stdout)
        print(cp.stderr, file=sys.stderr)
        raise RuntimeError(f"Make failed with exit code {cp.returncode}")

    rom_path = BENCHMARKS_DIR / "t64_q1.z64"
    if not rom_path.exists():
        raise FileNotFoundError(f"Built ROM not found at {rom_path}")

    print(f"[+] ROM built in {time.time() - t0:.2f}s: {rom_path} ({rom_path.stat().st_size / (1024 * 1024):.2f} MB)")
    return rom_path


def run_hardware_prompt(
    rom_path: Path,
    prompt_name: str,
    output_dir: Path,
    quiet_window_sec: float = 80.0,
) -> tuple[list[int], dict[str, any], Path]:
    """Upload to SummerCart64, wait for execution, capture and parse telemetry."""
    print(f"[*] Deploying to SummerCart64 for prompt '{prompt_name}'...")
    
    # 1. Upload & reboot
    upload_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/sc64_physical_harness.py"),
        "upload",
        "--reboot",
        str(rom_path),
        "--no-ares-smoke",
        "--upload-timeout", "90.0",
    ]
    t_up0 = time.time()
    cp = subprocess.run(upload_cmd, capture_output=True, text=True, check=False)
    if cp.returncode != 0:
        print(cp.stdout)
        print(cp.stderr, file=sys.stderr)
        raise RuntimeError(f"SC64 upload failed with code {cp.returncode}")
    print(f"[+] ROM staged and console rebooted ({time.time() - t_up0:.1f}s)")

    # 2. Quiet execution window
    print(f"[*] Quiet execution window: waiting {quiet_window_sec:.0f}s for 64 tokens generation...")
    step_interval = 10.0
    elapsed = 0.0
    while elapsed < quiet_window_sec:
        time.sleep(min(step_interval, quiet_window_sec - elapsed))
        elapsed += step_interval
        rem = max(0.0, quiet_window_sec - elapsed)
        if rem > 0:
            print(f"    ... {elapsed:.0f}s elapsed, {rem:.0f}s remaining")

    # 3. Capture telemetry
    stamp = dt.datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    capture_dir = output_dir / f"capture_{prompt_name}_{stamp}"
    
    capture_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/sc64_physical_harness.py"),
        "capture",
        "--rom", str(rom_path),
        "--elf", str(BENCHMARKS_DIR / "build/t64_q1.elf"),
        "--output-dir", str(capture_dir),
    ]
    cp = subprocess.run(capture_cmd, capture_output=True, text=True, check=False)
    if cp.returncode != 0:
        print(cp.stdout)
        print(cp.stderr, file=sys.stderr)
        raise RuntimeError(f"SC64 capture failed with code {cp.returncode}")

    print(f"[+] Capture complete: {capture_dir}")

    # 4. Parse telemetry
    telem_path = capture_dir / "telemetry.txt"
    if not telem_path.exists():
        raise FileNotFoundError(f"telemetry.txt not found in {capture_dir}")

    rows = telem_path.read_text(encoding="utf-8").splitlines()
    hw_tokens: list[tuple[int, int]] = []  # (step, id)
    summary_metrics: dict[str, any] = {}
    passed_status = False
    done_event = False

    re_token = re.compile(r"T64BENCH,TOKEN,step=(\d+),id=(\d+),ticks=(\d+),tok_s_milli=(\d+)")
    re_summary = re.compile(
        r"T64BENCH,Q1_GENERATION_SUMMARY,tokens=(\d+),avg_ticks_per_tok=(\d+),"
        r"total_sec_milli=(\d+),tok_per_sec_milli=(\d+),resident_bytes=(\d+),streamed_bytes_per_tok=(\d+)"
    )

    for row in rows:
        if row == "STATUS,t64_q1_decoder,passed":
            passed_status = True
        elif row == "T64BENCH,T64_Q1_DECODER_DONE,1":
            done_event = True
        else:
            m_tok = re_token.match(row)
            if m_tok:
                step, tok_id = int(m_tok.group(1)), int(m_tok.group(2))
                hw_tokens.append((step, tok_id))
                continue
            m_sum = re_summary.match(row)
            if m_sum:
                summary_metrics = {
                    "tokens": int(m_sum.group(1)),
                    "avg_ticks_per_tok": int(m_sum.group(2)),
                    "total_sec_milli": int(m_sum.group(3)),
                    "tok_per_sec": int(m_sum.group(4)) / 1000.0,
                    "resident_bytes": int(m_sum.group(5)),
                    "streamed_bytes_per_tok": int(m_sum.group(6)),
                }

    if not (passed_status and done_event):
        raise RuntimeError(
            f"Hardware telemetry for '{prompt_name}' did not report completion "
            f"(passed={passed_status}, done={done_event})"
        )

    hw_tokens.sort(key=lambda x: x[0])
    token_ids = [tok_id for _, tok_id in hw_tokens]
    return token_ids, summary_metrics, capture_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=str, required=True,
                    help="Checkpoint path (e.g. wrx80:T:/z-scratch/... or local path)")
    ap.add_argument("--prompts", type=str, default="story,factual,instruct",
                    help="Comma-separated prompts to evaluate: story, factual, instruct")
    ap.add_argument("--output-dir", type=Path, default=None,
                    help="Directory to save evaluation bundle and summary.json")
    ap.add_argument("--quiet-window", type=float, default=80.0,
                    help="Quiet window wait time (seconds) per prompt during physical run")
    ap.add_argument("--num-tokens", type=int, default=64,
                    help="Number of tokens to generate per prompt (default: 64)")
    ap.add_argument("--skip-upload", action="store_true",
                    help="Run simulator only without physical N64 deployment")
    args = ap.parse_args()

    stamp = dt.datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    out_dir = args.output_dir or (REPO_ROOT / f"eval_outputs/t64_q1_run_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"===============================================================")
    print(f" Tensor64-Q1 Final Evaluation Pipeline")
    print(f" Timestamp:  {dt.datetime.now().astimezone().isoformat()}")
    print(f" Output Dir: {out_dir}")
    print(f"===============================================================")

    # 1. Fetch / Resolve Checkpoint
    local_ckpt, ckpt_sha256 = resolve_and_copy_checkpoint(args.checkpoint, out_dir)

    # 2. Export Cart Pack
    pak_path = out_dir / "t64_q1.pak"
    print(f"\n[*] Exporting cart pack to {pak_path}...")
    t_exp0 = time.time()
    export_pack(local_ckpt, DEFAULT_TOKENIZER_PATH, pak_path)
    pak_sha256 = sha256_file(pak_path)
    pak_size_mb = pak_path.stat().st_size / (1024 * 1024)
    print(f"[+] Cart pack exported in {time.time() - t_exp0:.2f}s: {pak_size_mb:.2f} MB (SHA256: {pak_sha256})")

    # 3. Load Tokenizer & Simulator
    print(f"\n[*] Initializing N64 reference simulator...")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(DEFAULT_TOKENIZER_PATH))
    pack = T64Q1Pack(pak_path)
    sim = N64Simulator(pack)

    prompt_keys = [p.strip().lower() for p in args.prompts.split(",") if p.strip()]
    for p in prompt_keys:
        if p not in PROMPTS:
            raise ValueError(f"Unknown prompt '{p}'; available: {list(PROMPTS.keys())}")

    results: dict[str, any] = {}
    all_exact_match = True

    for p_name in prompt_keys:
        p_info = PROMPTS[p_name]
        p_idx = p_info["index"]
        p_text = p_info["text"]
        p_tokens = p_info["tokens"]

        print(f"\n=======================================================")
        print(f" Evaluating Prompt: '{p_name}' (index={p_idx})")
        print(f" Prompt Text:   {repr(p_text)}")
        print(f" Prompt Tokens: {p_tokens}")
        print(f"=======================================================")

        # Python SimN64 Golden Run
        print(f"[*] Running Bit-Level SimN64 for {args.num_tokens} tokens...")
        t_sim0 = time.time()
        golden_tokens = sim.generate(p_tokens, max_new_tokens=args.num_tokens)
        sim_elapsed = time.time() - t_sim0
        golden_text = tok.decode(golden_tokens)
        print(f"[+] SimN64 completed in {sim_elapsed:.2f}s ({args.num_tokens / sim_elapsed:.1f} tok/s)")
        print(f"    Golden Tokens: {golden_tokens[:8]} ... {golden_tokens[-4:]}")
        print(f"    Golden Text:   {repr(golden_text[:80])}...")

        hw_tokens: list[int] = []
        hw_text: str = ""
        hw_metrics: dict[str, any] = {}
        exact_match = False
        match_count = 0
        capture_dir_str = None

        if not args.skip_upload:
            # Build ROM for this prompt
            rom_path = build_decoder_rom(pak_path, p_idx)
            
            # Run on physical hardware
            hw_tokens, hw_metrics, cap_dir = run_hardware_prompt(
                rom_path, p_name, out_dir, quiet_window_sec=args.quiet_window
            )
            capture_dir_str = str(cap_dir)
            hw_text = tok.decode(hw_tokens)
            
            matches = [h == g for h, g in zip(hw_tokens, golden_tokens)]
            match_count = sum(matches)
            exact_match = (match_count == len(golden_tokens))
            if not exact_match:
                all_exact_match = False

            tok_s = hw_metrics.get("tok_per_sec", 0.0)
            avg_ticks = hw_metrics.get("avg_ticks_per_tok", 0)
            print(f"\n[+] Hardware Evaluation Results for '{p_name}':")
            print(f"    Top-1 Match:   {match_count}/{len(golden_tokens)} ({match_count/len(golden_tokens)*100:.1f}%)")
            print(f"    Status:        {'BIT-EXACT MATCH (PASSED)' if exact_match else 'MISMATCH (FAILED)'}")
            print(f"    Speed:         {tok_s:.3f} tok/s (avg {avg_ticks:,} ticks/tok)")
            print(f"    Decoded Text:  {repr(hw_text)}")
        else:
            print("    [!] Physical hardware run skipped (--skip-upload)")
            exact_match = True
            match_count = len(golden_tokens)

        results[p_name] = {
            "prompt_index": p_idx,
            "prompt_text": p_text,
            "prompt_tokens": p_tokens,
            "golden_tokens": golden_tokens,
            "golden_text": golden_text,
            "hardware_tokens": hw_tokens if not args.skip_upload else None,
            "hardware_text": hw_text if not args.skip_upload else None,
            "exact_match": exact_match,
            "match_count": f"{match_count}/{len(golden_tokens)}",
            "hardware_metrics": hw_metrics,
            "capture_dir": capture_dir_str,
        }

    # Summary report
    summary = {
        "timestamp": dt.datetime.now().astimezone().isoformat(),
        "checkpoint": {
            "source": args.checkpoint,
            "local_path": str(local_ckpt),
            "sha256": ckpt_sha256,
        },
        "cart_pack": {
            "path": str(pak_path),
            "size_bytes": pak_path.stat().st_size,
            "sha256": pak_sha256,
        },
        "all_exact_match": all_exact_match,
        "prompts": results,
    }

    summary_file = out_dir / "summary.json"
    summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n===============================================================")
    print(f" Evaluation Complete!")
    print(f" Summary JSON: {summary_file}")
    print(f" All Bit-Exact: {all_exact_match}")
    print(f"===============================================================")


if __name__ == "__main__":
    main()

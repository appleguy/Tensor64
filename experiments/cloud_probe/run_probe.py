#!/usr/bin/env python3
"""Launch one fixed 100-step cloud probe or a deliberately tiny CPU smoke.

No provider client, credentials, network calls, or uploads are implemented here.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARCH = {
    "core_resident": True, "d_model": 512, "head_dim": 64,
    "kv_share_loops": True, "loops": 4, "n_groups": 1,
    "n_heads": 8, "n_kv_heads": 2, "n_physical_layers": 3,
    "shared_ffn_hidden": 1024, "use_engram": False, "use_moe": False,
    "engram_after_step": 0,
    "engram_v2": {"orders": [2, 3], "heads": 4, "d_head": 64,
                  "rows": [147456, 245760], "table_bits": 4, "seed": 0},
}


def gpu_snapshot() -> dict | None:
    try:
        p = subprocess.run([
            "nvidia-smi", "--query-gpu=name,clocks.gr,clocks.mem,power.draw,power.limit",
            "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    lines = [x.strip() for x in p.stdout.splitlines() if x.strip()]
    if not lines:
        return None
    row = [v.strip() for v in lines[0].split(",")]
    keys = ["name", "graphics_clock_mhz", "memory_clock_mhz", "power_draw_w", "power_limit_w"]
    return dict(zip(keys, row))


def verify_bins(data_dir: Path, smoke: bool) -> dict:
    required = [data_dir / "train_fineweb.bin", data_dir / "val_fineweb.bin"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    tr = np.memmap(required[0], dtype=np.uint16, mode="r")
    va = np.memmap(required[1], dtype=np.uint16, mode="r")
    min_tokens = 64 * 16 if smoke else 100 * 64 * 256 * 8
    # exact-size registered bins (100*64*256*8 tokens) must pass: the original +3 margin rejected them on the first cloud launch
    if len(tr) < min_tokens or len(va) < 1024:
        raise ValueError("token bins are too short for the selected mode")
    max_token = max(int(tr.max()), int(va.max()))
    if max_token >= 8192:
        raise ValueError(f"token ID {max_token} exceeds the frozen 8K vocabulary")
    manifest = data_dir / "token_manifest.json"
    return {"train_tokens_available": len(tr), "val_tokens_available": len(va),
            "max_token_id": max_token,
            "manifest": json.loads(manifest.read_text()) if manifest.exists() else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="3 CPU steps with tiny batch/sequence; never for cloud result")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.smoke and args.device != "cpu":
        ap.error("--smoke requires --device cpu")
    if not args.smoke and args.device != "cuda":
        ap.error("the registered 100-step probe requires CUDA")
    data = args.data_dir.resolve()
    tokenizer = args.tokenizer.resolve()
    token_check = verify_bins(data, args.smoke)
    for name in ("val_tinystories.bin", "val_instruct.bin"):
        p = data / name
        if not p.exists():
            p.symlink_to(data / "val_fineweb.bin")

    steps = 3 if args.smoke else 100
    batch, accum, seq = (1, 1, 16) if args.smoke else (64, 8, 256)
    run_dir = args.output_json.resolve().parent / "_training_temporary"
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    cmd = [sys.executable, "-m", "experiments.cloud_probe.train_t64cs",
           "--data-dir", str(data), "--tokenizer", str(tokenizer),
           "--save-dir", str(run_dir), "--steps", str(steps),
           "--batch-size", str(batch), "--grad-accum", str(accum),
           "--seq-len", str(seq), "--lr", "0.0006", "--lr-schedule", "wsd",
           "--wsd-cooldown-frac", "0.1", "--warmup", "20" if not args.smoke else "1",
           "--weight-decay", "0.1", "--mix", "fineweb=1.0,tinystories=0,instruct=0,persona=0",
           "--qat-start-frac", "0.85", "--qat-bits", "4",
           "--arch", json.dumps(ARCH, separators=(",", ":")),
           "--log-every", "10" if not args.smoke else "1", "--val-every", str(steps),
           "--val-seqs", "4" if args.smoke else "16", "--ckpt-every", str(steps),
           "--seed", "1996", "--device", args.device, "--no-persona-eval", "--no-resume"]
    cmd += ["--compile", "off" if args.smoke else "model"]
    env = os.environ.copy()
    env.update({"PYTHONUNBUFFERED": "1", "TORCHINDUCTOR_CACHE_DIR": str(run_dir / "inductor_cache"),
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    if args.smoke:
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"

    started = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=REPO, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, bufsize=1)
    steps_out: list[dict] = []
    checkpoints: list[dict] = []
    first_step_seconds = None
    compile_seconds = 0.0
    gpu_samples = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\n")
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            record = None
        if isinstance(record, dict) and record.get("metric") == "step_timing":
            steps_out.append(record)
        elif isinstance(record, dict) and "loss" in record and "grad_norm" in record:
            checkpoints.append(record)
            sample = gpu_snapshot()
            if sample:
                sample["step"] = record.get("step")
                gpu_samples.append(sample)
        match = re.search(r"\[\*\] first_step_seconds=([0-9.]+)", line)
        if match:
            first_step_seconds = float(match.group(1))
        match = re.search(r"\[\*\] compile_backend_seconds=([0-9.]+)", line)
        if match:
            compile_seconds = float(match.group(1))
        if line.startswith("Traceback") or line.startswith("RuntimeError:") or line.startswith("ValueError:"):
            print(line, file=sys.stderr)
        if line.startswith("[+] Training complete"):
            print(line)
    exit_code = proc.wait()
    total_seconds = time.perf_counter() - started
    if exit_code:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise SystemExit(f"trainer failed with exit code {exit_code}")
    if len(steps_out) != steps:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise SystemExit(f"expected {steps} step timing records, got {len(steps_out)}")

    try:
        import torch
        torch_version = torch.__version__
        cuda_version = torch.version.cuda
    except Exception:
        torch_version = cuda_version = None
    allocated_values = [r.get("gpu_peak_gb") for r in checkpoints if r.get("gpu_peak_gb") is not None]
    reserved_values = [r.get("gpu_peak_reserved_gb") for r in checkpoints if r.get("gpu_peak_reserved_gb") is not None]
    allocated_gb = max(allocated_values) if allocated_values else None
    reserved_gb = max(reserved_values) if reserved_values else None
    result = {
        "schema": "tensor64-cloud-probe-metrics-v1", "steps": steps,
        "tokens_per_optimizer_step": batch * accum * seq,
        "seed": 1996, "fresh_init": True, "compile": "off" if args.smoke else "model",
        "device": args.device, "torch_version": torch_version, "cuda_version": cuda_version,
        "first_step_seconds": first_step_seconds, "compile_backend_seconds": compile_seconds,
        "total_training_seconds": round(total_seconds, 3),
        "peak_allocated_gb": round(allocated_gb, 3) if allocated_gb is not None else None,
        "peak_reserved_gb": round(reserved_gb, 3) if reserved_gb is not None else None,
        "gpu": gpu_snapshot(), "gpu_samples_at_log_steps": gpu_samples,
        "step_timings": steps_out, "loss_grad_norm_log_every_10": checkpoints,
        "token_validation": {k: v for k, v in token_check.items() if k != "manifest"},
        "token_manifest": token_check.get("manifest"),
        "argv": cmd,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(run_dir, ignore_errors=True)
    print(json.dumps({"output_json": str(args.output_json), "steps": steps,
                      "size_bytes": args.output_json.stat().st_size}))


if __name__ == "__main__":
    main()

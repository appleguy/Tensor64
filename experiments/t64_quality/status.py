"""Status polling script for T64-Q1 training runs.

Reads progress.json and prints the last evaluation line, tokens/sec, and ETA.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Poll T64-Q1 training status")
    parser.add_argument(
        "--progress-file",
        type=Path,
        default=Path("checkpoints/t64q1/progress.json"),
        help="Path to progress.json",
    )
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    if not args.progress_file.exists():
        print(f"Status: Waiting for run to start or no progress file found at {args.progress_file}")
        sys.exit(0)

    try:
        with open(args.progress_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error reading progress file: {e}")
        sys.exit(1)

    step = data.get("step", 0)
    total_steps = data.get("total_steps", 0)
    pct = data.get("percent_complete", 0.0)
    tok_s = data.get("tokens_per_sec", 0.0)
    tok_seen = data.get("tokens_seen", 0)
    is_qat = data.get("is_qat", False)
    fw_nll = data.get("val_nll_fineweb", 0.0)
    ts_nll = data.get("val_nll_tinystories", 0.0)
    ins_nll = data.get("val_nll_instruct", 0.0)
    sim_nll = data.get("val_nll_simulated_n64", 0.0)
    uniq = data.get("unique_top1_4096", 0)
    eta_h = data.get("eta_hours", 0.0)
    elapsed_h = data.get("elapsed_hours", 0.0)
    ts = data.get("timestamp", "")
    sample = data.get("sample_generation", "").replace("\n", " ")
    if len(sample) > 90:
        sample = sample[:87] + "..."

    status_line = (
        f"[{ts}] Step {step:,}/{total_steps:,} ({pct:.1f}%) | "
        f"QAT: {'ON' if is_qat else 'OFF'} | "
        f"Val NLL: FW={fw_nll:.3f} TS={ts_nll:.3f} INS={ins_nll:.3f} (SimN64={sim_nll:.3f}) | "
        f"Uniq: {uniq}/4096 | "
        f"{tok_s:,.0f} tok/s | "
        f"ETA: {eta_h:.2f}h (Elapsed: {elapsed_h:.2f}h)"
    )
    print(status_line)
    if sample:
        print(f"Sample: \"{sample}\"")


if __name__ == "__main__":
    main()

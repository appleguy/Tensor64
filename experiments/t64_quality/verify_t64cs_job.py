#!/usr/bin/env python3
"""Cheap, strict postcondition check for a T64-CS queued training job.

No torch import; this can run between queued GPU jobs without allocating VRAM.
Use on a *finished* run only. A missing final checkpoint is never success.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


class JobVerificationError(ValueError):
    pass


def job_spec(job_file: Path) -> tuple[Path, int, int]:
    script = job_file.read_text(encoding="utf-8-sig")
    def flag(name: str, *, default: str | None = None) -> str:
        # The queued .cmd files use simple, unquoted paths without spaces.
        match = re.search(r"(?:^|\s)--" + re.escape(name) + r'\s+(?:"([^"]+)"|(\S+))', script)
        if match:
            return match.group(1) or match.group(2)
        if default is not None:
            return default
        raise JobVerificationError(f"{job_file}: missing --{name}")
    run_dir = Path(flag("save-dir"))
    if not run_dir.is_absolute():
        raise JobVerificationError(f"{job_file}: save directory must be absolute")
    steps = int(flag("steps"))
    tokens = steps * int(flag("batch-size", default="32")) * int(flag("seq-len", default="256")) * int(flag("grad-accum", default="1"))
    if steps <= 0 or tokens <= 0:
        raise JobVerificationError("invalid steps or token count")
    return run_dir, steps, tokens


def verify_final(job_file: Path) -> dict:
    run_dir, steps, tokens = job_spec(job_file)
    for name in ("run_meta.json", "progress.json", "progress.jsonl", "latest.pt", "final.pt"):
        p = run_dir / name
        if not p.is_file() or p.stat().st_size < (1024 if name.endswith(".pt") else 2):
            raise JobVerificationError(f"{p}: absent or too small")
    progress = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
    if progress.get("step") != steps or progress.get("tokens_seen") != tokens:
        raise JobVerificationError(f"{run_dir}: progress step/tokens {progress.get('step')}/{progress.get('tokens_seen')} != {steps}/{tokens}")
    last = ""
    with (run_dir / "progress.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                last = line
    if not last:
        raise JobVerificationError(f"{run_dir}: empty progress.jsonl")
    tail = json.loads(last)
    if tail.get("step") != steps or tail.get("checkpoint") != "final.pt":
        raise JobVerificationError(f"{run_dir}: no final checkpoint in last progress record")
    for name in ("val_nll_fineweb", "val_nll_tinystories", "val_nll_instruct"):
        if not isinstance(tail.get(name), (int, float)):
            raise JobVerificationError(f"{run_dir}: missing final {name}")
    metadata = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    if str(metadata.get("args", {}).get("steps")) != str(steps):
        raise JobVerificationError(f"{run_dir}: run_meta steps mismatch")
    return {"run_dir": str(run_dir), "steps": steps, "tokens": tokens, "checkpoint": str(run_dir / "final.pt"), "passed": True}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", type=Path, required=True)
    args = ap.parse_args()
    try:
        print(json.dumps(verify_final(args.job), sort_keys=True))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        ap.exit(1, f"FAIL: {exc}\n")


if __name__ == "__main__":
    main()

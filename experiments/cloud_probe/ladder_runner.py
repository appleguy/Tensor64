#!/usr/bin/env python3
"""Pod-side runner for the cloud capacity ladder (stage 2 of the 2026-10-20 RunPod selector).

Reads experiments/cloud_probe/capacity_ladder_v1.json (arm argv are used verbatim), runs the named arms one after
another with the pre-stated kill rules from docs/research_notes/2026-10-20_cloud_capacity_ladder_specs_v1.md and
exports only final.pt, progress.jsonl, run_meta.json and the stdout log per arm.

  python -m experiments.cloud_probe.ladder_runner --arms X0_ctrl_s1996,C1_engram12x            # real runs
  python -m experiments.cloud_probe.ladder_runner --arms all --smoke 30                       # stack smoke, no export

Kill rules (real runs): non-finite loss/grad norm at any step; peak allocated >= 23 GB; marginal tok/s (median of the last
100 step timings) below the arm's floor for two consecutive checks after step 200; wall timeout per arm. Smoke runs keep the
non-finite and memory rules and a 15 min timeout, shrink steps/val/checkpoint to N and never touch /workspace/export.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

# arm -> (floor tok/s after step 200 = about half the expected rate, wall timeout minutes)
LIMITS = {
    "X0_ctrl_s1996": (150_000, 60),
    "X0_ctrl_s1997": (150_000, 60),
    "C1_engram12x": (150_000, 65),
    "C2_moe32x512": (60_000, 110),
    "C3_pingpong2x2": (150_000, 65),
    "C4_ffn1344": (150_000, 65),
}
MEM_KILL_GB = 23.0
SMOKE_TIMEOUT_MIN = 15
TOK_PER_STEP = 64 * 8 * 256


def _override(argv: list[str], flag: str, value: str) -> list[str]:
    out = list(argv)
    out[out.index(flag) + 1] = value
    return out


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def run_arm(arm: dict, spec: dict, export_root: Path, smoke: int, work: Path) -> dict:
    name = arm["name"]
    argv = list(arm["argv"])
    argv[0] = sys.executable
    run_dir = work / ("smoke" if smoke else "runs") / name
    argv = _override(argv, "--save-dir", str(run_dir))
    if smoke:
        for flag, val in (("--steps", smoke), ("--val-every", smoke), ("--ckpt-every", smoke), ("--val-seqs", 256)):
            argv = _override(argv, flag, str(val))
    floor, timeout_min = LIMITS[name]
    if smoke:
        timeout_min = SMOKE_TIMEOUT_MIN
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    log_path = run_dir / "stdout.log"
    env = dict(os.environ)
    env.update({k: v.replace("<arm>", name) for k, v in spec["env"].items()})
    t0 = time.time()
    proc = subprocess.Popen(argv, cwd=spec["cwd"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, start_new_session=True)
    kill_reason: list[str] = []

    def kill(reason: str) -> None:
        if not kill_reason:
            kill_reason.append(reason)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    timer = threading.Timer(timeout_min * 60, kill, args=(f"timeout {timeout_min} min",))
    timer.start()
    step_secs: list[float] = []
    last_step, peak_gb, slow_checks, last_val = 0, 0.0, 0, None
    compile_s = first_s = None
    with log_path.open("w", encoding="utf-8") as log:
        for line in proc.stdout:  # type: ignore[union-attr]
            log.write(line)
            log.flush()
            line = line.strip()
            if "first_step_seconds=" in line:
                first_s = float(line.split("first_step_seconds=")[1].split()[0])
            if not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("metric") == "step_timing":
                step_secs.append(rec["step_seconds"])
                last_step = rec["step"]
                if last_step > 200 and last_step % 100 == 0:
                    rate = TOK_PER_STEP / statistics.median(step_secs[-100:])
                    slow_checks = slow_checks + 1 if rate < floor else 0
                    if slow_checks >= 2 and not smoke:
                        kill(f"marginal {rate:,.0f} tok/s below floor {floor:,} twice at step {last_step}")
                continue
            for key in ("loss", "grad_norm"):
                if key in rec and not _finite(rec[key]):
                    kill(f"non-finite {key} at step {rec.get('step')}")
            if rec.get("gpu_peak_gb"):
                peak_gb = max(peak_gb, rec["gpu_peak_gb"])
                if rec["gpu_peak_gb"] >= MEM_KILL_GB:
                    kill(f"peak allocated {rec['gpu_peak_gb']} GB >= {MEM_KILL_GB}")
            if "val_nll" in rec or "val_nll_fineweb" in rec:
                last_val = {k: v for k, v in rec.items() if k.startswith("val")}
    rc = proc.wait()
    timer.cancel()
    steady = step_secs[19:80] or step_secs[1:]
    summary = {
        "arm": name, "rc": rc, "kill_reason": kill_reason[0] if kill_reason else None, "smoke_steps": smoke or None,
        "wall_s": round(time.time() - t0, 1), "last_step": last_step, "peak_alloc_gb": peak_gb,
        "first_step_s": first_s, "steady_median_step_s_20_80": round(statistics.median(steady), 5) if steady else None,
        "steady_tok_s_20_80": round(TOK_PER_STEP / statistics.median(steady)) if steady else None,
        "last_val": last_val, "finished": (run_dir / "final.pt").exists(),
    }
    (run_dir / "arm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not smoke:
        out = export_root / name
        out.mkdir(parents=True, exist_ok=True)
        for f in ("progress.jsonl", "run_meta.json", "stdout.log", "arm_summary.json"):
            if (run_dir / f).exists():
                shutil.copy2(run_dir / f, out / f)
        if rc == 0 and (run_dir / "final.pt").exists():
            shutil.copy2(run_dir / "final.pt", out / "final.pt")
            (out / "DONE").write_text(datetime_now())
        (run_dir / "latest.pt").unlink(missing_ok=True)  # optimizer state is ~3x final.pt; keep the disk free
        shutil.rmtree(Path(env["TORCHINDUCTOR_CACHE_DIR"]), ignore_errors=True)
    return summary


def datetime_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(Path(__file__).with_name("capacity_ladder_v1.json")))
    ap.add_argument("--arms", required=True, help="comma-separated arm names or 'all'")
    ap.add_argument("--smoke", type=int, default=0, help="N: run N steps per arm as a stack smoke, no export")
    ap.add_argument("--export-dir", default="/workspace/export")
    ap.add_argument("--work-dir", default="/workspace", help="parent of runs/ and smoke/")
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    by_name = {a["name"]: a for a in spec["arms"]}
    names = list(by_name) if args.arms == "all" else args.arms.split(",")
    unknown = [n for n in names if n not in by_name]
    if unknown:
        print(f"unknown arms: {unknown}", file=sys.stderr)
        return 2
    export_root = Path(args.export_dir)
    results = []
    for n in names:
        print(f"ARM_START {n} {datetime_now()}", flush=True)
        s = run_arm(by_name[n], spec, export_root, args.smoke, Path(args.work_dir))
        results.append(s)
        print("ARM_END " + json.dumps(s), flush=True)
    if not args.smoke:
        export_root.mkdir(parents=True, exist_ok=True)
        (export_root / "ALL_DONE").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("ALL_DONE", flush=True)
    return 0 if all(r["rc"] == 0 and r["finished"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

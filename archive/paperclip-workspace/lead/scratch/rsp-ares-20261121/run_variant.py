#!/usr/bin/env python3
"""Run one RSP W8 GEMV variant ROM in Ares and report its self-test verdict.

Emulator-only: no console, no SC64, no GPU, no network. Starts exactly one process
(the Ares build it is given) and terminates only that process.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARES = Path("/Applications/ares.app/Contents/MacOS/ares")

TAGS = {
    "control": "W8RSP_ARES_CONTROL",
    "ctrlscalar": "W8RSP_ARES_CTRLSCALAR",
    "foldfix": "W8RSP_ARES_FOLDFIX",
    "w8x64": "W8RSP_ARES_16X64",
    "w8x128": "W8RSP_ARES_8X128",
}


def run(variant: str, timeout_s: int = 180) -> dict:
    rom = HERE / f"rspares-{variant}.z64"
    tag = TAGS[variant]
    if not rom.is_file():
        raise SystemExit(f"missing ROM {rom}")
    if not ARES.is_file():
        raise SystemExit(f"missing Ares {ARES}")

    out = HERE / "ares-out" / variant
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "candidate.z64"
    dst.write_bytes(rom.read_bytes())
    log_path = out / "ares.log"

    with open(log_path, "wb") as f:
        proc = subprocess.Popen(
            [str(ARES), "--system", "Nintendo 64", "--no-file-prompt",
             "--setting", "Audio/Driver=None",
             "--setting", "Video/Driver=Metal",
             "--setting", "Video/Blocking=false",
             "--setting", "Input/Defocus=Block",
             "--setting", "Nintendo64/ExpansionPak=true", str(dst)],
            cwd=out, stdout=f, stderr=subprocess.STDOUT,
        )
        verdict = "TIMEOUT"
        try:
            start = time.monotonic()
            while time.monotonic() - start < timeout_s:
                time.sleep(1)
                text = log_path.read_text(errors="replace")
                if f"T64BENCH,{tag}_DONE" in text:
                    verdict = "RUN_DONE"
                    break
                if "RSP CRASH" in text or "T64BENCH,CRASH" in text:
                    verdict = "RSP_CRASH"
                    break
                if proc.poll() is not None:
                    verdict = "EXIT_EARLY"
                    break
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

    text = log_path.read_text(errors="replace")
    summary = [ln for ln in text.splitlines() if ln.startswith("T64BENCH,")]
    final = next((ln for ln in summary if "verdict=" in ln), None)
    passed = bool(final and final.rstrip().endswith("verdict=PASS") and verdict == "RUN_DONE")
    return {
        "variant": variant,
        "tag": tag,
        "rom": str(rom),
        "rom_sha256": hashlib.sha256(rom.read_bytes()).hexdigest(),
        "ares": str(ARES),
        "ares_log": str(log_path),
        "runner_result": verdict,
        "verdict_line": final,
        "pass": passed,
        "log_markers": summary[-12:],
        "log_lines": len(text.splitlines()),
    }


if __name__ == "__main__":
    variants = sys.argv[1:] or ["control", "w8x64", "w8x128"]
    results = []
    for v in variants:
        r = run(v)
        print(json.dumps(r, indent=2))
        results.append({k: r[k] for k in ("variant", "rom_sha256", "runner_result", "verdict_line", "pass")})
    (HERE / "ARES_RESULTS.json").write_text(json.dumps(results, indent=2) + "\n")
    sys.exit(0 if all(r["pass"] for r in results) else 1)

#!/usr/bin/env python3
"""Run sd_stage_probe under the shared SC64 lock and summarize SD_READ-to-SDRAM staging.

Read-only SD. Captures to /Volumes/NVM/Tensor64-Private/working/sd_stage_probe/captures/<UTC>/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_sd_pi_overlap_physical as base  # noqa: E402
from sc64_lock import sc64_session, require_rom_status  # noqa: E402

PROBE_DIR = ROOT / "benchmarks/n64/sd_stage_probe"
ROM = PROBE_DIR / "sd_stage_probe.z64"
CAPTURE_ROOT = Path("/Volumes/NVM/Tensor64-Private/working/sd_stage_probe/captures")
TPS = 46875000.0
base.DONE_MARKER = "T64BENCH,STG_DONE,"


def parse(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        if "T64BENCH,STG_TRIAL," not in line:
            continue
        rows.append({k: v for k, _, v in (f.partition("=") for f in line.split(",")[2:])})
    return rows


def summarize(text: str) -> dict:
    out: dict = {"cases": {}}
    by: dict[str, list[dict]] = {}
    for r in parse(text):
        by.setdefault(r["case"], []).append(r)
    for case, rs in by.items():
        s = int(rs[0]["sectors"])
        mb = s * 512 / 1e6
        if "total_ticks" in rs[0]:
            t = [int(r["total_ticks"]) / TPS * 1e3 for r in rs]
            out["cases"][case] = {"n": len(rs), "ok": sum(r["ok"] == "1" for r in rs),
                                  "p50_ms": statistics.median(t), "MBps": mb / (statistics.median(t) / 1e3)}
            continue
        busy = [int(r["busy_all_ticks"]) / TPS * 1e3 for r in rs]
        fast = [int(r["fast_dma_ticks"]) / TPS * 1e3 for r in rs if int(r["fast_dma_ticks"])]
        c = {"n": len(rs), "landed": sum(r["landed"] == "1" for r in rs),
             "fast_ok": sum(r["fast_ok"] == "1" for r in rs),
             "issue_p50_ms": statistics.median(int(r["issue_ticks"]) / TPS * 1e3 for r in rs),
             "busy_all_p50_ms": statistics.median(busy), "busy_all_max_ms": max(busy),
             "SD_MBps": mb / (statistics.median(busy) / 1e3)}
        if fast:
            fb = int(rs[0]["fast_dma_bytes"]) / 1e6
            c["pi_dma_p50_ms"] = statistics.median(fast)
            c["pi_dma_MBps"] = fb / (statistics.median(fast) / 1e3)
        out["cases"][case] = c
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--wait-lock", type=float, default=600.0)
    a = ap.parse_args()
    require_rom_status(ROM)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = CAPTURE_ROOT / stamp
    out.mkdir(parents=True, exist_ok=False)
    (out / ROM.name).write_bytes(ROM.read_bytes())
    meta = {"rom_sha256": base.sha256_file(ROM), "started_utc": stamp}
    proc = None
    try:
        with sc64_session("sd-stage-probe physical run", wait_timeout=a.wait_lock,
                          hold_timeout=a.timeout + 120.0, preflight_ping=True,
                          teardown_reboot=True):
            ftdi, serial = base.discover_ports()
            up = subprocess.run([str(base.DEPLOYER), "-p", ftdi, "upload", "--reboot",
                                 "--save-type", "sram", "--no-shadow", str(ROM)],
                                capture_output=True, text=True, timeout=30)
            (out / "upload.log").write_text(up.stdout + up.stderr)
            if up.returncode != 0:
                raise RuntimeError(f"upload failed; see {out / 'upload.log'}")
            proc = subprocess.Popen([str(base.DEPLOYER), "-p", serial, "debug", "--no-writeback"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, bufsize=0)
            try:
                terminal = base.wait_for_guest(proc, a.timeout, out / "guest_usb.log")
            finally:
                base.stop_debug_process(proc)
                proc = None
            meta["terminal_marker"] = terminal
            if not terminal:
                raise TimeoutError(f"no {base.DONE_MARKER} within {a.timeout:g}s")
    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"
        (out / "capture.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"FAILED: {meta['error']}", file=sys.stderr)
        return 1
    finally:
        base.stop_debug_process(proc)
    summ = summarize((out / "guest_usb.log").read_text(errors="replace"))
    meta["summary"] = summ
    (out / "capture.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(summ, indent=1))
    print(f"capture: {out}")
    return 0 if "pass=1" in (meta["terminal_marker"] or "") else 1


if __name__ == "__main__":
    raise SystemExit(main())

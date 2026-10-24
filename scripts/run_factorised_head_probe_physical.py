#!/usr/bin/env python3
"""One guarded run of the factorised head probe ROM: USB debug lines only, no SRAM capture.

Owns the standard SC64 session (lock, preflight, teardown park) through upload and listen;
never polls AUX or SRAM while the guest runs. Writes guest_usb.log, run_receipt.json and
fact_probe_summary.json (per-block medians in ms; rep 0 reported but excluded as cold).
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import select
import shutil
import sys
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import sc64_live as live
from sc64_lock import sc64_session

TICKS_HZ = 46_875_000
LINE = re.compile(r"T64BENCH,FACT_PROBE,block=(\d+),mode=(\d+),rows=(\d+),rank=(\d+),a_ticks=(\d+),requant_ticks=(\d+),"
                  r"b_ticks=(\d+),unpack_ticks=(\d+),invalidate_ticks=(\d+),epilogue_ticks=(\d+),best=(-?\d+),crc32=([0-9a-f]{8})"
                  r"(?:,cinv_ticks=(\d+),cunpack_ticks=(\d+),ccrc32=([0-9a-f]{8}))?")
FIELDS = ("a", "requant", "b", "unpack", "invalidate", "epilogue")
CFIELDS = ("cinv", "cunpack")        # v2 ROM: e2e read path (cached alias, hit-invalidate, e2e unpack_dots); same data as crc32


def listen(proc, timeout, log):
    deadline = time.monotonic() + timeout
    pending, done, crash = "", False, None
    while time.monotonic() < deadline and not done:
        ready, _, _ = select.select([proc.stdout.fileno()], [], [], max(0, min(0.25, deadline - time.monotonic())))
        if not ready:
            if proc.poll() is not None:
                break
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            break
        text = chunk.decode("utf-8", errors="replace")
        log.write(text); log.flush(); print(text, end="", flush=True)
        pending += text
        while "\n" in pending:
            line, pending = pending.split("\n", 1)
            s = line.strip()
            if s.startswith("T64BENCH,FACT_PROBE_DONE"):
                done = True
            if crash is None and s.startswith("T64BENCH,CRASH,"):
                crash = s
                deadline = min(deadline, time.monotonic() + 12.0)
    return done, crash


def summarize(log_path):
    blocks = {}
    for line in log_path.read_text(errors="replace").splitlines():
        m = LINE.search(line)
        if not m:
            continue
        blk, mode, rows, rank, *vals, best, crc, cinv, cunp, ccrc = m.groups()
        d = blocks.setdefault(int(blk), {"mode": int(mode), "rows": int(rows), "rank": int(rank), "reps": []})
        rep = {"crc32": crc, "best": int(best), **{k: int(v) for k, v in zip(FIELDS, vals)}}
        if cinv is not None:
            rep.update({"cinv": int(cinv), "cunpack": int(cunp), "ccrc32": ccrc})
        d["reps"].append(rep)
    out = []
    for blk, d in sorted(blocks.items()):
        reps = d["reps"]; warm = reps[1:] or reps          # rep 0 reported as cold, excluded from medians
        row = {"block": blk, "mode": "factorised" if d["mode"] else "dense", "rows": d["rows"], "rank": d["rank"],
               "n_reps": len(reps), "crc32_values": sorted({r["crc32"] for r in reps})}
        tot = [sum(r[k] for k in FIELDS) for r in warm]
        gemv = [r["a"] + r["requant"] + r["b"] for r in warm]
        extra = [(k, [r[k] for r in warm]) for k in CFIELDS] if "cinv" in warm[0] else []
        if extra:
            row["cached_crc_matches_uncached"] = all(r["ccrc32"] == r["crc32"] for r in reps)
        for name, v in [(k, [r[k] for r in warm]) for k in FIELDS] + [("gemv_path", gemv), ("total", tot)] + extra:
            row[name + "_ms_median"] = round(median(v) / TICKS_HZ * 1e3, 4)
            row[name + "_ms_min"] = round(min(v) / TICKS_HZ * 1e3, 4)
            row[name + "_ms_max"] = round(max(v) / TICKS_HZ * 1e3, 4)
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rom", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--port")
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--wait-lock", type=float, default=0)
    a = p.parse_args()
    if not 0 < a.timeout <= 900:
        raise SystemExit("timeout must be positive and bounded")
    live.guard()
    rom, out = a.rom.resolve(), a.output.resolve()
    rom_sha = hashlib.sha256(rom.read_bytes()).hexdigest()
    if out.exists():
        raise SystemExit("evidence directory is create-only")
    with sc64_session("factorised-head-probe upload/run", wait_timeout=a.wait_lock, hold_timeout=a.timeout + 300.0,
                      preflight_ping=True, teardown_reboot=True):
        proc = None
        receipt = {}
        try:
            out.mkdir(parents=True, exist_ok=False)
            shutil.copyfile(rom, out / rom.name)
            receipt = {"started_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "rom": rom.name,
                       "rom_sha256": rom_sha, "physical_upload_performed": False, "status": "starting",
                       "AUX_or_SRAM_polled_during_execution": False}
            save = lambda: (out / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
            save()
            port = live.choose_port(a.port); receipt["port"] = port
            print("ROM identity verified; SC64 lock held. Uploading " + rom_sha[:12], flush=True)
            cp = live.deployer_cmd(port, ["upload", "--reboot", "--save-type", "sram", "--no-shadow", str(rom)], timeout=180)
            (out / "upload.log").write_text(cp.stdout + cp.stderr); live.print_cp(cp)
            receipt["upload_exit"] = cp.returncode; receipt["physical_upload_performed"] = cp.returncode == 0; save()
            if cp.returncode:
                raise RuntimeError("SC64 upload failed")
            proc = live.debug_process(port)
            with (out / "guest_usb.log").open("w") as log:
                done, crash = listen(proc, a.timeout, log)
            live.terminate_child(proc); proc = None
            receipt["done_line_seen"] = done; receipt["crash_line"] = crash
            summary = summarize(out / "guest_usb.log")
            (out / "fact_probe_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            receipt["status"] = "crash" if crash else ("complete" if done and len(summary) == 9 else "incomplete")
            receipt["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(); save()
            print(json.dumps({"status": receipt["status"], "blocks": len(summary), "evidence": str(out)}, indent=2), flush=True)
        except Exception as e:
            if out.is_dir() and receipt:
                receipt["error"] = str(e)
                if receipt.get("status") == "starting":
                    receipt["status"] = "failed"
                (out / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
            raise
        finally:
            live.terminate_child(proc)


if __name__ == "__main__":
    main()

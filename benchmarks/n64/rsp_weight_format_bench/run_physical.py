#!/usr/bin/env python3
"""Opt-in SC64 capture of the weight-format ROM. Default: dry run, no console I/O.

Only t64-console should pass --execute, under its active lease and priorities.
Raw telemetry and the Tick comparison go outside the Tensor64 checkout.
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
import select
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ROM = HERE / "rsp_weight_format_bench.z64"
EXPECTED = {"BEGIN": 1, "KERNEL": 15, "TILE": 30, "DMA": 15, "PI": 15,
            "DEQUANT": 1, "HANDOFF": 32, "TILEOVERLAP": 12,
            "MPEGTIME": 1, "MPEGIN": 3, "MPEG": 6, "END": 1}
# Four older W4 unpack/MAC kernels are knowingly inexact; their errors are
# evidence, never evidence of success. All new tile-overlap rows MUST be exact.
KNOWN_INEXACT = {"w4_serial", "w4_grouped", "w4_swpipe", "w4_dualfill"}
TILE_CASES = {(mode, d, reps) for mode in ("serial", "burst", "striped")
              for d in (256, 512) for reps in (1, 16)}


def capture_lines(child, sink, seconds):
    counts = {k: 0 for k in EXPECTED}
    legacy_failures = set()
    tile_cases = set()
    unexpected = []
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        ready, _, _ = select.select([child.stdout.fileno()], [], [], 0.25)
        if not ready:
            if child.poll() is not None:
                break
            continue
        line = child.stdout.readline()
        if not line:
            if child.poll() is not None:
                break
            continue
        sink.write(line)
        sink.flush()
        if "T64BENCH,TIMEOUT," in line or "T64BENCH,CRASH," in line:
            raise RuntimeError("guest crash/timeout; raw capture retained")
        if "T64BENCH,KERNEL," in line:
            name = re.search(r"(?:^|,)variant=(\w+)", line)
            failed = re.search(r"(?:^|,)errors=(\d+)", line)
            if not name or not failed:
                raise RuntimeError("malformed kernel correctness row")
            if int(failed[1]):
                if name[1] not in KNOWN_INEXACT or int(failed[1]) != 1:
                    raise RuntimeError("unexpected kernel error: " + name[1])
                legacy_failures.add(name[1])
        if any("T64BENCH," + marker + "," in line
               for marker in ("PI", "DEQUANT", "TILEOVERLAP")):
            err = re.search(r"(?:^|,)errors=(\d+)", line)
            if err and int(err[1]):
                unexpected.append(line.strip())
            if "T64BENCH,TILEOVERLAP," in line:
                maxerr = re.search(r"(?:^|,)max_err=([0-9]+(?:\.[0-9]+)?)", line)
                case = re.search(r"(?:^|,)mode=(serial|burst|striped),d=(256|512),"
                                 r"rows=8,context=64,slabs_per_tile=(2|4),rsp_reps=(16|1)(?:,|$)", line)
                if not err or not maxerr or float(maxerr[1]) != 0.0 or not case:
                    raise RuntimeError("whole-tile accuracy/shape missing or nonzero")
                key = (case[1], int(case[2]), int(case[4]))
                if key in tile_cases or key not in TILE_CASES or int(case[3]) != int(case[2]) // 128:
                    raise RuntimeError("duplicate or inconsistent whole-tile timing case")
                tile_cases.add(key)
        for marker in EXPECTED:
            if "T64BENCH," + marker + "," in line:
                counts[marker] += 1
                break
        if "T64BENCH,END," in line:
            totals = re.search(r"(?:^|,)errors=(\d+),pass=(\d+)", line)
            if (not totals or int(totals[1]) != len(legacy_failures) + len(unexpected)
                    or int(totals[2]) != int(not legacy_failures and not unexpected)):
                raise RuntimeError("unexpected END error total; raw capture retained")
            break
    missing = {k: (want, counts[k]) for k, want in EXPECTED.items() if counts[k] != want}
    if missing:
        raise RuntimeError(f"missing/extra T64BENCH markers {missing}; raw capture retained")
    if tile_cases != TILE_CASES:
        raise RuntimeError(f"missing tile cases: {sorted(TILE_CASES - tile_cases)}")
    if unexpected:
        raise RuntimeError(f"unexpected transfer/dequant/tile errors: {len(unexpected)}; raw capture retained")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="explicit physical console access")
    parser.add_argument("--capture", type=Path, help="raw capture outside the repository")
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--wait-lock", type=float, default=3600)
    a = parser.parse_args()
    if not ROM.is_file() or ROM.stat().st_size < 65536:
        parser.error("missing/short ROM; first run make test")
    digest = hashlib.sha256(ROM.read_bytes()).hexdigest()
    if not a.execute:
        print(f"DRY_RUN_ONLY=1; NO_SC64_ACCESS ROM_SHA256={digest}")
        return 0
    if a.capture is None:
        parser.error("--execute requires --capture outside the checkout")
    if a.seconds <= 0 or a.seconds > 300:
        parser.error("--seconds must be in (0,300]")
    capture = a.capture.expanduser().resolve()
    try:
        capture.relative_to(ROOT.resolve())
    except ValueError:
        pass
    else:
        parser.error("--capture must be outside the Tensor64 repository")

    sys.path.insert(0, str(ROOT / "scripts"))
    import sc64_live
    from sc64_lock import sc64_session

    sc64_live.guard()  # require approved clean checkout before locking or uploading
    capture.parent.mkdir(parents=True, exist_ok=True)
    with sc64_session("rsp-weight-format", wait_timeout=a.wait_lock,
                      hold_timeout=600, preflight_ping=True,
                      teardown_reboot=True):
        port = sc64_live.choose_port()
        upload = sc64_live.deployer_cmd(
            port, ["upload", "--reboot", "--save-type", "sram",
                   "--no-shadow", str(ROM)], timeout=30)
        if upload.returncode:
            raise RuntimeError(f"ROM upload rc={upload.returncode}: {upload.stderr[-500:]}")
        child = None
        try:
            with capture.open("w", encoding="utf-8") as sink:
                sink.write(f"PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED\nROM_SHA256={digest}\n")
                sink.flush()
                child = sc64_live.debug_process(port)
                counts = capture_lines(child, sink, a.seconds)
        finally:
            sc64_live.terminate_child(child)
    tick = capture.with_suffix(".tick.json")
    subprocess.run([sys.executable, str(HERE / "predict_pipe.py"),
                    "--check", "--physical", str(capture), "--out", str(tick)],
                   check=True, stdout=subprocess.DEVNULL)
    print(f"PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED ROM_SHA256={digest} "
          f"markers={counts} raw={capture} tick={tick}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

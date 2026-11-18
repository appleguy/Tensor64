#!/usr/bin/env python3
"""Opt-in SC64 capture of the weight-format ROM. Default: dry run, no console I/O.

Only t64-console should pass --execute, under its active lease and priorities.
Raw telemetry and the Tick comparison go outside the Tensor64 checkout.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import select
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ROM = HERE / "rsp_weight_format_bench.z64"
EXPECTED = {"BEGIN": 1, "KERNEL": 15, "TILE": 30, "DMA": 15, "PI": 15,
            "DEQUANT": 1, "HANDOFF": 32, "MPEGTIME": 1, "MPEGIN": 3, "MPEG": 6, "END": 1}


def capture_lines(child, sink, seconds):
    counts = {k: 0 for k in EXPECTED}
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
        for marker in EXPECTED:
            if "T64BENCH," + marker + "," in line:
                counts[marker] += 1
                break
        if "T64BENCH,END," in line:
            if "errors=0,pass=1" not in line:
                raise RuntimeError("guest correctness failure; raw capture retained")
            break
    missing = {k: (want, counts[k]) for k, want in EXPECTED.items() if counts[k] != want}
    if missing:
        raise RuntimeError(f"missing/extra T64BENCH markers {missing}; raw capture retained")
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

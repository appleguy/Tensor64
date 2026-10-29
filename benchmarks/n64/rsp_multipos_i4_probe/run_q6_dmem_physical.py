#!/usr/bin/env python3
"""One-shot SC64 acquisition for the pinned Q6 DMEM diagnostic ROM.

This runner records a marker-bound raw USB debug stream under the shared SC64
lock. It reports only acquisition; offline replay decides correctness.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import select
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ROM = HERE / "rsp_multipos_q6_value_trace.z64"
MANIFEST = HERE / "q6_dmem_input_manifest.json"
ROM_SHA = "19395aa324c9b92d654888f9c076b637c0cf7bb9b21f84af998ba528519bbfeb"
INPUT_SHA = "f787c541b16af3ad99f1391f694a901cfced14ac86941eb869c2f74663894adf"
MAX_SECONDS = 900


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def persist(path: Path, run: dict) -> None:
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def capture_until_done(proc, fp, timeout: float) -> bool:
    if proc.stdout is None:
        raise RuntimeError("debug listener has no stdout")
    deadline = time.monotonic() + timeout
    tail = bytearray()
    done = b"T64MPQTRACE,DONE,ok=1,physical_performance_claim=false"
    fail = b"T64MPQTRACE,FAIL,"
    while time.monotonic() < deadline:
        ready, _, _ = select.select([proc.stdout.fileno()], [], [], 0.25)
        if not ready:
            if proc.poll() is not None:
                break
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            if proc.poll() is not None:
                break
            continue
        fp.write(chunk)
        fp.flush()
        tail.extend(chunk)
        if len(tail) > 2048:
            del tail[:-2048]
        if done in tail:
            return True
        if fail in tail:
            raise RuntimeError("guest emitted T64MPQTRACE failure; raw capture retained")
    return False


def run(output: Path, timeout: float, wait_lock: float) -> dict:
    try:
        output.resolve().relative_to(ROOT.resolve())
    except ValueError:
        pass
    else:
        raise ValueError("physical evidence must be stored outside the repository")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if not 0 < timeout <= MAX_SECONDS:
        raise ValueError(f"timeout must be in (0,{MAX_SECONDS}]")
    if sha(ROM.read_bytes()) != ROM_SHA or sha(MANIFEST.read_bytes()) != INPUT_SHA:
        raise ValueError("pinned ROM or input manifest hash mismatch")

    sys.path.insert(0, str(ROOT / "scripts"))
    import sc64_live
    import sc64_lock
    from runner_capture_binding import SESSION_HEADER_PREFIX, start_marker_bound_capture

    sc64_live.guard()
    output.mkdir(parents=True)
    capture_path = output / "capture.raw"
    run_path = output / "run.json"
    session_id = str(uuid.uuid4())
    run_record = {
        "schema": "tensor64.q6-dmem-physical-run.v1",
        "purpose": "Q6 diagnostic DMEM correctness acquisition; no timing claim",
        "runner_session_id": session_id,
        "capture_marker_uuid": "",
        "rom": str(ROM.resolve()), "rom_sha256": ROM_SHA,
        "rom_size": ROM.stat().st_size,
        "input_manifest": str(MANIFEST.resolve()), "input_manifest_sha256": INPUT_SHA,
        "repo_pin": sc64_live.pin_record(),
        "upload_flags": ["--reboot", "--save-type", "sram", "--no-shadow"],
        "started_utc": utcnow(), "finished_utc": None, "status": "running",
        "teardown_reboot": True,
    }
    listener = None
    original_park_console = sc64_lock.park_console
    def tracked_park_console(*args, **kwargs):
        parked = original_park_console(*args, **kwargs)
        run_record["teardown_park_upload_succeeded"] = bool(parked)
        persist(run_path, run_record)
        return parked
    sc64_lock.park_console = tracked_park_console
    try:
        with sc64_lock.sc64_session("Q6 DMEM physical correctness acquisition",
                                    wait_timeout=wait_lock, hold_timeout=1200,
                                    preflight_ping=True, teardown_reboot=True) as session:
            # sc64_session stores the raw /dev/cu.usbserial-* device, while
            # sc64deployer requires an ftdi:// or serial:// transport URI.
            port_uri = sc64_lock._park_backend(session.port)
            run_record["port_uri"] = port_uri
            run_record["session_port"] = session.port
            run_record["upload"] = {"returncode": None}
            with capture_path.open("xb") as raw:
                def start_listener():
                    # Use the supported supervisor command wrapper with the
                    # backend URI; the lock stores only the raw device path.
                    cp = sc64_live.deployer_cmd(port_uri,
                        ["upload", "--reboot", "--save-type", "sram", "--no-shadow", str(ROM)],
                        timeout=45)
                    run_record["upload"] = {"returncode": cp.returncode,
                                             "stdout": cp.stdout[-2000:],
                                             "stderr": cp.stderr[-2000:],
                                             "stdout_sha256": sha(cp.stdout.encode()),
                                             "stderr_sha256": sha(cp.stderr.encode())}
                    if cp.returncode:
                        raise RuntimeError(f"SC64 upload failed (rc={cp.returncode}): "
                                           f"{(cp.stderr or cp.stdout)[-500:]}")
                    run_record["upload_completed_utc"] = utcnow()
                    persist(run_path, run_record)
                    return sc64_live.debug_process_bytes(port_uri)

                listener = start_marker_bound_capture(run_record, raw,
                    lambda value: persist(run_path, value), start_listener)
                try:
                    if not capture_until_done(listener, raw, timeout):
                        raise TimeoutError("missing successful Q6 DMEM terminal marker")
                finally:
                    # The SC64 debug child can hold the USB interface. Reap it
                    # before sc64_session runs the stock park upload at exit.
                    sc64_live.terminate_child(listener)
                    listener = None
        run_record["status"] = "complete"
    except BaseException as exc:
        run_record["status"] = "failed"
        run_record["failure"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        sc64_lock.park_console = original_park_console
        sc64_live.terminate_child(listener)
        run_record["finished_utc"] = utcnow()
        if capture_path.exists():
            raw = capture_path.read_bytes()
            run_record["capture_sha256"] = sha(raw)
            run_record["capture_size_bytes"] = len(raw)
        persist(run_path, run_record)
    return run_record


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true", help="perform exactly one physical acquisition")
    p.add_argument("--output", type=Path, required=True, help="new directory outside the repository")
    p.add_argument("--seconds", type=float, default=600)
    p.add_argument("--wait-lock", type=float, default=30)
    a = p.parse_args(argv)
    if not a.execute:
        print(f"DRY_RUN_ONLY=1 ROM_SHA256={sha(ROM.read_bytes())}")
        return 0
    result = run(a.output, a.seconds, a.wait_lock)
    print(json.dumps({k: result.get(k) for k in
                      ("status", "runner_session_id", "capture_sha256", "capture_size_bytes", "repo_pin")},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

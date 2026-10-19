#!/usr/bin/env python3
"""HIL-only upload/capture/verify flow for the frozen ROM 1a build."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "benchmarks" / "n64" / "probe_rom1a"))
import sc64_live as live  # noqa: E402
from sc64_lock import sc64_session  # noqa: E402
from run_e2e_decoder_v1_physical import Tee, wait_for_guest_save  # noqa: E402
from verify_probe_rom1a import verify_capture  # noqa: E402


def zhash(path: Path) -> str:
    cp = subprocess.run(["zhash", str(path)], check=True, text=True,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return cp.stdout.split()[0]


def validate_build(build: Path) -> dict:
    manifest = json.loads((build / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("artifact_kind") != "tensor64_probe_rom1a_native_build":
        raise ValueError("unsupported ROM 1a build manifest")
    if manifest.get("physical_upload_performed") is not False or manifest.get("physical_measurement_taken") is not False:
        raise ValueError("build manifest already claims a physical run")
    for name, key in (("probe_rom1a.z64", "sha256"), ("probe_rom1a.elf", "sha256")):
        section = "rom" if name.endswith(".z64") else "elf"
        if zhash(build / name) != manifest.get(section, {}).get(key):
            raise ValueError(f"build digest mismatch: {name}")
    rom = (build / "probe_rom1a.z64").read_bytes()
    build_id = manifest.get("rom_build_id", "")
    if not build_id or build_id.encode() not in rom or rom[0x3B:0x3E] != b"NZL":
        raise ValueError("ROM build identity or SRAM marker is invalid")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-lock", type=float, default=300.0)
    parser.add_argument("--session-limit", type=float, default=1200.0)
    args = parser.parse_args()
    live.guard()
    build = args.build.resolve()
    output = args.output.resolve()
    manifest = validate_build(build)
    if output.exists():
        raise ValueError(f"capture is create-only; output already exists: {output}")

    with sc64_session(
        "probe ROM 1a physical capture; <=20min; no SRAM reads during timed execution",
        wait_timeout=args.wait_lock,
        hold_timeout=args.session_limit,
        preflight_ping=True,
        teardown_reboot=True,
    ) as session:
        output.mkdir(parents=True, exist_ok=False)
        for name in ("manifest.json", "probe_rom1a.z64", "probe_rom1a.elf"):
            shutil.copyfile(build / name, output / name)
        receipt = {
            "status": "starting",
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "rom_sha256": manifest["rom"]["sha256"],
            "physical_upload_performed": False,
            "physical_measurement_taken": False,
            "sram_polled_during_timed_execution": False,
            "sc64_lock": "/tmp/tensor64-sc64-supervisor.lock",
            "session_limit_seconds": args.session_limit,
            "teardown": "AUX reboot on session exit",
        }

        def save_receipt() -> None:
            temp = output / "run_receipt.json.tmp"
            temp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            temp.replace(output / "run_receipt.json")

        save_receipt()
        proc = None
        old_handler = None
        start = time.monotonic()

        def expired(*_args) -> None:
            raise TimeoutError("ROM 1a HIL session exceeded its deadline")

        try:
            receipt["cart_identity"] = session.identify()
            port = live.choose_port()
            receipt["port"] = port
            save_receipt()
            cp = live.deployer_cmd(port,
                ["upload", "--reboot", "--save-type", "sram", "--no-shadow",
                 str(build / "probe_rom1a.z64")], timeout=120)
            (output / "upload.log").write_text(cp.stdout + cp.stderr, encoding="utf-8")
            live.print_cp(cp)
            if cp.returncode:
                raise RuntimeError("SC64 upload failed")
            receipt["physical_upload_performed"] = True
            save_receipt()

            proc = live.debug_process(port)
            old_handler = signal.signal(signal.SIGALRM, expired)
            signal.alarm(max(1, int(args.session_limit - 20)))
            terminal = None
            with (output / "guest_usb.log").open("w", encoding="utf-8") as guest_log:
                terminal, cancelled = wait_for_guest_save(
                    proc, max(1.0, args.session_limit - 30), None, guest_log,
                    emit=lambda chunk, **kwargs: print(chunk, **kwargs),
                )
            live.terminate_child(proc)
            proc = None
            receipt["terminal_usb_line"] = terminal
            receipt["guest_save_cancelled"] = cancelled
            save_receipt()
            if terminal is None:
                raise TimeoutError("ROM 1a did not emit its complete SRAM payload")

            with (output / "capture.log").open("w", encoding="utf-8") as capture_log:
                with contextlib.redirect_stdout(Tee(sys.stdout, capture_log)), \
                        contextlib.redirect_stderr(Tee(sys.stderr, capture_log)):
                    rc = live.capture(port, output / "capture", build / "probe_rom1a.elf")
            if rc:
                raise RuntimeError("SRAM capture failed")
            telemetry_sav = output / "capture" / "telemetry.sav"
            telemetry_txt = output / "telemetry.txt"
            extract = subprocess.run(
                [sys.executable, str(ROOT / "benchmarks" / "n64" / "extract_hardware_telemetry.py"),
                 str(telemetry_sav), "-o", str(telemetry_txt)],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            if extract.returncode:
                raise RuntimeError("shared telemetry extractor rejected the SRAM capture: " + extract.stdout)
            report = verify_capture(telemetry_txt.read_bytes())
            (output / "strict.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                                   encoding="utf-8")
            receipt.update(status=report["status"], physical_measurement_taken=True,
                           telemetry_sha256=zhash(telemetry_txt),
                           sram_sha256=zhash(telemetry_sav),
                           completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                           locked_session_seconds=time.monotonic() - start)
            save_receipt()
            print(json.dumps({"status": report["status"], "cases": report["cases"],
                              "samples": report["sample_rows"], "output": str(output)}, indent=2))
            return 0
        except BaseException as exc:
            receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                           completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                           locked_session_seconds=time.monotonic() - start)
            save_receipt()
            raise
        finally:
            live.terminate_child(proc)
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)


if __name__ == "__main__":
    raise SystemExit(main())

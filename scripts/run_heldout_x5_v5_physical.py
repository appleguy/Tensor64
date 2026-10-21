#!/usr/bin/env python3
"""Upload and capture one held-out X5 v5 ROM on a physical SC64 session. Build/host workflows must not call this script.

The operator (t64-codesign) runs this under the SC64 lock after freezing predictions."""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import sc64_live as live
from sc64_lock import sc64_session
from run_e2e_decoder_v1_physical import GuestCrash, Tee, wait_for_guest_save
from experiments.t64_quality.verify_heldout_x5_v5 import STUB_ERROR, load_prompt_ids, validate_capture
from scripts.verify_grouped_stream_physical import read_crc_checked_payload


def apply_guest_errors(ok: bool, errors: list[str], guest_errors: list[str]) -> tuple[bool, list[str]]:
    real = [line for line in guest_errors if not line.startswith(STUB_ERROR)]
    merged = list(errors)
    for line in real:
        if line not in merged:
            merged.append(line)
    return ok and not real, merged


def write_capture_failure_artifacts(out: Path, errors: list[str]) -> None:
    """Leave reviewable failure artifacts even when the bounded SRAM read or CRC decode fails."""
    (out / "telemetry.txt").write_text("")
    strict = {"schema": "tensor64-x5v5-capture-v1", "passed": False, "errors": list(errors), "cases": {}}
    (out / "strict.json").write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_build(build: Path) -> dict:
    meta = json.loads((build / "manifest.json").read_text())
    if meta.get("schema") != "tensor64-x5v5-build-v1":
        raise ValueError("X5 v5 build manifest schema mismatch")
    rom_path = build / meta["rom_file"]
    elf_path = build / meta["elf_file"]
    if sha(rom_path) != meta.get("rom_sha256") or sha(elf_path) != meta.get("elf_sha256"):
        raise ValueError("ROM or ELF digest differs from its build manifest")
    image = rom_path.read_bytes()
    if len(image) != meta.get("rom_bytes") or image[:4] != bytes.fromhex("801f0705") or image[0x3B:0x3E] != b"NZL":
        raise ValueError("ROM header/size mismatch")
    if meta.get("rom_build_id", "").encode() not in image:
        raise ValueError("ROM build identity is missing")
    if meta.get("physical_upload_performed") is not False or meta.get("physical_measurement_taken") is not False:
        raise ValueError("build manifest contains physical claims")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--wait-lock", type=float, default=300.0)
    ap.add_argument("--session-limit", type=float, default=900.0)
    a = ap.parse_args()
    live.guard()
    if a.session_limit <= 0 or a.session_limit > 900:
        raise ValueError("session limit must be in (0, 900] seconds")
    build, out = a.build.expanduser().resolve(), a.output.expanduser()
    meta = validate_build(build)
    if out.exists():
        raise ValueError("physical evidence output is create-only")
    out.mkdir(parents=True, exist_ok=False)
    rom_path, elf_path = build / meta["rom_file"], build / meta["elf_file"]
    shutil.copyfile(build / "manifest.json", out / "manifest.json")
    shutil.copyfile(rom_path, out / rom_path.name)
    shutil.copyfile(elf_path, out / elf_path.name)
    receipt = {"schema": "tensor64-x5v5-run-v1", "ffn": meta["ffn"],
               "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
               "rom_sha256": meta["rom_sha256"], "physical_upload_performed": False,
               "physical_measurement_taken": False, "status": "starting",
               "session_limit_seconds": a.session_limit, "capture": "pending"}
    (out / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    proc = None; start = time.monotonic()

    def save_receipt() -> None:
        receipt["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        (out / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    with sc64_session(f"X5 v5 F{meta['ffn']} build {meta['rom_build_id']}; <=15min",
                      wait_timeout=a.wait_lock, hold_timeout=a.session_limit,
                      preflight_ping=True, teardown_reboot=True):
        try:
            live.require_matching_session()
            live.guard_park()
            upload = subprocess.run([live.SC64_BIN, "upload", "--no-shadow", str(rom_path)],
                                    capture_output=True, text=True, check=True)
            receipt["physical_upload_performed"] = True
            receipt["upload_stdout"] = upload.stdout
            save_receipt()
            live.guard_park()
            guest_log = out / "guest_usb.log"
            guest_errors: list[str] = []
            boot_t0 = time.monotonic()
            with guest_log.open("w", encoding="utf-8", errors="replace") as raw_log:
                sink = Tee(raw_log)
                proc = live.open_usb_sink(sink)
                wait_for_guest_save(proc, sink, timeout=a.session_limit, crash_errors=guest_errors,
                                    boot_t0=boot_t0, soft_hang_timeout=120.0,
                                    prompt_ids=load_prompt_ids(build / "source_prompts.json"),
                                    expected_token_pass=128)
            live.guard_park()
            payload, payload_meta = read_crc_checked_payload(meta["rom_build_id"])
            (out / "telemetry.txt").write_bytes(payload)
            (out / "sram_payload_meta.json").write_text(json.dumps(payload_meta, indent=2) + "\n")
            receipt["physical_measurement_taken"] = True
            receipt["elapsed_seconds"] = time.monotonic() - start
            ok, errors, extras = validate_capture(meta, payload.decode("utf-8", errors="replace"), out,
                                                  guest_log.read_text(encoding="utf-8", errors="replace"))
            ok, errors = apply_guest_errors(ok, errors, guest_errors)
            strict = {"schema": "tensor64-x5v5-capture-v1", "ffn": meta["ffn"],
                      "rom_build_id": meta["rom_build_id"], "passed": ok,
                      "errors": errors, "guest_errors": guest_errors, "cases": extras.get("cases", {}),
                      "delta_ms_vs_p5": extras.get("delta_ms_vs_p5", {})}
            (out / "strict.json").write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n")
            receipt["status"] = "passed" if ok else "failed"
            receipt["capture"] = "complete"
            save_receipt()
            if not ok:
                raise RuntimeError(f"X5 v5 strict validation failed: {errors}")
        except GuestCrash as e:
            receipt["status"] = "crashed"
            receipt["error"] = str(e)
            write_capture_failure_artifacts(out, [f"guest crash: {e}"])
            save_receipt()
            raise
        except Exception as e:
            receipt["status"] = "error"
            receipt["error"] = str(e)
            write_capture_failure_artifacts(out, [f"capture error: {e}"])
            save_receipt()
            raise
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=2.0)
            live.park()


if __name__ == "__main__":
    main()

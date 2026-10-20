#!/usr/bin/env python3
"""Run the held-out ROM pair interleaved in one bounded SC64 session."""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
import signal
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import sc64_live as live
from sc64_lock import sc64_session
from run_e2e_decoder_v1_physical import GuestCrash, Tee, wait_for_guest_save
from experiments.t64_quality.verify_sol5_pipeline_sram_v1 import verify as verify_sol5
from scripts.verify_grouped_stream_physical import attributes, read_crc_checked_payload

SC64_CART_BYTES = 0x03FE0000
RDRAM_HWM_LIMIT = 7_597_480
TICKS_PER_SECOND = 46_875_000
BUILD_FILES = ("manifest.json", "e2e_decoder_v1.z64", "e2e_decoder_v1.elf", "expected.json")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_build(build: Path) -> dict:
    """Verify a build-only artifact before the runner can touch SC64."""
    meta = json.loads((build / "manifest.json").read_text())
    if meta.get("schema") != "tensor64-e2e-decoder-build-v1":
        raise ValueError("unsupported held-out build schema")
    for name, key in (("e2e_decoder_v1.z64", "rom_sha256"),
                      ("e2e_decoder_v1.elf", "elf_sha256"),
                      ("expected.json", "expected_sha256")):
        if sha256(build / name) != meta.get(key):
            raise ValueError(f"build digest mismatch: {name}")
    if meta.get("source_sha256", {}).get("expected.json") != meta.get("expected_sha256"):
        raise ValueError("oracle is not bound to the ROM source identity")
    fingerprint = hashlib.sha256(json.dumps(meta["source_sha256"], sort_keys=True).encode()).hexdigest()
    if fingerprint != meta.get("source_fingerprint") or meta.get("rom_build_id") != "t64rom1:e2e" + fingerprint[:20]:
        raise ValueError("source fingerprint/build ID mismatch")
    rom = (build / "e2e_decoder_v1.z64").read_bytes()
    if (len(rom) != meta.get("rom_bytes") or len(rom) > SC64_CART_BYTES
            or rom[:4] != bytes.fromhex("801f0705") or rom[0x3B:0x3E] != b"NZL"
            or meta["rom_build_id"].encode() not in rom):
        raise ValueError("ROM header, size, or build identity mismatch")
    if meta.get("physical_upload_performed") is not False or meta.get("physical_measurement_taken") is not False:
        raise ValueError("build manifest must remain build-only")
    if (meta.get("harness") != "sol5_full_context_v1" or meta.get("full_context") != 128
            or meta.get("loops") != 4 or meta.get("gen_tokens") != 1):
        raise ValueError("held-out context/loop/generation protocol mismatch")
    ffn = int(meta.get("ffn", -1))
    expected = ["ctrl_f1024", "engram_sd"] if ffn == 1024 else ["x6_f1344"] if ffn == 1344 else []
    if not expected or meta.get("case_ids") != expected:
        raise ValueError("FFN/case binding mismatch")
    if meta.get("video_heartbeat_hz") != 1 or meta.get("gemv_overlay") != "rsp_gemv_pipeline_cached_wait.S":
        raise ValueError("required visible heartbeat or default SOL5 overlay missing")
    layout = meta.get("cart_sdram_layout", {})
    image = layout.get("rom_image", {})
    if (layout.get("cart_size_bytes") != SC64_CART_BYTES or image.get("offset") != 0
            or image.get("bytes") != len(rom)
            or image.get("address_end_exclusive", 0) > 0x10000000 + SC64_CART_BYTES
            or layout.get("additional_banks_cores_experts") != []):
        raise ValueError("cart SDRAM layout is incomplete or out of range")
    expected_json = json.loads((build / "expected.json").read_text())
    if (len(expected_json.get("results", [])) != len(expected)
            or any(len(row.get("ids", [])) != 128 or len(row.get("tokens", [])) != 1
                   or len(row.get("logit_crc32", [])) != 1 for row in expected_json["results"])):
        raise ValueError("host oracle does not match the 128-context, one-token case set")
    if ffn == 1344 and int(meta.get("rdram_highwater_projection", {}).get("projected_bytes", 0)) > RDRAM_HWM_LIMIT:
        raise ValueError("x6 analytic RDRAM projection exceeds the safety limit")
    return meta


def verify_case_rows(sram: Path, meta: dict, base_report: dict) -> dict:
    """Check per-case timing, SD count/checksum, overlay path and RDRAM bound."""
    text, payload = read_crc_checked_payload(sram.read_bytes())
    lines = text.splitlines()
    cases = [attributes(line, "T64BENCH,CASE_TOTAL,") for line in lines
             if line.startswith("T64BENCH,CASE_TOTAL,")]
    expected_ids = meta["case_ids"]
    if [row.get("case") for row in cases] != expected_ids:
        raise ValueError("physical case order/count differs from the build manifest")
    gemv = [attributes(line, "T64BENCH,GEMV_PATHS,") for line in lines
            if line.startswith("T64BENCH,GEMV_PATHS,")]
    sd = [attributes(line, "T64BENCH,SD_READS,") for line in lines
          if line.startswith("T64BENCH,SD_READS,")]
    if [row.get("case") for row in gemv] != expected_ids or [row.get("case") for row in sd] != expected_ids:
        raise ValueError("missing GEMV path or SD telemetry row")
    expected_ffn = int(meta["ffn"])
    for i, (case, paths, reads) in enumerate(zip(cases, gemv, sd)):
        if (int(case.get("context", -1)) != 128 or int(case.get("prompt_tokens", -1)) != 128
                or int(case.get("gen_tokens", -1)) != 1):
            raise ValueError("case prompt/context protocol differs")
        compute = int(case["compute_ticks"])
        sd_ticks = int(case["sd_ticks"])
        if int(case["total_ticks"]) != compute + sd_ticks:
            raise ValueError("case total does not equal compute plus serialized SD reads")
        if int(case["pi_bytes_per_token"]) != 0 or int(case["pi_wait_ticks"]) != 0:
            raise ValueError("resident path unexpectedly transferred PI weights per token")
        highwater = int(case["rdram_highwater_bytes"])
        if highwater > RDRAM_HWM_LIMIT:
            raise ValueError(f"RDRAM high-water exceeds limit: {highwater}")
        if (int(paths.get("cached_act_gemvs", -1)) != 55
                or int(paths.get("streamed_act_gemvs", -1)) != 12
                or int(paths.get("streamed_act_cols", -1)) != expected_ffn
                or paths.get("overlay") != "scaled_gemv_cached_wait"):
            raise ValueError("GEMV cached/streamed-ACT path counts differ")
        should_read_sd = case["case"] == "engram_sd"
        if reads.get("engram_compute") != "absent" or reads.get("read_only") != "1":
            raise ValueError("SD read path or absent Engram contract differs")
        wanted_reads = 8 if should_read_sd else 0
        if (int(reads.get("reads", -1)) != wanted_reads
                or int(reads.get("bytes", -1)) != wanted_reads * 512
                or int(reads.get("ticks", -1)) != sd_ticks):
            raise ValueError("SD reads/token, bytes, or timing mismatch")
        checksum = reads.get("checksum", "")
        if should_read_sd and (len(checksum) != 8 or any(c not in "0123456789abcdefABCDEF" for c in checksum)):
            raise ValueError("SD checksum is absent or malformed")
        if not should_read_sd and checksum != "00000000":
            raise ValueError("non-SD case unexpectedly reports a checksum")
        prompt_index = int(case.get("prompt_index", -1))
        if prompt_index != i or int(base_report["prompts"][i]["decode_ticks"]) != compute:
            raise ValueError("case timing does not bind to strict host-oracle prompt result")
    geometry = [attributes(line, "T64BENCH,SD_GEOMETRY,") for line in lines
                if line.startswith("T64BENCH,SD_GEOMETRY,")]
    if meta["ffn"] == 1024:
        if len(geometry) != 1 or geometry[0].get("read_only") != "1":
            raise ValueError("read-only SD geometry guard record missing")
    elif geometry:
        raise ValueError("x6 control ROM unexpectedly initialized SD")
    return {"status": "accepted", "case_rows": cases, "gemv_paths": gemv,
            "sd_reads": sd, "sd_geometry": geometry,
            "sram_payload_bytes": payload["sram_payload_bytes"]}


def run_one(build: Path, meta: dict, port: str, run_dir: Path, rep: int,
            deadline: float) -> dict:
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in BUILD_FILES:
        shutil.copyfile(build / name, run_dir / name)
    rom = run_dir / "e2e_decoder_v1.z64"
    elf = run_dir / "e2e_decoder_v1.elf"
    proc = None
    receipt = {"rep": rep, "ffn": meta["ffn"], "case_ids": meta["case_ids"],
               "rom_sha256": meta["rom_sha256"], "status": "starting"}
    (run_dir / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    try:
        cp = live.deployer_cmd(port, ["upload", "--reboot", "--save-type", "sram", "--no-shadow", str(rom)],
                               timeout=120)
        (run_dir / "upload.log").write_text(cp.stdout + cp.stderr)
        if cp.returncode:
            raise RuntimeError("SC64 upload failed")
        proc = live.debug_process(port)  # debug_process keeps stdin=PIPE open
        guest_tail = ""

        def guest_output(chunk, **kwargs):
            nonlocal guest_tail
            sys.stdout.write(chunk)
            sys.stdout.flush()
            guest_tail = (guest_tail + chunk)[-2048:]
            if "SOL5,GUEST_FAILED_IDLE,1" in guest_tail:
                raise RuntimeError("guest emitted SOL5 failure marker")

        budget = min(240.0, deadline - time.monotonic() - 10.0)
        if budget <= 0:
            raise TimeoutError("session deadline reached before guest run")
        with (run_dir / "guest_usb.log").open("w") as log:
            terminal, cancelled = wait_for_guest_save(proc, budget, None, log, emit=guest_output)
        live.terminate_child(proc)
        proc = None
        if cancelled or terminal is None:
            raise TimeoutError("guest did not emit durable SAVE_DMA_COMPLETE,DONE")
        receipt["terminal_usb_line"] = terminal
        with (run_dir / "capture.log").open("w") as log:
            with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
                rc = live.capture(port, run_dir / "capture", elf)
        if rc:
            raise RuntimeError("SC64 SRAM capture failed")
        sram = run_dir / "capture/telemetry.sav"
        base = verify_sol5(sram, rom, run_dir / "manifest.json", elf, run_dir / "expected.json")
        cases = verify_case_rows(sram, meta, base)
        (run_dir / "strict.json").write_text(json.dumps(base, indent=2, sort_keys=True) + "\n")
        (run_dir / "case_verification.json").write_text(json.dumps(cases, indent=2, sort_keys=True) + "\n")
        receipt.update(status="accepted", sram_sha256=sha256(sram), cases=cases["case_rows"])
        return receipt
    except GuestCrash:
        receipt.update(status="guest_crash")
        raise
    except BaseException as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        live.terminate_child(proc)
        (run_dir / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--wait-lock", type=float, default=300.0)
    args = ap.parse_args()
    live.guard()
    root = args.build_root.expanduser()
    builds = {"control": root / "control", "x6": root / "x6"}
    metadata = {key: validate_build(path) for key, path in builds.items()}
    if metadata["control"]["case_ids"] != ["ctrl_f1024", "engram_sd"] or metadata["x6"]["case_ids"] != ["x6_f1344"]:
        raise ValueError("build pair does not represent the three preregistered cases")
    output = args.output.expanduser()
    if output.exists():
        raise SystemExit(f"create-only evidence directory already exists: {output}")
    if not (0 <= args.wait_lock <= 1800):
        raise SystemExit("--wait-lock must be in [0,1800]")
    output.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + 1180.0
    session_receipt = {"schema": "tensor64-heldout-rom-a-x6-sd-run-v1",
                       "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                       "build_root": str(root), "status": "running", "repetitions": 3,
                       "run_order": ["control", "x6"] * 3, "session_limit_seconds": 1200,
                       "physical_measurement_taken": False, "runs": []}
    (output / "run_receipt.json").write_text(json.dumps(session_receipt, indent=2) + "\n")
    proc = None
    def deadline_signal(_signum, _frame):
        raise TimeoutError("1180-second held-out session deadline")

    old_handler = signal.signal(signal.SIGALRM, deadline_signal)
    signal.alarm(1180)
    try:
        with sc64_session("held-out ROM A X6/SD validation; <=20min",
                          wait_timeout=args.wait_lock, hold_timeout=1200.0,
                          preflight_ping=True, teardown_reboot=True):
            port = live.choose_port()
            for rep in range(3):
                for key in ("control", "x6"):
                    run_dir = output / f"rep{rep + 1}_{key}"
                    result = run_one(builds[key], metadata[key], port, run_dir, rep + 1, deadline)
                    session_receipt["runs"].append(result)
                    (output / "run_receipt.json").write_text(json.dumps(session_receipt, indent=2) + "\n")
        session_receipt["status"] = "accepted"
        session_receipt["physical_measurement_taken"] = True
    except BaseException as exc:
        session_receipt["status"] = "failed"
        session_receipt["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
        session_receipt["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        session_receipt["elapsed_seconds"] = 1180.0 - max(0.0, deadline - time.monotonic())
        (output / "run_receipt.json").write_text(json.dumps(session_receipt, indent=2) + "\n")
    print(json.dumps({"status": session_receipt["status"], "output": str(output),
                      "runs": len(session_receipt["runs"])}, indent=2))


if __name__ == "__main__":
    main()

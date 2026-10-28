"""Host-only strict-capture and physical-runner preflight tests."""

from __future__ import annotations

import hashlib
import json
import queue
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import zlib

ROOT = Path(__file__).resolve().parents[3]
SCRATCH = Path("/Volumes/NVM/AI_Agent_Runtime/tmp")
SCRATCH.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))

import run_rdram_probe_physical as runner  # noqa: E402

BOOT_FIELDS = [1, 7, 10, 4]
CANDIDATE_FIELDS = [1, 2, 10, 4]
IREST_CANDIDATE_FIELDS = [1, 2, 2, 4]
EREST_CANDIDATE_FIELDS = [1, 2, 2, 2]
BOOT_RAS = "040a1c10"
CANDIDATE_RAS = "040a0810"
METRICS = {
    "hit": 8192,
    "miss": 8192,
    "fill_miss": 4096,
    "fill_seq": 65536,
    "pi64k": 65536,
    "sp64k": 65536,
    "pi_sp_concurrent": 131072,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic_capture(path: Path, *, build_id: str = "test-build-01",
                      candidate_write: bool = True, wrong_timing_summary: bool = False,
                      implicit_restore: bool = False, stage_write: bool = True,
                      stage_irest_write: bool = True, explicit_restore: bool = False,
                      candidate_retention_check: int | None = None,
                      meta_line: str | None = None,
                      timestamped: bool = True) -> None:
    lines: list[str] = []
    crc = 0
    count = 0

    def debug(text: str) -> None:
        lines.append(text)

    def emit(text: str) -> None:
        nonlocal crc, count
        lines.append(text)
        crc = zlib.crc32((text + "\n").encode(), crc)
        count += 1

    if explicit_restore:
        debug("T64RAS,START,rom=t64_rdram_ras_probe_v6,usb_log=1")
        if meta_line is not None:
            if not meta_line.endswith("\n") or meta_line.count("\n") != 1:
                raise ValueError("C-formatted META must contain exactly one terminal newline")
            emit(meta_line[:-1])
        else:
            emit(
                f"T64RAS,META,schema=t64_rdram_ras_write_v3,pak=1,build_id={build_id},"
                "candidate=pak_explicit_restore_4_to_2,boot_fields=1/7/10/4,"
                "stage_sense_fields=1/2/10/4,stage_irest_fields=1/2/2/4,candidate_fields=1/2/2/2,"
                "retention_policy=new_candidate_only,candidate_dwell_ms=1000/10000/60000,"
                "boot_control_dwell_ms=0,stage_dwell_ms=0,"
                "boot_ras=040a1c10,stage_sense_ras=040a0810,stage_irest_ras=04080810,"
                "candidate_ras=08080810,count_hz=46875000,memory_size=8388608"
            )
    elif implicit_restore:
        debug("T64RAS,START,rom=t64_rdram_ras_probe_v5,usb_log=1")
        emit(
            f"T64RAS,META,schema=t64_rdram_ras_write_v2,pak=1,build_id={build_id},"
            "candidate=pak_implicit_restore_10_to_2,boot_fields=1/7/10/4,"
            "stage_fields=1/2/10/4,candidate_fields=1/2/2/4,boot_ras=040a1c10,"
            "stage_ras=040a0810,candidate_ras=04080810,count_hz=46875000,memory_size=8388608"
        )
    else:
        debug("T64RAS,START,rom=t64_rdram_ras_probe_v4,usb_log=1")
        emit(
            f"T64RAS,META,schema=t64_rdram_ras_write_v1,pak=1,build_id={build_id},"
            f"candidate=pak_sense_7_to_2,boot_ras={BOOT_RAS},candidate_ras={CANDIDATE_RAS},"
            "count_hz=46875000,memory_size=8388608"
        )
    emit(
        "T64RAS,ADDR,heap_end=0003c000,heap_top=00080000,stack=001fff00,stack_base=001f0000,"
        "text_end=0001f000,data_end=00024000,bss_end=00027000,ovh_buf=00025000,"
        "win=00024000,canary=00024100,buffers_ok=1,layout_ok=1"
    )
    for chip in (0, 2, 4, 6):
        emit(f"T64RAS,REG_BEFORE,chip={chip},ras={BOOT_RAS},manuf=00000500,delay=2b3b1a0b,min=00000000")
    for chip in (0, 2, 4, 6):
        emit(f"T64RAS,REG,chip={chip},ras_before={BOOT_RAS},ras={BOOT_RAS},expected={BOOT_RAS},match=1")
    emit(f"T64RAS,BASELINE,read_only=0,restored=1,expected={BOOT_RAS}")
    emit("T64RAS,PI,asset=10101234,src=10110000,ref_crc32=12345678,ovh_pair_ticks=12000")

    if explicit_restore:
        conditions = [
            ("CONTROL_ONBOARD", 2, BOOT_FIELDS, 0, 1, 7),
            ("CONTROL_PAK", 4, BOOT_FIELDS, 0, 1, 7),
            ("CONTROL_PAK", 6, BOOT_FIELDS, 0, 1, 7),
            ("STAGE_PAK_SENSE2", 4, CANDIDATE_FIELDS, int(stage_write), 1, 7),
            ("STAGE_PAK_SENSE2", 6, CANDIDATE_FIELDS, 0, 1, 7),
            ("STAGE_PAK_IREST2", 4, IREST_CANDIDATE_FIELDS, int(stage_irest_write), 1, 7),
            ("STAGE_PAK_IREST2", 6, IREST_CANDIDATE_FIELDS, 0, 1, 7),
            ("PAK_EREST2", 4, EREST_CANDIDATE_FIELDS, int(candidate_write), 1, 7),
            ("PAK_EREST2", 6, EREST_CANDIDATE_FIELDS, 0, 1, 7),
            ("BASE_END_PAK", 4, BOOT_FIELDS, 0, 0, 3),
            ("BASE_END_PAK", 6, BOOT_FIELDS, 0, 0, 3),
        ]
    elif implicit_restore:
        conditions = [
            ("CONTROL_ONBOARD", 2, BOOT_FIELDS, 0, 1, 7),
            ("CONTROL_PAK", 4, BOOT_FIELDS, 0, 1, 7),
            ("CONTROL_PAK", 6, BOOT_FIELDS, 0, 1, 7),
            ("STAGE_PAK_SENSE2", 4, CANDIDATE_FIELDS, int(stage_write), 1, 7),
            ("STAGE_PAK_SENSE2", 6, CANDIDATE_FIELDS, 0, 1, 7),
            ("PAK_IREST2", 4, IREST_CANDIDATE_FIELDS, int(candidate_write), 1, 7),
            ("PAK_IREST2", 6, IREST_CANDIDATE_FIELDS, 0, 1, 7),
            ("BASE_END_PAK", 4, BOOT_FIELDS, 0, 0, 3),
            ("BASE_END_PAK", 6, BOOT_FIELDS, 0, 0, 3),
        ]
    else:
        conditions = [
            ("CONTROL_ONBOARD", 2, BOOT_FIELDS, 0, 1, 7),
            ("CONTROL_PAK", 4, BOOT_FIELDS, 0, 1, 7),
            ("CONTROL_PAK", 6, BOOT_FIELDS, 0, 1, 7),
            ("PAK_SENSE2", 4, CANDIDATE_FIELDS, int(candidate_write), 1, 7),
            ("PAK_SENSE2", 6, CANDIDATE_FIELDS, 0, 1, 7),
            ("BASE_END_PAK", 4, BOOT_FIELDS, 0, 0, 3),
            ("BASE_END_PAK", 6, BOOT_FIELDS, 0, 0, 3),
        ]
    for tag, chip, fields, wrote, full, reps in conditions:
        retention_check = int(explicit_restore and tag == "PAK_EREST2")
        if explicit_restore and tag == "PAK_EREST2" and candidate_retention_check is not None:
            retention_check = candidate_retention_check
        ras = ("08080810" if fields == EREST_CANDIDATE_FIELDS else
               "04080810" if fields == IREST_CANDIDATE_FIELDS else
               CANDIDATE_RAS if fields == CANDIDATE_FIELDS else BOOT_RAS)
        debug(f"T64RAS,TRY,chip={chip},tag={tag},ras={ras}")
        emit(
            f"T64RAS,{tag},chip={chip},fields={'/'.join(map(str, fields))},ras={ras},rb={ras},"
            f"write_attempted={wrote},write_ok=1,domain_ok=1,full={full},retention_check={retention_check},"
            "mm=0,mm_cached=0,"
            "dwell_1s_mm=0,dwell_10s_mm=0,dwell_60s_mm=0,pi_bad=0,sp_bad=0,"
            "first=00000000:00000000:00000000,pi_status=00000000,sp_status=00000000,"
            "ri_rerror=0:0,timings_ok=1,pass=1"
        )
        for metric, byte_count in METRICS.items():
            windows = [1000 + i * 10 + chip for i in range(reps)]
            ordered = sorted(windows)
            p50 = ordered[(reps - 1) // 2]
            p95 = ordered[-1]
            mbps = (byte_count * 46875000 * 100) // (p50 * 1000000)
            emit(
                f"T64RAS,SAMPLE,chip={chip},tag={tag},metric={metric},bytes={byte_count},"
                f"reps={reps},windows={':'.join(map(str, windows))}"
            )
            wrong_tag = "PAK_EREST2" if explicit_restore else "PAK_IREST2" if implicit_restore else "PAK_SENSE2"
            if wrong_timing_summary and tag == wrong_tag and chip == 4 and metric == "pi64k":
                p50 += 1
            emit(
                f"T64RAS,TIMING,chip={chip},tag={tag},metric={metric},bytes={byte_count},"
                f"p50_ticks={p50},p95_desc_ticks={p95},mbps_x100={mbps}"
            )

    emit(
        f"T64RAS,RESTORE,chip=4,fields=1/7/10/4,ras={BOOT_RAS},rb4=1,rb6=1,"
        "mm4=0,mm6=0,pi4=0,pi6=0,pass=1"
    )
    for chip in (0, 2, 4, 6):
        emit(f"T64RAS,FINAL,chip={chip},ras={BOOT_RAS},boot={BOOT_RAS},match=1")
    debug(f"T64RAS,DONE,status=passed,lines={count},crc32={crc:08x}")
    debug("T64RAS,AUX_IDLE,ready=1,waiting_for_host_reboot=1")
    if timestamped:
        path.write_text(
            "".join(f"2026-10-28T16:00:00.000+00:00 {line}\n" for line in lines),
            encoding="utf-8",
        )
    else:
        path.write_bytes("".join(f"{line}\n" for line in lines).encode())


class RasWriteRunnerTests(unittest.TestCase):
    def context(self, directory: Path) -> tuple[Path, Path, Path, dict]:
        repo = directory / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "RAS Test"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "ras-test@example.invalid"], check=True)
        for rel in runner.RAS_WRITE_SOURCE_PATHS:
            source = repo / rel
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text(f"fixture source {rel}\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", *runner.RAS_WRITE_SOURCE_PATHS], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "fixture sources"], check=True)
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        private = directory / "private"
        (private / "build").mkdir(parents=True)
        rom = private / "build" / "probe.z64"
        rom.write_bytes(b"test RAS image t64_rdram_ras_probe_v6 test-build-01")
        receipt_path = private / "build" / "build_receipt.json"
        elf = private / "build" / "probe.elf"
        link_map = private / "build" / "probe.map"
        symbols_path = private / "build" / "link_symbols.json"
        elf.write_bytes(b"test elf")
        link_map.write_text("test map\n", encoding="utf-8")
        symbols = {
            "t64_stack_entry": {"address": "80000400", "size": 16},
            "main": {"address": "80010000", "size": 100},
            "t64_crash_recovery_install": {"address": "80013000", "size": 80},
            "t64_exception_handler": {"address": "80012000", "size": 80},
            "ras_restore_duts_raw": {"address": "8000e000", "size": 32},
            "sc64aux_init": {"address": "80011500", "size": 64},
            "__text_end": {"address": "8001e000", "size": 0},
            "__data_end": {"address": "80023000", "size": 0},
            "__bss_end": {"address": "80027000", "size": 0},
            "__stack": {"address": "801f0000", "size": 0},
            "g_ovh_buf": {"address": "80025000", "size": 4096},
            "g_win": {"address": "80024000", "size": 256},
            "g_island_canary": {"address": "80024100", "size": 256},
        }
        symbols_path.write_text(json.dumps({
            "schema": "t64_rdram_link_symbols_v1", "passed": True, "symbols": symbols,
        }), encoding="utf-8")
        source_hash = hashlib.sha256()
        for rel in sorted(runner.RAS_WRITE_SOURCE_PATHS):
            source_hash.update(rel.encode() + b"\0")
            source_hash.update((repo / rel).read_bytes())
            source_hash.update(b"\0")
        config = {
            "pak": True, "read_only": False, "single_candidate": True, "field": "explicit_restore",
            "boot_fields": BOOT_FIELDS, "stage_sense_fields": CANDIDATE_FIELDS,
            "stage_irest_fields": IREST_CANDIDATE_FIELDS,
            "before_fields": IREST_CANDIDATE_FIELDS, "after_fields": EREST_CANDIDATE_FIELDS,
            "selectors": [0, 2, 4, 6], "stage_sense_selector": 4,
            "stage_irest_selector": 4, "candidate_selector": 4,
            "coupled_selectors": [4, 6], "recovery_selector": 0,
            "count_hz": 46875000, "reps_full": 7, "retention_policy": "new_candidate_only",
            "candidate_dwell_ms": [1000, 10000, 60000],
            "boot_control_dwell_ms": [], "stage_dwell_ms": [],
        }
        receipt = {
            "schema": runner.RAS_WRITE_BUILD_SCHEMA, "build_id": "test-build-01",
            "source_commit_full": commit, "source_paths": list(runner.RAS_WRITE_SOURCE_PATHS),
            "source_sha256": source_hash.hexdigest(), "dirty_sources": False,
            "configuration": config,
            "rom": str(rom), "rom_sha256": sha256(rom), "rom_bytes": rom.stat().st_size,
            "elf_path": str(elf), "elf_sha256": sha256(elf), "elf_bytes": elf.stat().st_size,
            "map_path": str(link_map), "map_sha256": sha256(link_map), "map_bytes": link_map.stat().st_size,
            "symbols_path": str(symbols_path), "symbols_sha256": sha256(symbols_path),
            "symbols_bytes": symbols_path.stat().st_size,
            "physical_runner_path": "scripts/run_rdram_probe_physical.py",
            "physical_runner_sha256": sha256(Path(runner.__file__)),
        }
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        return repo, private, receipt_path, receipt

    def test_strict_write_capture_accepts_paired_controls_and_single_candidate(self):
        with tempfile.TemporaryDirectory(prefix="t64-ras-write-", dir=SCRATCH) as tmp:
            capture = Path(tmp) / "usb_log.txt"
            synthetic_capture(capture)
            result = runner.verify_ras_write_capture(capture, expected_build_id="test-build-01")
            self.assertTrue(result["passed"], result["errors"])
            self.assertEqual(result["checks"]["timing_write_records"], 1)
            self.assertEqual(result["checks"]["timing_sample_records"], 49)

    def test_strict_write_capture_rejects_missing_write_and_bad_summary(self):
        with tempfile.TemporaryDirectory(prefix="t64-ras-write-", dir=SCRATCH) as tmp:
            missing_write = Path(tmp) / "missing-write.txt"
            synthetic_capture(missing_write, candidate_write=False)
            self.assertFalse(runner.verify_ras_write_capture(missing_write)["passed"])
            bad_summary = Path(tmp) / "bad-summary.txt"
            synthetic_capture(bad_summary, wrong_timing_summary=True)
            result = runner.verify_ras_write_capture(bad_summary)
            self.assertFalse(result["passed"])
            self.assertTrue(any("summary differs" in item for item in result["errors"]))

    def test_implicit_restore_capture_requires_stage_and_candidate_writes(self):
        with tempfile.TemporaryDirectory(prefix="t64-ras-write-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            capture = directory / "raw.txt"
            synthetic_capture(capture, implicit_restore=True, timestamped=False)
            result = runner.verify_ras_write_capture(capture, expected_build_id="test-build-01")
            self.assertTrue(result["passed"], result["errors"])
            self.assertEqual(result["checks"]["timing_write_records"], 2)
            self.assertEqual(result["checks"]["timing_sample_records"], 63)

            missing_stage = directory / "missing-stage.txt"
            synthetic_capture(missing_stage, implicit_restore=True, stage_write=False)
            rejected = runner.verify_ras_write_capture(missing_stage)
            self.assertFalse(rejected["passed"])
            self.assertTrue(any("stage write" in item for item in rejected["errors"]))

            missing_candidate = directory / "missing-candidate.txt"
            synthetic_capture(missing_candidate, implicit_restore=True, candidate_write=False)
            rejected = runner.verify_ras_write_capture(missing_candidate)
            self.assertFalse(rejected["passed"])
            self.assertTrue(any("candidate write" in item for item in rejected["errors"]))

    def test_explicit_restore_capture_requires_two_prior_stages_and_one_candidate(self):
        with tempfile.TemporaryDirectory(prefix="t64-ras-write-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            capture = directory / "raw-v3.txt"
            synthetic_capture(capture, explicit_restore=True, timestamped=False)
            result = runner.verify_ras_write_capture(capture, expected_build_id="test-build-01")
            self.assertTrue(result["passed"], result["errors"])
            self.assertEqual(result["checks"]["timing_write_records"], 3)
            self.assertEqual(result["checks"]["timing_sample_records"], 77)

            missing_stage = directory / "missing-irest-stage.txt"
            synthetic_capture(missing_stage, explicit_restore=True, stage_irest_write=False)
            rejected = runner.verify_ras_write_capture(missing_stage)
            self.assertFalse(rejected["passed"])
            self.assertTrue(any("STAGE_PAK_IREST2" in item for item in rejected["errors"]))

            missing_candidate = directory / "missing-explicit-candidate.txt"
            synthetic_capture(missing_candidate, explicit_restore=True, candidate_write=False)
            rejected = runner.verify_ras_write_capture(missing_candidate)
            self.assertFalse(rejected["passed"])
            self.assertTrue(any("PAK_EREST2" in item for item in rejected["errors"]))

            missing_retention = directory / "missing-candidate-retention.txt"
            synthetic_capture(missing_retention, explicit_restore=True, candidate_retention_check=0)
            rejected = runner.verify_ras_write_capture(missing_retention)
            self.assertFalse(rejected["passed"])
            self.assertTrue(any("long-dwell retention policy" in item for item in rejected["errors"]))

    def test_full_c_formatted_meta_is_framed_and_verifies_done_crc(self):
        probe_dir = Path(__file__).resolve().parent
        build_id = "ras-pak-explicit-restore-4-to-2-candidate-dwell-meta-deadbeef01"
        with tempfile.TemporaryDirectory(prefix="t64-ras-format-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            executable = directory / "test_record_format"
            compile_result = subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", str(probe_dir),
                 str(probe_dir / "test_record_format.c"), "-o", str(executable)],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            self.assertEqual(compile_result.returncode, 0, compile_result.stdout)
            format_result = subprocess.run(
                [str(executable), build_id], text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            self.assertEqual(format_result.returncode, 0, format_result.stdout)
            meta_line = format_result.stdout

            self.assertTrue(meta_line.endswith("\n"))
            self.assertEqual(meta_line.count("\n"), 1)
            self.assertGreater(len(meta_line.encode("utf-8")), 479)
            self.assertLess(len(meta_line.encode("utf-8")), 1024)
            self.assertIn(f"build_id={build_id},", meta_line)

            capture = directory / "raw.txt"
            synthetic_capture(capture, build_id=build_id, explicit_restore=True,
                              meta_line=meta_line, timestamped=False)
            raw_records = capture.read_bytes().splitlines(keepends=True)
            self.assertTrue(raw_records[1].startswith(b"T64RAS,META,"))
            self.assertTrue(raw_records[1].endswith(b"\n"))
            self.assertTrue(raw_records[2].startswith(b"T64RAS,ADDR,"))
            self.assertNotIn(b"T64RAS,ADDR,", raw_records[1])

            result = runner.verify_ras_write_capture(capture, expected_build_id=build_id)
            self.assertTrue(result["passed"], result["errors"])
            self.assertEqual(str(result["emit_line_count"]), result["done"]["lines"])
            self.assertEqual(result["emit_crc32"], result["done"]["crc32"])

    def test_terminal_suffix_waits_for_aux_idle_and_preserves_raw_chunks(self):
        stream = queue.Queue()
        chunks = [
            b"\xffT64RAS,AUX_IDLE,ready=1\n",
            b"trailing\x00",
        ]

        def publish_suffix() -> None:
            for chunk in chunks:
                stream.put(chunk)

        publisher = threading.Timer(0.02, publish_suffix)
        publisher.start()
        captured = bytearray()

        def consume(chunk: bytes) -> bool:
            captured.extend(chunk)
            return b"AUX_IDLE" in captured

        self.assertTrue(runner.drain_terminal_suffix(
            stream, consume, aux_idle_seen=False, wait_for_aux_idle=True, timeout_seconds=1.0
        ))
        publisher.join()
        self.assertEqual(bytes(captured), b"".join(chunks))

    def test_terminal_suffix_missing_aux_idle_stops_at_stream_close(self):
        stream = queue.Queue()
        stream.put(b"T64RAS,DONE,status=passed\n")
        stream.put(None)
        captured = bytearray()

        def consume(chunk: bytes) -> bool:
            captured.extend(chunk)
            return b"AUX_IDLE" in captured

        self.assertFalse(runner.drain_terminal_suffix(
            stream, consume, aux_idle_seen=False, wait_for_aux_idle=True, timeout_seconds=1.0
        ))
        self.assertEqual(bytes(captured), b"T64RAS,DONE,status=passed\n")

    def test_raw_capture_is_exclusive_marker_bound_and_byte_preserving(self):
        with tempfile.TemporaryDirectory(prefix="t64-ras-write-", dir=SCRATCH) as tmp:
            raw_path = Path(tmp) / "usb_raw.bin"
            session_id = "123e4567-e89b-42d3-a456-426614174000"
            capture = runner.RawCapture(raw_path, session_id)
            marker = runner.RUNNER_SESSION_HEADER_PREFIX + session_id.encode() + b"\n"
            self.assertEqual(raw_path.read_bytes(), marker)
            with self.assertRaises(FileExistsError):
                runner.RawCapture(raw_path, session_id)
            payload = b"T64RAS,START\r\n\xff\x00tail"
            capture.write(payload)
            capture.close()
            self.assertEqual(raw_path.read_bytes(), marker + payload)
            run_meta = {"runner_session_id": session_id, "runner_session_marker_flushed": True,
                        **capture.receipt_fields()}
            self.assertTrue(runner.validate_runner_capture_binding(raw_path, run_meta)["passed"])
            raw_path.write_bytes(marker + payload + b"tamper")
            self.assertFalse(runner.validate_runner_capture_binding(raw_path, run_meta)["passed"])

    def test_run_verifier_binds_raw_payload_to_uuid_and_guest_receipt(self):
        with tempfile.TemporaryDirectory(prefix="t64-ras-write-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            payload_path = directory / "payload.txt"
            synthetic_capture(payload_path, implicit_restore=True, timestamped=False)
            payload = payload_path.read_bytes()
            session_id = "123e4567-e89b-42d3-a456-426614174000"
            marker = runner.RUNNER_SESSION_HEADER_PREFIX + session_id.encode() + b"\n"
            raw_path = directory / "usb_raw.bin"
            raw_path.write_bytes(marker + payload)
            display_path = directory / "usb_log.txt"
            display_path.write_text("timestamped display log\n", encoding="utf-8")
            display_bytes = display_path.read_bytes()
            run_meta_path = directory / "run_meta.json"
            raw_bytes = raw_path.read_bytes()
            run_meta_path.write_text(json.dumps({
                "schema": runner.RAS_WRITE_RUN_SCHEMA,
                "runner_session_id": session_id,
                "runner_session_marker_flushed": True,
                "raw_capture_path": raw_path.name,
                "capture_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "capture_size_bytes": len(raw_bytes),
                "capture_payload_sha256": hashlib.sha256(payload).hexdigest(),
                "capture_payload_size_bytes": len(payload),
                "capture_log": {"path": display_path.name, "sha256": hashlib.sha256(display_bytes).hexdigest(),
                                "bytes": len(display_bytes)},
            }), encoding="utf-8")
            result = runner.verify_ras_run_artifacts(
                display_path, raw_path, run_meta_path, expected_build_id="test-build-01")
            self.assertTrue(result["passed"], result["errors"])
            raw_path.write_bytes(raw_bytes + b"tampered")
            rejected = runner.verify_ras_run_artifacts(
                display_path, raw_path, run_meta_path, expected_build_id="test-build-01")
            self.assertFalse(rejected["passed"])
            self.assertTrue(any("capture binding" in item for item in rejected["errors"]))

    def test_valid_ras_receipt_reaches_runner_without_tick_prediction(self):
        with tempfile.TemporaryDirectory(prefix="t64-ras-write-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            repo, private, receipt_path, receipt = self.context(directory)
            output = private / "capture"

            class SessionReached(Exception):
                pass

            with patch.object(runner, "ROOT", repo), \
                    patch.object(runner, "PRIVATE_ROOT", private), \
                    patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner, "deployer_version", return_value="test host build"), \
                    patch.object(runner, "repo_commit", return_value=receipt["source_commit_full"]), \
                    patch.object(runner.live, "guard") as guard, \
                    patch.object(runner, "sc64_session", side_effect=SessionReached) as session, \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py", "--rom", receipt["rom"],
                        "--expect-sha", receipt["rom_sha256"], "--done-prefix", "T64RAS,DONE",
                        "--output", str(output), "--build-receipt", str(receipt_path),
                    ]):
                with self.assertRaises(SessionReached):
                    runner.main()
            guard.assert_called_once()
            session.assert_called_once()
            self.assertFalse(output.exists())

    def test_markerless_ras_receipt_and_legacy_generic_path_fail_before_guard(self):
        with tempfile.TemporaryDirectory(prefix="t64-ras-write-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            rom = directory / "markerless.z64"
            rom.write_bytes(b"no identity marker")
            receipt = directory / "build_receipt.json"
            receipt.write_text(json.dumps({"schema": runner.RAS_WRITE_BUILD_SCHEMA}), encoding="utf-8")
            with patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner.live, "guard", side_effect=AssertionError("guard reached")), \
                    patch.object(runner, "sc64_session", side_effect=AssertionError("SC64 reached")), \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py", "--rom", str(rom), "--expect-sha", sha256(rom),
                        "--done-prefix", "T64RAS,DONE", "--output", str(directory / "capture"),
                        "--build-receipt", str(receipt),
                    ]):
                with self.assertRaisesRegex(SystemExit, "RAS write ROM identity marker is missing"):
                    runner.main()

            generic = directory / "generic.json"
            generic.write_text(json.dumps({"schema": "generic_receipt"}), encoding="utf-8")
            with patch.object(runner, "live") as live_mock, \
                    patch.object(runner, "sc64_session") as session_mock, \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py", "--rom", str(rom), "--expect-sha", sha256(rom),
                        "--done-prefix", "CUSTOM,DONE", "--output", str(directory / "legacy"),
                        "--build-receipt", str(generic), "--scope", "legacy-diagnostic",
                    ]):
                with self.assertRaisesRegex(SystemExit, "legacy-diagnostic physical acquisition is disabled"):
                    runner.main()
            live_mock.guard.assert_not_called()
            session_mock.assert_not_called()

    def test_markerless_generic_receipt_with_custom_prefix_fails_before_guard(self):
        with tempfile.TemporaryDirectory(prefix="t64-ras-write-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            rom = directory / "markerless.z64"
            rom.write_bytes(b"generic markerless image")
            receipt = directory / "build_receipt.json"
            receipt.write_text(json.dumps({"schema": "generic_receipt"}), encoding="utf-8")
            with patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner.live, "guard", side_effect=AssertionError("guard reached")), \
                    patch.object(runner, "sc64_session", side_effect=AssertionError("SC64 reached")), \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py", "--rom", str(rom), "--expect-sha", sha256(rom),
                        "--done-prefix", "CUSTOM,DONE", "--output", str(directory / "capture"),
                        "--build-receipt", str(receipt),
                    ]):
                with self.assertRaisesRegex(SystemExit, "stock RDRAM build receipt or a dedicated RAS write build receipt"):
                    runner.main()

    def test_ras_marker_cannot_use_custom_prefix(self):
        with tempfile.TemporaryDirectory(prefix="t64-ras-write-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            rom = directory / "ras.z64"
            rom.write_bytes(b"identity t64_rdram_ras_probe_v4")
            receipt = directory / "build_receipt.json"
            receipt.write_text(json.dumps({"schema": runner.RAS_WRITE_BUILD_SCHEMA}), encoding="utf-8")
            with patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner.live, "guard", side_effect=AssertionError("guard reached")), \
                    patch.object(runner, "sc64_session", side_effect=AssertionError("SC64 reached")), \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py", "--rom", str(rom), "--expect-sha", sha256(rom),
                        "--done-prefix", "CUSTOM,DONE", "--output", str(directory / "capture"),
                        "--build-receipt", str(receipt),
                    ]):
                with self.assertRaisesRegex(SystemExit, "requires the canonical T64RAS,DONE prefix"):
                    runner.main()


if __name__ == "__main__":
    unittest.main()

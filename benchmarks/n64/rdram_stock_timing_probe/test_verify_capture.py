from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_cases
import verify_capture as verifier


ROOT = Path(__file__).resolve().parents[3]
PREDICTION_PATH = ROOT / "docs/research_notes/rdram_stock_timing_prediction_v1.json"


def _record(kind: str, fields: str = "") -> str:
    return f"T64RDRAMSTOCK,{kind}{',' + fields if fields else ''}\n"


def _rechecksum(log: str) -> str:
    crc = 0
    for line in log.splitlines():
        kind = line[len(verifier.TOKEN):].split(",", 1)[0]
        if kind not in ("START", "META", "DONE", "AUX_IDLE"):
            crc = zlib.crc32((line + "\n").encode(), crc)
    done = next(line for line in log.splitlines() if line.startswith(verifier.TOKEN + "DONE,"))
    old_crc = done.split("crc32=", 1)[1].split(",", 1)[0]
    new_done = done.replace("crc32=" + old_crc, f"crc32={crc:08x}", 1)
    return log.replace(done, new_done, 1)


def _case_digest(case: dict, pi_window: bytes) -> int:
    return verifier.expected_digest(case, pi_window)


def synthetic_capture() -> tuple[str, dict, dict, dict]:
    """Produce a clearly synthetic log with the strict v2 record contract."""
    case_list = {
        "schema": "t64_rdram_stock_cases_v1",
        "seed": gen_cases.SEED,
        "reps": gen_cases.REPS,
        "slice_bytes": gen_cases.SLICE_BYTES,
        "slices": gen_cases.SLICES,
        "families": list(gen_cases.FAMILIES),
        "cases": gen_cases.build_cases(),
    }
    prediction = json.loads(PREDICTION_PATH.read_text(encoding="utf-8"))
    prediction["sha256"] = hashlib.sha256(PREDICTION_PATH.read_bytes()).hexdigest()
    case_hash = hashlib.sha256(json.dumps(case_list, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    receipt = {
        "build_id": "synthetic-fixture",
        "rom_sha256": "1" * 64,
        "case_list_sha256": case_hash,
        "prediction_sha256": prediction["sha256"],
    }
    records = [_record("START", f"rom={verifier.ROM_ID}")]
    records.append(_record("META", f"schema=t64_rdram_stock_timing_v2,build_id={receipt['build_id']},"
                           f"seed=0x{gen_cases.SEED:08x},count_hz={verifier.COUNT_HZ},memory_size={8 * verifier.MIB},"
                           f"expanded=1,reps={gen_cases.REPS},cases={len(case_list['cases'])},usb_log=1,"
                           "vi_before=00000003,mi_version=00000002"))
    for s in case_list["slices"]:
        records.append(_record("MAP", f"slice={s['index']},base={s['base']:08x},bytes={s['bytes']},"
                               f"selector={s['selector']},chip={2 * s['index']},id={s['device_id']}"))
    records += [
        _record("ADDR", "name=heap_end,phys=00070000,bytes=0,note=runtime_boundary"),
        _record("ADDR", "name=stack,phys=007ff000,bytes=0,note=runtime_boundary"),
    ]
    for s in range(4):
        base = s * verifier.SLICE_BYTES
        records += [
            _record("ADDR", f"name=cpu_s{s},phys={base + 0x80000:08x},bytes={verifier.CPU_BYTES}"),
            _record("ADDR", f"name=write_s{s},phys={base + 0x90000:08x},bytes={verifier.CPU_BYTES}"),
            _record("ADDR", f"name=sp_s{s},phys={base + 0xA0000:08x},bytes={verifier.SP_BYTES}"),
            _record("ADDR", f"name=pi_s{s},phys={base + 0x100000:08x},bytes={verifier.PI_BYTES}"),
        ]
    for snapshot in ("boot", "end"):
        for s, entry in enumerate(case_list["slices"]):
            regs = ",".join(f"{n}={0x1000 + s * 0x100 + i:08x}"
                            for i, n in enumerate(verifier.REG_FIELDS))
            records.append(_record("REG", f"snapshot={snapshot},slice={s},selector={entry['selector']},"
                                   f"chip={2*s},id={entry['device_id']},{regs}"))
    for snapshot in ("boot", "end"):
        records.append(_record("RI", f"snapshot={snapshot},mode=00000001,config=00000002,current_load=00000003,"
                               "select=00000004,refresh=00000005,latency=00000006,rerror=00000000,werror=00000000"))
        records.append(_record("DOM1", f"snapshot={snapshot},lat=5,pwd=5,pgs=15,rls=1"))
    records.append(_record("VI", "snapshot=boot,control=00000000"))
    base = 0x10001234
    offset = (0x10000 - (base & 0xFFFF)) & 0xFFFF
    source = base + offset
    window = verifier.payload(verifier.PI_ASSET_BYTES)[offset:offset + verifier.PI_BYTES]
    pi_crc = zlib.crc32(window) & 0xFFFFFFFF
    records.append(_record("ADDR", f"name=pi_source,phys={source:08x},bytes={verifier.PI_BYTES},asset_base={base:08x}"))
    records.append(_record("PI_ASSET", f"bytes={verifier.PI_BYTES},transfer_bytes={verifier.PI_BYTES},"
                           f"asset_size={verifier.PI_ASSET_BYTES},source_phys={source:08x},asset_phys={base:08x},"
                           f"offset={offset},ref_crc32={pi_crc:08x}"))
    for i in range(0, len(case_list["cases"]), 5):
        names = ":".join(c["name"] for c in case_list["cases"][i:i + 5])
        records.append(_record("ORDER", f"start={i},names={names}"))
    for case in case_list["cases"]:
        records.append(_record("VICHECK", f"case={case['name']},control=00000000"))
    records.append(_record("VI", "snapshot=end,control=00000000"))
    for ci, case in enumerate(case_list["cases"]):
        if case["family"] == "loop_control":
            ticks0 = 6144
        elif case["family"] == "row_hit":
            ticks0 = case["operations"] * 18
        elif case["family"] == "row_miss":
            ticks0 = case["operations"] * 22
        elif case["family"] == "cached_fill":
            ticks0 = case["operations"] * 19
        elif case["family"] == "uncached_seq_read":
            ticks0 = case["operations"] * 16
        elif case["family"] == "uncached_seq_write":
            ticks0 = case["operations"] * 6
        elif case["family"] == "pi_to_rdram":
            ticks0 = 820000
        elif case["family"] == "sp_rdram_to_dmem":
            ticks0 = 170 * case["operations"]
        else:
            ticks0 = 180 * case["operations"]
        ticks = [ticks0 + j for j in range(gen_cases.REPS)]
        start = [1000000 + ci * 10000000 + j * 2000000 for j in range(gen_cases.REPS)]
        end = [a + b for a, b in zip(start, ticks, strict=True)]
        digest = _case_digest(case, window)
        records.append(_record("CASE", f"name={case['name']},family={verifier.FAMILY_IDS[case['family']]},"
                               f"slice={case['slice']},selector={case['selector']},address={case['address']:08x},"
                               f"aux={case['aux']:08x},operations={case['operations']},bytes={case['bytes']},"
                               f"transfer_bytes={case['transfer_bytes']},start={':'.join(map(str, start))},"
                               f"end={':'.join(map(str, end))},ticks={':'.join(map(str, ticks))},"
                               f"data_crc32={':'.join(f'{digest:08x}' for _ in ticks)},status={':'.join('1' for _ in ticks)}"))
    crc = 0
    for line in records:
        kind = line[len(verifier.TOKEN):].split(",", 1)[0]
        if kind not in ("START", "META", "DONE", "AUX_IDLE"):
            crc = zlib.crc32(line.encode(), crc)
    records.append(_record("DONE", f"status=passed,cases={len(case_list['cases'])},crc32={crc:08x},"
                           "rdram_regs_same=1,ri_timing_same=1,ri_errors_same=1,dom1_same=1,vi_off=1,pattern_sink=00000000"))
    return "".join(records), receipt, case_list, prediction


class VerifyCaptureTests(unittest.TestCase):
    def test_accepts_complete_synthetic_capture(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        result = verifier.verify(log, receipt, case_list)
        self.assertEqual(result["evidence_class"], "UNBOUND")
        self.assertEqual(len(result["cases"]), 33)
        self.assertEqual(result["pi_comparison_domain"], "in_domain")
        self.assertEqual(result["prediction_comparison"]["status"], "not_requested")

    def test_analytic_count_bands_are_optional_and_never_labeled_sim_tick(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        result = verifier.verify(log, receipt, case_list, prediction)
        self.assertEqual(result["prediction_comparison"]["status"], "scored")
        self.assertEqual(result["prediction_comparison"]["kind"], "ANALYTIC_COUNT_TICK_BOUNDS")
        self.assertNotIn("sim_tick", result)

    def test_scores_frozen_tick_prediction_per_case(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        prediction["prediction_class"] = "SIM-TICK-PHYS-CALIBRATED"
        prediction["sim_tick"] = {"status": "frozen"}
        prediction["case_list_sha256"] = receipt["case_list_sha256"]
        loop = next(case for case in case_list["cases"] if case["family"] == "loop_control")
        loop_ticks_per_op = 6145 / loop["operations"]
        prediction["case_predictions"] = {}
        for case in case_list["cases"]:
            if case["family"] == "loop_control":
                ticks = 6145
            elif case["family"] == "row_hit":
                ticks = case["operations"] * 18 + 1
            elif case["family"] == "row_miss":
                ticks = case["operations"] * 22 + 1
            elif case["family"] == "cached_fill":
                ticks = case["operations"] * 19 + 1
            elif case["family"] == "uncached_seq_read":
                ticks = case["operations"] * 16 + 1
            elif case["family"] == "uncached_seq_write":
                ticks = case["operations"] * 6 + 1
            elif case["family"] == "pi_to_rdram":
                ticks = 820001
            else:
                ticks = 170 * case["operations"] + 1
            median = ticks / case["operations"]
            if case["family"] in ("row_hit", "row_miss"):
                median -= loop_ticks_per_op
            prediction["case_predictions"][case["name"]] = {
                "family": case["family"],
                "slice": case["slice"],
                "metric": verifier.PREDICTION_METRICS[case["family"]],
                "low": median * 0.9,
                "median": median,
                "high": median * 1.1,
            }
        prediction["sha256"] = "2" * 64
        receipt["prediction_sha256"] = prediction["sha256"]
        result = verifier.verify(log, receipt, case_list, prediction)
        self.assertEqual(len(result["prediction_comparison"]["checks"]), 33)
        self.assertEqual(result["prediction_comparison"]["checks"][0]["metric"],
                         verifier.PREDICTION_METRICS[case_list["cases"][0]["family"]])
        self.assertTrue(all(row["outcome"] == "in_bounds"
                            for row in result["prediction_comparison"]["checks"]))

    def test_invalid_optional_tick_band_does_not_invalidate_capture(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        prediction["prediction_class"] = "SIM-TICK-PHYS-CALIBRATED"
        prediction["sim_tick"] = {"status": "frozen"}
        prediction["case_list_sha256"] = receipt["case_list_sha256"]
        prediction["case_predictions"] = {
            row["name"]: {
                "family": row["family"], "slice": row["slice"],
                "metric": verifier.PREDICTION_METRICS[row["family"]],
                "low": 0.001, "median": 100.0, "high": 1_000_000_000.0,
            }
            for row in case_list["cases"]
        }
        prediction["sha256"] = "3" * 64
        receipt["prediction_sha256"] = prediction["sha256"]
        result = verifier.verify(log, receipt, case_list, prediction)
        self.assertEqual(result["evidence_class"], "UNBOUND")
        self.assertEqual(result["prediction_comparison"]["status"], "invalid")
        self.assertIn("excessively wide", result["prediction_comparison"]["error"])

    def test_caller_cannot_label_synthetic_capture_as_physical(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        with self.assertRaises(TypeError):
            verifier.verify(log, receipt, case_list, prediction, "MEASURED-PHYS")

    def test_row_read_integrity_is_order_sensitive(self) -> None:
        _, _, case_list, _ = synthetic_capture()
        case = next(c for c in case_list["cases"] if c["family"] == "row_hit")
        swapped = dict(case, address=case["aux"], aux=case["address"])
        self.assertNotEqual(
            verifier.expected_digest(case, b""),
            verifier.expected_digest(swapped, b""),
        )

    def test_rejects_modified_case_checksum(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        target = case_list["cases"][0]["name"]
        original = next(line for line in log.splitlines() if f"CASE,name={target}," in line)
        changed = original.replace("data_crc32=", "data_crc32=")
        fields = changed.split(",")
        for i, part in enumerate(fields):
            if part.startswith("data_crc32="):
                values = part.partition("=")[2].split(":")
                values[0] = f"{(int(values[0], 16) ^ 1):08x}"
                fields[i] = "data_crc32=" + ":".join(values)
                break
        altered = log.replace(original, ",".join(fields))
        with self.assertRaises(verifier.VerifyError):
            verifier.verify(altered, receipt, case_list, prediction)

    def test_rejects_changed_timing_register(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        changed = log.replace("snapshot=end,slice=0,selector=0,chip=0,id=0,r2_delay=00001000",
                              "snapshot=end,slice=0,selector=0,chip=0,id=0,r2_delay=00001001")
        self.assertNotEqual(log, changed)
        with self.assertRaises(verifier.VerifyError):
            verifier.verify(changed, receipt, case_list, prediction)

    def test_allows_dynamic_refresh_row_cursor_to_advance(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        changed = log.replace(
            "snapshot=end,slice=0,selector=0,chip=0,id=0,r2_delay=00001000,r3_mode=00001001,"
            "r4_ref_interval=00001002,r5_ref_row=00001003",
            "snapshot=end,slice=0,selector=0,chip=0,id=0,r2_delay=00001000,r3_mode=00001001,"
            "r4_ref_interval=00001002,r5_ref_row=80000100",
            1,
        )
        self.assertNotEqual(log, changed)
        changed = _rechecksum(changed)
        result = verifier.verify(changed, receipt, case_list, prediction)
        self.assertEqual(result["evidence_class"], "UNBOUND")
        self.assertTrue(any(row["snapshot"] == "end" and row["r5_ref_row"] == "80000100"
                            for row in result["rdram_registers"]))

    def test_rejects_changed_documented_readable_rerror(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        changed = log.replace("snapshot=end,mode=00000001,config=00000002,current_load=00000003,"
                              "select=00000004,refresh=00000005,latency=00000006,rerror=00000000,werror=00000000",
                              "snapshot=end,mode=00000001,config=00000002,current_load=00000003,"
                              "select=00000004,refresh=00000005,latency=00000006,rerror=00000001,werror=00000000")
        self.assertNotEqual(log, changed)
        with self.assertRaises(verifier.VerifyError):
            verifier.verify(changed, receipt, case_list, prediction)

    def test_allows_changed_write_only_werror_readback(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        changed = log.replace(
            "snapshot=end,mode=00000001,config=00000002,current_load=00000003,"
            "select=00000004,refresh=00000005,latency=00000006,rerror=00000000,werror=00000000",
            "snapshot=end,mode=00000001,config=00000002,current_load=00000003,"
            "select=00000004,refresh=00000005,latency=00000006,rerror=00000000,werror=00008000",
            1,
        )
        self.assertNotEqual(log, changed)
        changed = _rechecksum(changed)
        result = verifier.verify(changed, receipt, case_list, prediction)
        self.assertEqual(result["evidence_class"], "UNBOUND")
        end_ri = next(item for item in result["ri_registers"] if item["snapshot"] == "end")
        self.assertEqual(end_ri["werror"], "00008000")

    def test_rejects_missing_per_case_vi_check(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        target = case_list["cases"][0]["name"]
        line = next(line for line in log.splitlines() if f"VICHECK,case={target}," in line)
        changed = log.replace(line + "\n", "", 1)
        with self.assertRaises(verifier.VerifyError):
            verifier.verify(changed, receipt, case_list, prediction)

    def test_rejects_changed_done_crc(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        done = next(line for line in log.splitlines() if line.startswith("T64RDRAMSTOCK,DONE,"))
        fields = done.rsplit("crc32=", 1)
        crc_and_tail = fields[1].split(",", 1)
        bad_crc = int(crc_and_tail[0], 16) ^ 1
        changed_done = fields[0] + "crc32=" + f"{bad_crc:08x}" + ("," + crc_and_tail[1] if len(crc_and_tail) > 1 else "")
        changed = log.replace(done, changed_done)
        self.assertNotEqual(log, changed)
        with self.assertRaises(verifier.VerifyError):
            verifier.verify(changed, receipt, case_list, prediction)

    def test_rejects_missing_rdram_raw_id(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        changed = log.replace(",r2_delay=00001000", "", 1)
        self.assertNotEqual(log, changed)
        with self.assertRaises(verifier.VerifyError):
            verifier.verify(changed, receipt, case_list, prediction)

    def _physical_run_fixture(self, root: Path) -> tuple[dict, dict, Path, Path, Path]:
        capture = root / "usb_log.txt"
        upload_log = root / "upload.log"
        readback_log = root / "readback.log"
        readback = root / "uploaded_rom_readback.z64"
        run_meta_path = root / "run_meta.json"
        receipt_path = root / "build_receipt.json"
        rom = root / "candidate.z64"
        capture.write_text("T64RDRAMSTOCK,DONE,status=passed\\n", encoding="utf-8")
        upload_log.write_text("upload completed\\n", encoding="utf-8")
        readback_log.write_text("dump completed\\n", encoding="utf-8")
        rom_bytes = b"final ROM image bytes"
        rom.write_bytes(rom_bytes)
        readback.write_bytes(rom_bytes)
        receipt = {
            "schema": "t64_rdram_stock_build_receipt_v1",
            "dirty_sources": False,
            "source_commit_full": "a" * 40,
            "physical_runner_path": "scripts/run_rdram_probe_physical.py",
            "physical_runner_sha256": "b" * 64,
            "rom": str(rom.resolve()),
            "rom_sha256": hashlib.sha256(rom_bytes).hexdigest(),
            "rom_bytes": len(rom_bytes),
            "case_count": 33,
            "case_list_sha256": "c" * 64,
            "prediction_sha256": "d" * 64,
        }
        receipt_path.write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
        run_meta = {
            "schema": verifier.RUN_META_SCHEMA,
            "status": "captured",
            "terminal": "DONE",
            "physical_run_performed": True,
            "done_prefix": "T64RDRAMSTOCK,DONE",
            "repo_commit": "c" * 40,
            "candidate_source_commit": receipt["source_commit_full"],
            "build_receipt_path": str(receipt_path.resolve()),
            "build_receipt_sha256": verifier.sha256(receipt_path),
            "runner_path": receipt["physical_runner_path"],
            "runner_sha256": receipt["physical_runner_sha256"],
            "rom": receipt["rom"],
            "rom_sha256": receipt["rom_sha256"],
            "rom_bytes": receipt["rom_bytes"],
            "uploaded": True,
            "console_id_expected": verifier.EXPECTED_CONSOLE_ID,
            "console_identity": "SC64 identify: SCv2",
            "port": "ftdi://s:0x0403:0x6014:SC64A9NQ69",
            "upload": {"returncode": 0, "status": "passed", "log_path": upload_log.name,
                       "log_sha256": verifier.sha256(upload_log), "log_bytes": upload_log.stat().st_size},
            "upload_readback": {"returncode": 0, "status": "passed", "address": 0,
                                "path": readback.name, "sha256": verifier.sha256(readback),
                                "bytes": readback.stat().st_size, "log_path": readback_log.name,
                                "log_sha256": verifier.sha256(readback_log),
                                "log_bytes": readback_log.stat().st_size},
            "capture_log": {"path": capture.name, "sha256": verifier.sha256(capture),
                            "bytes": capture.stat().st_size},
        }
        run_meta_path.write_text(json.dumps(run_meta, sort_keys=True), encoding="utf-8")
        return receipt, run_meta, run_meta_path, capture, receipt_path

    def test_identity_bound_run_meta_without_tick_derives_physical_class(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt, run_meta, run_meta_path, capture, receipt_path = self._physical_run_fixture(root)
            with patch.object(verifier.physical_runner, "PRIVATE_ROOT", root):
                evidence = verifier.evidence_class_from_run_meta(
                    run_meta, run_meta_path, capture, receipt_path, receipt, {})
            self.assertEqual(evidence, "MEASURED-PHYS")

    def test_rejects_identity_bound_run_meta_with_wrong_ftdi_serial(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt, run_meta, run_meta_path, capture, receipt_path = self._physical_run_fixture(root)
            run_meta["port"] = "ftdi://s:0x0403:0x6014:SC64WRONG"
            run_meta_path.write_text(json.dumps(run_meta, sort_keys=True), encoding="utf-8")
            with patch.object(verifier.physical_runner, "PRIVATE_ROOT", root):
                with self.assertRaisesRegex(verifier.VerifyError, "FTDI port serial"):
                    verifier.evidence_class_from_run_meta(
                        run_meta, run_meta_path, capture, receipt_path, receipt, {})

    def test_complete_identity_bound_capture_is_measured_without_tick(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt, run_meta, run_meta_path, capture, receipt_path = self._physical_run_fixture(root)
            log, synthetic_receipt, case_list, _ = synthetic_capture()
            capture.write_text(log, encoding="utf-8")
            receipt.update({
                "build_id": synthetic_receipt["build_id"],
                "case_list_sha256": synthetic_receipt["case_list_sha256"],
                "case_count": len(case_list["cases"]),
            })
            receipt_path.write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
            run_meta["build_receipt_sha256"] = verifier.sha256(receipt_path)
            run_meta["capture_log"].update({
                "sha256": verifier.sha256(capture), "bytes": capture.stat().st_size,
            })
            run_meta_path.write_text(json.dumps(run_meta, sort_keys=True), encoding="utf-8")
            with patch.object(verifier.physical_runner, "PRIVATE_ROOT", root):
                result = verifier.verify(
                    log, receipt, case_list, run_meta=run_meta, run_meta_path=run_meta_path,
                    capture_path=capture, receipt_path=receipt_path)
            self.assertEqual(result["evidence_class"], "MEASURED-PHYS")
            self.assertEqual(result["prediction_comparison"]["status"], "not_requested")

    def test_fake_run_meta_and_build_receipt_cannot_derive_physical_class(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt, run_meta, run_meta_path, capture, receipt_path = self._physical_run_fixture(root)
            receipt["schema"] = "wrong-schema"
            receipt_path.write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
            run_meta["build_receipt_sha256"] = verifier.sha256(receipt_path)
            run_meta_path.write_text(json.dumps(run_meta, sort_keys=True), encoding="utf-8")
            with patch.object(verifier.physical_runner, "PRIVATE_ROOT", root), self.assertRaisesRegex(
                    verifier.VerifyError, "clean stock build receipt"):
                verifier.evidence_class_from_run_meta(
                    run_meta, run_meta_path, capture, receipt_path, receipt, {})

    def test_rejects_run_meta_with_wrong_sc64_readback(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt, run_meta, run_meta_path, capture, receipt_path = self._physical_run_fixture(root)
            readback_path = root / run_meta["upload_readback"]["path"]
            readback_path.write_bytes(b"different ROM image")
            with patch.object(verifier.physical_runner, "PRIVATE_ROOT", root):
                with self.assertRaises(verifier.VerifyError):
                    verifier.evidence_class_from_run_meta(
                        run_meta, run_meta_path, capture, receipt_path, receipt, {})

    def test_rejects_run_meta_bound_to_a_different_build_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt, run_meta, run_meta_path, capture, receipt_path = self._physical_run_fixture(root)
            run_meta["build_receipt_sha256"] = "0" * 64
            run_meta_path.write_text(json.dumps(run_meta, sort_keys=True), encoding="utf-8")
            with patch.object(verifier.physical_runner, "PRIVATE_ROOT", root):
                with self.assertRaises(verifier.VerifyError):
                    verifier.evidence_class_from_run_meta(
                        run_meta, run_meta_path, capture, receipt_path, receipt, {})

    def test_saved_prediction_must_match_the_prediction_being_scored(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            case_list = {"schema": "test-case-list"}
            saved_prediction = {"schema": "saved-prediction"}
            prediction_path = root / "prediction.json"
            prediction_path.write_text(json.dumps(saved_prediction), encoding="utf-8")
            receipt_path = root / "build_receipt.json"
            receipt = {
                "schema": "t64_rdram_stock_build_receipt_v1",
                "prediction_path": str(prediction_path),
                "prediction_sha256": verifier.sha256(prediction_path),
                "case_list_sha256": hashlib.sha256(
                    json.dumps(case_list, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
            }
            (root / "case_list.json").write_text(json.dumps(case_list), encoding="utf-8")
            prediction = {"schema": "different-prediction", "sha256": verifier.sha256(prediction_path)}
            with self.assertRaisesRegex(verifier.VerifyError, "differs from the saved frozen prediction"):
                verifier._revalidate_saved_tick_preregistration(
                    receipt, receipt_path, case_list, prediction)

    def test_saved_tick_receipt_chain_is_revalidated(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            case_list = {"schema": "test-case-list"}
            prediction_body = {"schema": "saved-prediction"}
            prediction_path = root / "prediction.json"
            prediction_path.write_text(json.dumps(prediction_body), encoding="utf-8")
            receipt_path = root / "build_receipt.json"
            receipt = {
                "schema": "t64_rdram_stock_build_receipt_v1",
                "prediction_path": str(prediction_path),
                "prediction_sha256": verifier.sha256(prediction_path),
                "case_list_sha256": hashlib.sha256(
                    json.dumps(case_list, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
            }
            (root / "case_list.json").write_text(json.dumps(case_list), encoding="utf-8")
            prediction = {**prediction_body, "sha256": verifier.sha256(prediction_path)}
            with patch.object(verifier.physical_runner, "validate_stock_tick_preregistration",
                              side_effect=ValueError("execution receipt rejected")) as validate:
                with self.assertRaisesRegex(verifier.VerifyError, "execution receipt rejected"):
                    verifier._revalidate_saved_tick_preregistration(
                        receipt, receipt_path, case_list, prediction)
            validate.assert_called_once_with(receipt, receipt_path)

    def test_old_tick_metadata_is_ignored_for_physical_classification(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt, run_meta, run_meta_path, capture, receipt_path = self._physical_run_fixture(root)
            run_meta["tick_preregistration"] = {"stale": True}
            run_meta_path.write_text(json.dumps(run_meta, sort_keys=True), encoding="utf-8")
            with patch.object(verifier.physical_runner, "PRIVATE_ROOT", root):
                result = verifier.evidence_class_from_run_meta(
                    run_meta, run_meta_path, capture, receipt_path, receipt, {})
            self.assertEqual(result, "MEASURED-PHYS")


if __name__ == "__main__":
    unittest.main()

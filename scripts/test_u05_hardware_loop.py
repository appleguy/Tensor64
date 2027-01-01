#!/usr/bin/env python3
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zlib


MODULE = Path(__file__).with_name("u05_hardware_loop.py")
SPEC = importlib.util.spec_from_file_location("u05_hardware_loop", MODULE)
assert SPEC and SPEC.loader
LOOP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LOOP)

EXTRACTOR_SPEC = importlib.util.spec_from_file_location(
    "t64_hw_extract_test",
    Path(__file__).resolve().parents[1]
    / "benchmarks/n64/extract_hardware_telemetry.py",
)
assert EXTRACTOR_SPEC and EXTRACTOR_SPEC.loader
EXTRACTOR = importlib.util.module_from_spec(EXTRACTOR_SPEC)
EXTRACTOR_SPEC.loader.exec_module(EXTRACTOR)


class U05HardwareLoopClassificationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest_path = self.root / "manifest.json"
        self.manifest_path.write_text(
            json.dumps({"rom_build_id": "t64rom1:testdiagnostic"}),
            encoding="utf-8",
        )
        self.original_manifest = LOOP.MANIFEST
        LOOP.MANIFEST = self.manifest_path

    def tearDown(self):
        LOOP.MANIFEST = self.original_manifest
        self.temp.cleanup()

    def _capture(
        self,
        *,
        build_id: str = "t64rom1:testdiagnostic",
        stage: int | None = None,
        current: int = 0,
        total: int = 0,
        detail: int = 0,
        complete: bool = False,
    ) -> Path:
        capture = self.root / f"capture-{len(list(self.root.glob('capture-*')))}"
        capture.mkdir()
        image = bytearray(EXTRACTOR.IMAGE_SIZE)
        if stage is not None:
            live = bytearray(EXTRACTOR.LIVE_SIZE)
            live[:8] = EXTRACTOR.LIVE_MAGIC
            struct.pack_into(
                ">8I",
                live,
                8,
                7,
                stage,
                current,
                total,
                detail,
                1234,
                2,
                0,
            )
            struct.pack_into(
                ">I",
                live,
                40,
                zlib.crc32(live[:40]) & 0xFFFFFFFF,
            )
            image[
                EXTRACTOR.LIVE_OFFSET :
                EXTRACTOR.LIVE_OFFSET + EXTRACTOR.LIVE_SIZE
            ] = live
        (capture / "telemetry.sav").write_bytes(image)

        lines = [f"META,rom_build_id={build_id}"]
        if complete:
            for index in range(15):
                lines.append(
                    "T64BENCH,COST_PRIMITIVE,"
                    f"event_kind=RSP_GEMV_CHUNK,sample={index % 3}"
                )
            lines += ["STATUS,cost_primitives,passed", "T64BENCH,DONE"]
        (capture / "telemetry.txt").write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )
        (capture / "metadata.json").write_text(
            json.dumps(
                {
                    "rom_telemetry_association": {
                        "verified": True,
                        "rom_build_id": build_id,
                    },
                    "telemetry_extraction": {
                        "complete": complete,
                        "partial": not complete,
                        "validation": (
                            "validated-complete"
                            if complete
                            else "validated-partial"
                        ),
                    },
                }
            ),
            encoding="utf-8",
        )
        return capture

    def test_rsp_wait_wedge_requests_manual_reset(self):
        capture = self._capture(stage=31, current=15, total=20)
        result = LOOP.classify_capture(capture)
        self.assertEqual(result["state"], "incomplete")
        self.assertEqual(result["next_action"], "manual-reset-needed")
        self.assertIn("after_compute_submit", result["live_phase"])

    def test_stale_rom_is_never_misclassified(self):
        capture = self._capture(
            build_id="t64rom1:olderrom",
            stage=30,
            current=0,
            total=0,
        )
        result = LOOP.classify_capture(capture)
        self.assertEqual(result["state"], "stale-rom-capture")
        self.assertEqual(result["next_action"], "manual-reset-needed")

    def test_complete_diagnostic_is_remote_rerunnable_not_calibration(self):
        capture = self._capture(complete=True)
        result = LOOP.classify_capture(capture)
        self.assertEqual(result["state"], "complete-diagnostic")
        self.assertEqual(result["next_action"], "remote-rerunnable")
        self.assertEqual(result["cost_row_count"], 15)
        self.assertFalse(result["calibration_eligible"])


class U05CalibrationAcceptanceTests(unittest.TestCase):
    SOURCE_COMMIT = "0123456789abcdef0123456789abcdef01234567"

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.rom = self.root / "staged.z64"
        self.elf = self.root / "staged.elf"
        self.rom.write_bytes(b"fake staged rom")
        self.elf.write_bytes(b"fake staged elf")
        self.manifest_path = self.root / "manifest.json"
        self.manifest_path.write_text(
            json.dumps(
                {
                    "rom_build_id": "t64rom1:testcalib",
                    "source_commit": self.SOURCE_COMMIT,
                    "artifact_kind": "tensor64_cost_primitives_rev4_physical_build",
                    "schema": 17,
                    "cost_primitive_revision": 4,
                    "cost_primitive_scope": "rsp_compute",
                    "tracked_source_dirty": False,
                    "u05_rsp_diagnostics": False,
                    "calibration_eligible": True,
                    "autorun_delay_ms": 1500,
                    "pi_profile": {"lat": 5, "pwd": 7, "pgs": 15, "rls": 1},
                    "rom": {"sha256": LOOP.sha256(self.rom)},
                    "elf": {"sha256": LOOP.sha256(self.elf)},
                }
            ),
            encoding="utf-8",
        )
        self.original = (LOOP.MANIFEST, LOOP.ROM, LOOP.ELF)
        LOOP.MANIFEST = self.manifest_path
        LOOP.ROM = self.rom
        LOOP.ELF = self.elf

    def tearDown(self):
        LOOP.MANIFEST, LOOP.ROM, LOOP.ELF = self.original
        self.temp.cleanup()

    def _capture(self, *, with_verify_match: bool = True) -> Path:
        capture = self.root / "capture-calib"
        capture.mkdir(exist_ok=True)
        (capture / "telemetry.sav").write_bytes(
            bytes(EXTRACTOR.IMAGE_SIZE)
        )
        lines = [
            "META,rom_build_id=t64rom1:testcalib",
            "META,schema=17,kind=cost_primitives,u05_rsp_diagnostics=0",
            "META,hardware_profile_capture=runtime_registers_v2",
            "T64BENCH,PI_PROFILE,apply=passed,actual_lat=5,actual_pwd=7,"
            "actual_pgs=15,actual_rls=1",
        ]
        for index in range(15):
            verify = "verify_match=1," if with_verify_match else ""
            lines.append(
                "T64BENCH,COST_PRIMITIVE,"
                "event_kind=RSP_GEMV_CHUNK,"
                "work_boundary=rsp_vector_dot_compute_only,"
                f"feature_value={LOOP.EXPECTED_U05_FEATURE_VALUES[index // 3]},"
                f"{verify}sample={index % 3}"
            )
        lines += ["STATUS,cost_primitives,passed", "T64BENCH,DONE"]
        (capture / "telemetry.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        (capture / "metadata.json").write_text(
            json.dumps(
                {
                    "capture_state": "archived",
                    "rom_telemetry_association": {
                        "verified": True,
                        "rom_build_id": "t64rom1:testcalib",
                    },
                    "telemetry_extraction": {
                        "complete": True,
                        "validated": True,
                        "partial": False,
                        "salvage_only": False,
                        "exit": 0,
                        "validation": "validated-complete",
                    },
                    "git_head": self.SOURCE_COMMIT,
                    "git_dirty": True,
                    "repository_provenance": {
                        "valid": True,
                        "git_head_exit": 0,
                        "git_status_exit": 0,
                    },
                    "build_flags": (
                        "MODEL_HARDWARE_TELEMETRY=1 MODEL_COST_PRIMITIVES=1 "
                        "U05_RSP_DIAGNOSTICS=0 COST_PRIMITIVE_SCOPE=rsp_compute "
                        "CALIBRATION_AUTORUN_DELAY_MS=1500 "
                        "BENCH_PI_LAT=40 BENCH_PI_PWD=0 BENCH_PI_PGS=15 "
                        "BENCH_PI_RLS=0"
                    ),
                }
            ),
            encoding="utf-8",
        )
        (capture / "git-status.txt").write_text(
            "$ git status --porcelain=v1 --branch\n"
            "exit=0\n"
            "\n"
            "--- stdout ---\n"
            "## agent/qwen38-mac-edit...origin/main\n"
            "?? benchmarks/n64/results/physical-sc64/some-capture/\n"
            "\n"
            "--- stderr ---\n",
            encoding="utf-8",
        )
        return capture

    def test_full_acceptance_makes_capture_calibration_eligible(self):
        capture = self._capture()
        result = LOOP.classify_capture(capture, mode="calibration")
        self.assertEqual(result["state"], "complete-calibration")
        self.assertEqual(result["next_action"], "remote-rerunnable")
        self.assertTrue(result["calibration_eligible"])
        self.assertEqual(result["cost_row_count"], 15)
        self.assertTrue(all(result["calibration_checks"].values()))

    def test_missing_numerical_verification_fails_acceptance(self):
        capture = self._capture(with_verify_match=False)
        result = LOOP.classify_capture(capture, mode="calibration")
        self.assertEqual(result["state"], "calibration-acceptance-failed")
        self.assertFalse(result["calibration_eligible"])
        self.assertFalse(result["calibration_checks"]["numerical_verification"])
        self.assertIn("numerical_verification", result["reason"])

    def test_tracked_dirt_at_capture_fails_provenance(self):
        capture = self._capture()
        status = capture / "git-status.txt"
        status.write_text(
            status.read_text(encoding="utf-8").replace(
                "?? benchmarks/n64/results/physical-sc64/some-capture/",
                " M scripts/u05_hardware_loop.py",
            ),
            encoding="utf-8",
        )
        result = LOOP.classify_capture(capture, mode="calibration")
        self.assertEqual(result["state"], "calibration-acceptance-failed")
        self.assertFalse(result["calibration_checks"]["capture_provenance"])
        self.assertIn("capture_provenance", result["reason"])

    def test_duplicate_feature_sample_fails_acceptance(self):
        capture = self._capture()
        telemetry = capture / "telemetry.txt"
        rows = telemetry.read_text(encoding="utf-8").splitlines()
        positions = [i for i, row in enumerate(rows) if row.startswith("T64BENCH,COST_PRIMITIVE,")]
        rows[positions[1]] = rows[positions[0]]
        telemetry.write_text("\n".join(rows) + "\n", encoding="utf-8")
        result = LOOP.classify_capture(capture, mode="calibration")
        self.assertFalse(result["calibration_eligible"])
        self.assertFalse(result["calibration_checks"]["complete_feature_sample_matrix"])

    def test_inconsistent_extraction_metadata_fails_acceptance(self):
        capture = self._capture()
        path = capture / "metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["telemetry_extraction"]["partial"] = True
        metadata["telemetry_extraction"]["validation"] = "validated-partial"
        path.write_text(json.dumps(metadata), encoding="utf-8")
        result = LOOP.classify_capture(capture, mode="calibration")
        self.assertFalse(result["calibration_eligible"])
        self.assertFalse(result["calibration_checks"]["strict_complete"])

    def test_missing_staged_hashes_fail_acceptance(self):
        capture = self._capture()
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest["rom"].pop("sha256")
        manifest["elf"].pop("sha256")
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        result = LOOP.classify_capture(capture, mode="calibration")
        self.assertFalse(result["calibration_eligible"])
        self.assertFalse(result["calibration_checks"]["staged_artifact_hashes"])

    def test_diagnostic_manifest_cannot_be_calibration_eligible(self):
        capture = self._capture()
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest["u05_rsp_diagnostics"] = True
        manifest["calibration_eligible"] = False
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        result = LOOP.classify_capture(capture, mode="calibration")
        self.assertFalse(result["calibration_eligible"])
        self.assertFalse(result["calibration_checks"]["calibration_manifest_mode"])

    def test_extended_realistic_metadata_fields_remain_accepted(self):
        capture = self._capture()
        telemetry = capture / "telemetry.txt"
        lines = telemetry.read_text(encoding="utf-8")
        lines = lines.replace(
            "META,schema=17,kind=cost_primitives,u05_rsp_diagnostics=0",
            "META,schema=17,kind=cost_primitives,cost_primitive_revision=4,"
            "cost_primitive_scope=rsp_compute,u05_rsp_diagnostics=0",
        ).replace(
            "META,hardware_profile_capture=runtime_registers_v2",
            "META,hardware_profile_capture=runtime_registers_v2,dom1_lat=5,dom1_pwd=7",
        )
        telemetry.write_text(lines, encoding="utf-8")
        result = LOOP.classify_capture(capture, mode="calibration")
        self.assertTrue(result["calibration_eligible"], result["calibration_checks"])

    def test_conflicting_duplicate_telemetry_key_fails_acceptance(self):
        capture = self._capture()
        telemetry = capture / "telemetry.txt"
        telemetry.write_text(
            telemetry.read_text(encoding="utf-8").replace(
                "u05_rsp_diagnostics=0",
                "u05_rsp_diagnostics=0,u05_rsp_diagnostics=1",
            ),
            encoding="utf-8",
        )
        result = LOOP.classify_capture(capture, mode="calibration")
        self.assertFalse(result["calibration_eligible"])
        self.assertFalse(result["calibration_checks"]["diagnostics_off_in_telemetry"])

    def test_nonzero_diagnostics_flag_fails_acceptance(self):
        capture = self._capture()
        path = capture / "metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["build_flags"] = metadata["build_flags"].replace(
            "U05_RSP_DIAGNOSTICS=0", "U05_RSP_DIAGNOSTICS=2"
        )
        path.write_text(json.dumps(metadata), encoding="utf-8")
        result = LOOP.classify_capture(capture, mode="calibration")
        self.assertFalse(result["calibration_eligible"])
        self.assertFalse(result["calibration_checks"]["diagnostics_off_in_build_flags"])

    def test_failed_git_status_command_fails_provenance(self):
        capture = self._capture()
        status = capture / "git-status.txt"
        status.write_text(
            status.read_text(encoding="utf-8").replace("exit=0", "exit=128"),
            encoding="utf-8",
        )
        result = LOOP.classify_capture(capture, mode="calibration")
        self.assertFalse(result["calibration_eligible"])
        self.assertFalse(result["calibration_checks"]["capture_provenance"])

    def test_failed_metadata_provenance_fails_acceptance(self):
        capture = self._capture()
        metadata_path = capture / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["repository_provenance"]["git_status_exit"] = 128
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        result = LOOP.classify_capture(capture, mode="calibration")
        self.assertFalse(result["calibration_eligible"])
        self.assertFalse(result["calibration_checks"]["capture_provenance"])

    def test_missing_capture_status_fails_provenance(self):
        capture = self._capture()
        (capture / "git-status.txt").unlink()
        result = LOOP.classify_capture(capture, mode="calibration")
        self.assertEqual(result["state"], "calibration-acceptance-failed")
        self.assertFalse(result["calibration_checks"]["capture_provenance"])

    def test_calibration_classify_requires_staged_manifest(self):
        LOOP.MANIFEST = self.root / "missing-manifest.json"
        with self.assertRaises(LOOP.LoopError):
            LOOP.classify_capture(self._capture(), mode="calibration")

    def test_diagnostic_mode_never_accepts_calibration_checks(self):
        capture = self._capture()
        result = LOOP.classify_capture(capture)
        self.assertEqual(result["state"], "complete-diagnostic")
        self.assertFalse(result["calibration_eligible"])
        self.assertIsNone(result["calibration_checks"])


if __name__ == "__main__":
    unittest.main()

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


if __name__ == "__main__":
    unittest.main()

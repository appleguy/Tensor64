"""Pure-host test coverage for fail-closed PI-large SRAM attribution."""
import json
from pathlib import Path
import tempfile
import unittest

from experiments.t64_quality.pi_large_physical_attribution import (
    EXPECTED_ID, EXPECTED_ROM_SHA256, SIZES, analyze,
)


def fixture(folder: Path):
    manifest = {
        "rom_telemetry_association": {
            "verified": True,
            "status": "verified",
            "method": "embedded-rom-build-id-v1",
            "rom_build_id": EXPECTED_ID,
        },
        "rom_sha256": EXPECTED_ROM_SHA256,
        "telemetry_validation": "validated-complete",
        "save_size": 32768,
        "save_sha256": "0" * 64,
        "telemetry_sha256": "1" * 64,
        "captured_at": "2026-10-11T16:31:18-07:00",
    }
    (folder / "capture.json").write_text(json.dumps(manifest))
    lines = [
        f"META,rom_build_id={EXPECTED_ID}",
        "META,schema=17,kind=cost_primitives,cost_primitive_scope=pi_large",
    ]
    for size in SIZES:
        for al in (0, 8):
            for i in range(3):
                dims = f"feature_value={size},sample={i},rdram_mod_16={al}"
                lines += [
                    "T64BENCH,COST_PRIMITIVE_VERIFY,event_kind=PI_SLAB_FETCH," +
                    dims + ",expected_signature=a,observed_signature=a,guard_ok=1,match=1",
                    "T64BENCH,COST_PRIMITIVE,event_kind=PI_SLAB_FETCH," +
                    "duration_semantics=pi_chunk_sequence_issue_to_observed_completion," +
                    "work_boundary=pi_dma_to_rdram," + dims +
                    ",duration_lower_ticks=100000,duration_upper_ticks=100005",
                ]
    lines += ["STATUS,cost_primitives,passed", "T64BENCH,COST_PRIMITIVES_DONE,1"]
    (folder / "telemetry.txt").write_text("\n".join(lines) + "\n")


class AttestationTests(unittest.TestCase):
    def test_complete_verified(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); fixture(root)
            x = analyze(root)
            self.assertEqual(x["valid_matched_guard_signature_samples"], 24)
            self.assertEqual(x["results"]["65536"]["median_ticks"], 100000)

    def test_wrong_guest_even_complete_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); fixture(root)
            m = json.loads((root / "capture.json").read_text())
            m["rom_telemetry_association"]["rom_build_id"] = "other"
            (root / "capture.json").write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, "not attributable"):
                analyze(root)

    def test_guard_failure_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); fixture(root)
            p = root / "telemetry.txt"
            p.write_text(p.read_text().replace("guard_ok=1", "guard_ok=0", 1))
            with self.assertRaisesRegex(ValueError, "signature/guard"):
                analyze(root)

    def test_missing_and_duplicate_rows_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); fixture(root)
            p = root / "telemetry.txt"
            rows = p.read_text().splitlines()
            measure = next(x for x in rows if x.startswith("T64BENCH,COST_PRIMITIVE,event_kind"))
            p.write_text("\n".join([r for r in rows if r != measure]) + "\n")
            with self.assertRaisesRegex(ValueError, "missing"):
                analyze(root)
            p.write_text("\n".join(rows + [measure]) + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                analyze(root)


if __name__ == "__main__":
    unittest.main()

"""Assert generated-file ignores never swallow tracked sources or research evidence.

All paths are synthetic; git check-ignore --no-index does not touch the
physical console, private captures, or the canonical checkout.
"""
from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ROM_MAKEFILES = (
    "e2e_decoder_v1",
    "heldout_x5_v4",
    "heldout_x5_v5",
    "heldout_x5_pingpong_v1",
    "heldout_x5_pingpong_v2",
    "heldout_x5_pingpong_v3",
    "w7_overlap_v1",
)


def is_ignored(path: str) -> bool:
    check = subprocess.run(
        ["git", "check-ignore", "--no-index", "--quiet", "--", path],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )
    if check.returncode not in (0, 1):
        raise AssertionError(f"git check-ignore failed: {check.stderr}")
    return check.returncode == 0


class IgnoreBoundaryTests(unittest.TestCase):
    def test_makefile_backed_build_products_ignored(self):
        outputs = [
            "benchmarks/n64/hang_recovery_probe/obj_pi_dma_loop/main.o",
            "benchmarks/n64/hang_recovery_probe/hang_probe_spin_irq.z64",
            "benchmarks/n64/sd_pi_overlap_probe/build/main.o",
            "benchmarks/n64/sd_pi_overlap_probe/sd_pi_overlap_probe.z64",
            "benchmarks/n64/heldout_x5_v6/obj/main.o",
            "benchmarks/n64/heldout_x5_v6/e2e_decoder_v1.z64",
        ]
        for name in ROM_MAKEFILES:
            mk = ROOT / "benchmarks" / "n64" / name / "Makefile"
            contents = mk.read_text(encoding="utf-8")
            self.assertIn("BUILD_DIR ?= obj", contents, name)
            self.assertIn("e2e_decoder_v1.z64", contents, name)
            outputs.extend((
                f"benchmarks/n64/{name}/obj/main.o",
                f"benchmarks/n64/{name}/e2e_decoder_v1.z64",
            ))
        for path in outputs:
            with self.subTest(output=path):
                self.assertTrue(is_ignored(path))

    def test_no_sources_or_evidence_hidden(self):
        sources_and_evidence = [
            "benchmarks/n64/hang_recovery_probe/Makefile",
            "benchmarks/n64/hang_recovery_probe/main.c",
            "benchmarks/n64/sd_pi_overlap_probe/Makefile",
            "benchmarks/n64/sd_pi_overlap_probe/main.c",
            "benchmarks/n64/heldout_x5_v6/Makefile",
            "benchmarks/n64/heldout_x5_v6/score.json",
            "codesign/event_sim/frozen/protected_prediction.json",
            "codesign/event_sim_freezes/a2_pifast_v1/frozen_prediction.json",
            "codesign/heldout/composed-v1/predictions.json",
            "experiments/t64_quality/pod_pack/pack_slice.py",
            "experiments/t64_quality/pod_pack/pack_slice_test.py",
        ]
        sources_and_evidence += [
            f"benchmarks/n64/{name}/score.json" for name in ROM_MAKEFILES
        ]
        for path in sources_and_evidence:
            with self.subTest(protected=path):
                self.assertFalse(is_ignored(path))


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""CPU-only fail-closed fixture tests for paired Stage A decision replay."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_student_selection_delta_v1 import analyze, load_arm


def make_doc(arm, nlls=(20.0, 45.0)):
    rows = [
        {"item_key_sha256": hashlib.sha256(str(i).encode()).hexdigest(),
         "bytes": 10 + i, "tokens": 3 + i, "nll_nats": nll}
        for i, nll in enumerate(nlls)
    ]
    return {
        "arm": arm, "documents": rows, "panel_manifest_sha256": "a" * 64,
        "tokenizer_sha256": "b" * 64, "checkpoint_sha256": "c" * 64,
        "policy": "pinned identical fixture",
        "bits_per_byte": sum(nlls) / (sum(r["bytes"] for r in rows) * math.log(2))
    }


class PairedSelectionTests(unittest.TestCase):
    def arm(self, doc):
        return doc, doc["documents"], "a" * 64

    def test_exact_pair_and_reproducible_bootstrap(self):
        ce = make_doc("CE")
        kd = make_doc("KD", (19.0, 44.0))
        a = analyze(self.arm(ce), self.arm(kd), 200, 77)
        b = analyze(self.arm(ce), self.arm(kd), 200, 77)
        self.assertEqual(a, b)
        self.assertLess(a["KD_minus_CE_bits_per_byte"], 0)
        self.assertEqual(a["KD_better_docs"], 2)
        self.assertEqual(a["SCO339_criteria"]["observed_gate_pass"],
                         a["KD_minus_CE_bits_per_byte"] <= -0.005)

    def test_wrong_identity_or_panel_fails(self):
        ce, kd = make_doc("CE"), make_doc("KD")
        kd["documents"][1]["bytes"] = 12
        with self.assertRaises(ValueError):
            analyze(self.arm(ce), self.arm(kd), 100, 1)
        kd = make_doc("KD")
        kd["panel_manifest_sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            analyze(self.arm(ce), self.arm(kd), 100, 1)

    def test_file_hash_and_nonfinite_fail_closed(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "ce.json"
            p.write_text(json.dumps(make_doc("CE")), encoding="utf8")
            with self.assertRaises(ValueError):
                load_arm(p, "CE", "0" * 64)
            loaded = load_arm(p, "CE", hashlib.sha256(p.read_bytes()).hexdigest())
            self.assertEqual(loaded[0]["arm"], "CE")
            bad = make_doc("CE")
            bad["documents"][0]["nll_nats"] = float("nan")
            p.write_text(json.dumps(bad), encoding="utf8")
            with self.assertRaises(ValueError):
                load_arm(p, "CE")


if __name__ == "__main__":
    unittest.main()

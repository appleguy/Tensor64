#!/usr/bin/env python3
"""HOST-only tests for the independent five-prompt numerical gate."""
import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("sol8_oracle", Path(__file__).with_name("check_oracle.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    return {
        "blob_sha256": "weights-sha", "source_commit": "pinned-ref",
        "results": [
            {"name": f"fixture-{i}", "ids": list(range(128)), "tokens": [i],
             "logit_crc32": [f"{i:08x}"]}
            for i in range(5)
        ],
    }


class OracleTests(unittest.TestCase):
    def test_exact_match(self):
        a = fixture()
        self.assertEqual(module.compare(a, copy.deepcopy(a)), [])

    def test_rejects_single_crc(self):
        a, b = fixture(), fixture()
        b["results"][4]["logit_crc32"][0] = "ffffffff"
        self.assertTrue(any("prompt 4: logit_crc32" in p for p in module.compare(a, b)))

    def test_rejects_single_id(self):
        a, b = fixture(), fixture()
        b["results"][0]["ids"][99] = -1
        self.assertTrue(any("prompt 0: ids" in p for p in module.compare(a, b)))

    def test_rejects_changed_contract(self):
        a, b = fixture(), fixture()
        b["quant_contract"] = "changed_rounding"
        self.assertTrue(any("contract mismatch: quant_contract" in p for p in module.compare(a, b)))

    def test_rejects_missing_prompt(self):
        a, b = fixture(), fixture()
        b["results"].pop()
        self.assertTrue(any("five" in p for p in module.compare(a, b)))


if __name__ == "__main__":
    unittest.main()

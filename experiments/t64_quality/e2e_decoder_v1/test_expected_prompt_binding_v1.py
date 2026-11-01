"""Replay inputs must identify the exact ordered prompts embedded by the builder."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_e2e_decoder_v1 import prompts_bin
from experiments.t64_quality.e2e_decoder_v1.verify_e2e_physical_sram_v1 import verify_expected_prompts


class PromptBindingTest(unittest.TestCase):
    def test_builder_bytes_and_rejected_changes(self):
        prompts = [{"ids": [1, 2, 3]}, {"ids": [4, 5]}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.json"
            path.write_text(json.dumps({"prompts": prompts}))
            digest = hashlib.sha256(prompts_bin(path, 2)).hexdigest()
        meta = {"n_prompts": 2, "gen_tokens": 2, "prompts_sha256": digest}
        results = [{"ids": p["ids"], "tokens": [7, 8], "logit_crc32": ["0", "0"]} for p in prompts]
        verify_expected_prompts({"results": results}, meta)
        for changed in (list(reversed(results)), results[:1],
                        [dict(results[0], ids=[1, 2, 4]), results[1]],
                        [dict(results[0], tokens=[7]), results[1]],
                        [dict(results[0], ids=[True]), results[1]]):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                verify_expected_prompts({"results": changed}, meta)


if __name__ == "__main__":
    unittest.main()

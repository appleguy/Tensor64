"""Unit tests for exposure_audit.py on a synthetic 3-source fixture (no WRX80 data needed)."""
import json
import os
import tempfile
import unittest

import numpy as np

import exposure_audit as ea

BOS, EOS = 0, 1


def pack(docs):
    """uint16 token stream: BOS, doc tokens, EOS for each doc."""
    out = []
    for d in docs:
        out += [BOS] + list(d) + [EOS]
    return np.array(out, dtype="<u2")


FIXTURE = {
    # exact dup: [5,6,7] twice; one unique doc [8,9]
    "fineweb": [[5, 6, 7], [5, 6, 7], [8, 9]],
    # [3,4] repeated 3x; [2,2,2,2] once
    "tinystories": [[2, 2, 2, 2], [3, 4], [3, 4], [3, 4]],
    # no exact dup, but first 64 tokens identical -> near dup
    "instruct": [[10] * 70, [10] * 70 + [11]],
}
MIX = "fineweb=0.5,tinystories=0.3,instruct=0.2"
# steps=1000, batch 2 * seq 4 * accum 1 -> 8 tokens per step -> 8000 tokens total
STEPS = 1000
TOKENS_PER_STEP = 8
TOTAL_TOKENS = STEPS * TOKENS_PER_STEP


class ExposureAuditTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        for name, docs in FIXTURE.items():
            pack(docs).tofile(os.path.join(self.dir, f"train_{name}.bin"))

    def tearDown(self):
        self._tmp.cleanup()

    def run_audit(self, chunk=1 << 24, extra=()):
        out = os.path.join(self.dir, "report.json")
        argv = [
            "--data-dir", self.dir,
            "--mix", MIX,
            "--steps", str(STEPS),
            "--batch-size", "2",
            "--seq-len", "4",
            "--grad-accum", "1",
            "--eos", str(EOS),
            "--bos", str(BOS),
            "--prefix-tokens", "64",
            "--chunk", str(chunk),
            "--top", "20",
            "--out", out,
            *extra,
        ]
        ea.main(argv)
        with open(out) as f:
            return json.load(f)

    def test_counts_per_source(self):
        rep = self.run_audit()
        fw = rep["sources"]["fineweb"]
        self.assertEqual(fw["docs"], 3)
        self.assertEqual(fw["tokens"], 3 + 3 + 2)  # body tokens only; BOS/EOS excluded
        self.assertEqual(fw["exact_dup_docs"], 1)
        self.assertEqual(fw["unique_tokens"], 3 + 2)

        ts = rep["sources"]["tinystories"]
        self.assertEqual(ts["docs"], 4)
        self.assertEqual(ts["exact_dup_docs"], 2)
        self.assertEqual(ts["distinct_repeated_texts"], 1)
        self.assertEqual(ts["unique_tokens"], 4 + 2)

    def test_near_duplicates_use_prefix(self):
        rep = self.run_audit()
        ins = rep["sources"]["instruct"]
        self.assertEqual(ins["docs"], 2)
        self.assertEqual(ins["exact_dup_docs"], 0)
        self.assertEqual(ins["near_dup_docs"], 1)
        self.assertEqual(ins["near_unique_tokens"], 70)
        self.assertEqual(ins["unique_tokens"], 70 + 71)

    def test_top_repeated_docs(self):
        rep = self.run_audit()
        top = rep["sources"]["tinystories"]["top_repeated"]
        self.assertEqual(top[0]["count"], 3)
        self.assertEqual(top[0]["tokens"], 2)
        self.assertEqual(top[0]["head_ids"], [3, 4])
        self.assertEqual(len(top), 1)  # only repeated docs are listed
        self.assertEqual(rep["sources"]["instruct"]["top_repeated"], [])

    def test_chunk_boundaries_do_not_change_results(self):
        whole = self.run_audit()
        tiny = self.run_audit(chunk=3)
        for name in FIXTURE:
            for key in ("docs", "tokens", "exact_dup_docs", "near_dup_docs", "unique_tokens", "top_repeated"):
                self.assertEqual(whole["sources"][name][key], tiny["sources"][name][key], (name, key))

    def test_eos_stats_and_bos_pairing(self):
        rep = self.run_audit()
        # one EOS per doc across all three files
        seen = sum(s["eos_stats"]["eos"] for s in rep["sources"].values())
        self.assertEqual(seen, 3 + 4 + 2)
        # fineweb: EOS followed by BOS twice (between docs); the final EOS is not followed by anything
        self.assertEqual(rep["sources"]["fineweb"]["eos_stats"]["eos_then_bos"], 2)

    def test_exposure_arithmetic(self):
        rep = self.run_audit()
        fw = rep["sources"]["fineweb"]
        e = fw["exposure"][str(STEPS)]
        self.assertAlmostEqual(e["tokens_seen_source"], 0.5 * TOTAL_TOKENS)
        self.assertAlmostEqual(e["exposure_unique"], 0.5 * TOTAL_TOKENS / fw["unique_tokens"])
        self.assertAlmostEqual(e["exposure_raw"], 0.5 * TOTAL_TOKENS / fw["tokens"])

    def test_piecewise_exposure_applies_swap(self):
        # share 0.5 for steps < 400, then 0.2; 8 tokens per step, 1000 unique tokens, 8000 total
        e = ea.exposure_piecewise(0.5, 0.2, 400, 1000, 8, 1000, 8000)
        self.assertAlmostEqual(e["tokens_seen_source"], (0.5 * 400 + 0.2 * 600) * 8)
        self.assertAlmostEqual(e["exposure_unique"], (0.5 * 400 + 0.2 * 600) * 8 / 1000)
        # before the swap only the pre-swap share counts
        e = ea.exposure_piecewise(0.5, 0.2, 400, 200, 8, 1000, 8000)
        self.assertAlmostEqual(e["tokens_seen_source"], 0.5 * 200 * 8)

    def test_utf8_bytes_null_without_tokenizer(self):
        rep = self.run_audit()
        for src in rep["sources"].values():
            self.assertIsNone(src["unique_utf8_bytes"])

    def test_parse_mix(self):
        self.assertEqual(ea.parse_mix(MIX), {"fineweb": 0.5, "tinystories": 0.3, "instruct": 0.2})

    def test_empty_source_raises(self):
        pack([]).tofile(os.path.join(self.dir, "train_fineweb.bin"))
        with self.assertRaises(ValueError):
            self.run_audit()


if __name__ == "__main__":
    unittest.main()

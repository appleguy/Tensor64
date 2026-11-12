"""Deterministic planner audition, no torch, GPU, console, or network."""
from __future__ import annotations

import json
import struct
import unittest

from experiments.neural_composer import audition


class AuditionTests(unittest.TestCase):
    def test_ranking_deterministic_on_four_seed_subset(self):
        first = audition.run_audition(seeds=[0, 1, 2, 3], bars=[32])
        second = audition.run_audition(seeds=[0, 1, 2, 3], bars=[32])
        self.assertEqual(json.dumps(first, sort_keys=True),
                         json.dumps(second, sort_keys=True))
        self.assertEqual(first["ranking"], second["ranking"])
        self.assertEqual(sorted(first["ranking"]["32"]), [0, 1, 2, 3])
        ranks = [r["rank"] for r in first["results"]]
        self.assertEqual(sorted(ranks), [1, 2, 3, 4])


    def test_event_checksum_matches_guest_record(self):
        evidence = audition.event_stream_evidence(seed=3, bars=4)
        record = (audition.EVIDENCE_MAGIC
                  + struct.pack(">IIII", evidence["seed"], evidence["bars"],
                                evidence["events"], evidence["checksum"]))
        verified = audition.verify_audition_record(record, seed=3, bars=4)
        self.assertTrue(verified["match"])
        self.assertEqual(verified["checksum"], f"{evidence['checksum']:08x}")
        self.assertEqual(verified["events"], evidence["events"])
        tampered = bytearray(record)
        tampered[-1] ^= 0xff
        self.assertFalse(audition.verify_audition_record(
            tampered, seed=3, bars=4)["match"])
        self.assertFalse(audition.verify_audition_record(
            record, seed=4, bars=4)["match"])


if __name__ == "__main__":
    unittest.main()

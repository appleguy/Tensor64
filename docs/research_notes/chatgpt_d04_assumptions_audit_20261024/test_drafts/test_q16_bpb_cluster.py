#!/usr/bin/env python3
"""CPU-only Q16 scoring pathology fixtures and prereg wording guard.
Uses the actual Q16 packet for policy presence, then exposes weighting/cluster traps.
No corpus read; no repo writes.
"""
import sys, unittest
from pathlib import Path
import numpy as np
ROOT=Path("/Volumes/NVM/AI_Coding_Projects/Tensor64")
DOC=ROOT/"docs/research_notes/2026-10-24_q16_trial_prereg_freeze_packet_v1.md"
class Q16Policy(unittest.TestCase):
    def test_packet_labels_disjointness_as_a_required_future_gate(self):
        t=DOC.read_text()
        self.assertIn("NOT FROZEN",t)
        self.assertIn("q16_disjointness_gate.py",t)
        self.assertIn("INCONCLUSIVE",t)

    def test_mean_doc_bpb_is_not_the_total_byte_weighted_bpb(self):
        sizes=np.array([10,1000],float)
        nll=np.array([20,1000],float)
        doc_mean=np.mean(nll/sizes)
        bytes_ratio=nll.sum()/sizes.sum()
        self.assertGreater(abs(doc_mean-bytes_ratio),0.4)
        self.assertAlmostEqual(bytes_ratio,1020/1010)

    def test_duplicate_source_clusters_do_not_create_independence(self):
        source_ids=["A"]*50+["B"]*50
        # 100 documents but only two independent source clusters.
        distinct=len(set(source_ids))
        self.assertEqual(distinct,2)
        self.assertLess(distinct,len(source_ids)//10)
if __name__=="__main__":
    unittest.main(verbosity=2)

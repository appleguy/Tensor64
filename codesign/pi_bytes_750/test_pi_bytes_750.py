#!/usr/bin/env python3
"""Focused fail-closed checks for the SFT-A G3 resident DMA ledger."""
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger as pi
import verify_resident as verify
from benchmarks.n64.g3_champ16k_runtime_v1 import stage_resident_prefix as resident


BASE = Path("/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/build-phys/g5l2")
VAR = Path("/Volumes/NVM/Tensor64-Private/working/pi-bytes-750-20261112/build-resident/g5l2")


class TestResidentPIBytes(unittest.TestCase):
    def test_target_and_tensor_packing(self):
        self.assertGreaterEqual(resident.TOTAL_BYTES, 634 * 1024)
        self.assertEqual(resident.TOTAL_BYTES, 693248)
        self.assertEqual(resident.PREFIX_LAYERS * resident.PREFIX_BYTES +
                         resident.TAIL_LAYERS * resident.TAIL_BYTES, 693248)
        matrix = pi.expert_matrices(0)
        self.assertEqual([x[2] for x in matrix], [165120] * 3)
        self.assertEqual(sum(x[2] for x in matrix), pi.EXPERT_BYTES)

    @unittest.skipUnless(BASE.is_dir(), "physical SFT-A bank not mounted")
    def test_ledger_closes_exactly(self):
        report = pi.ledger(BASE)
        per = report["per_token"]
        self.assertEqual(len(report["tensor_rows"]), 140)
        self.assertEqual(per["weight_pi_bytes_baseline"], 13786880)
        self.assertEqual(per["shared_matrices_and_tail_bytes"], 8833280)
        self.assertEqual(per["selected_expert_bytes"], 4953600)
        self.assertEqual(per["weight_pi_bytes_saved"], resident.TOTAL_BYTES)
        self.assertEqual(per["weight_pi_bytes_with_residency"], 13093632)

    @unittest.skipUnless(BASE.is_dir(), "physical SFT-A source not mounted")
    def test_staging_fails_closed_on_source_drift(self):
        p = BASE / "source" / "benchmarks/n64/e2e_decoder_v1/main.c"
        s = p.read_text()
        altered = resident.stage(s)
        self.assertIn("g3_preload_resident", altered)
        self.assertIn("PI_REG_CART = im->rom_addr + im->layer_off[l] + pre", altered)
        self.assertIn("m->step_embed[step_base + r * LAYERS_PER_GROUP][d] = rdf32be(g3_tail_q + 4 * d)", altered)
        with self.assertRaises(ValueError):
            resident.stage(altered)

    @unittest.skipUnless(BASE.is_dir() and VAR.is_dir(), "resident ROM not built")
    def test_exact_source_dma_reconstruction(self):
        details = verify.run(BASE, VAR)
        self.assertEqual(details["layers_reassembled_exact"], 10)
        self.assertEqual(details["expert_records_compared_exact"], 100)
        self.assertEqual(details["steady_pi_bytes_saved_per_token"], 693248)
        self.assertEqual(details["quality_loss_from_bit_changes"], 0)


if __name__ == "__main__":
    unittest.main()

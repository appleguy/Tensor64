"""Offline H6W scoring through the common physical entry point."""
import unittest

from scripts.test_haidass_h6_window import decode, receipt
from .haidass_h6_window_price import PIN
from .v6_stream_price import PINS, score


def capture(physical=True, origin=0):
    target = "haidass-h6-window"
    return dict(target=target, state=target, status="complete", evidence="physical-capture",
                result=decode(receipt(physical, origin)), readback_verified=True,
                sram_before="same", sram_after="same", rom_zhash=PIN)


class H6WindowPriceTests(unittest.TestCase):
    def test_wrap_and_wall_partition(self):
        c = capture(origin=2**32-130)
        out = score(c)
        self.assertEqual(out, score(capture()))
        self.assertEqual(out["hz"], 46_875_000)
        self.assertEqual(out["evidence"], "MEASURED-PHYS")
        self.assertEqual(PINS[c["target"]], PIN)
        self.assertEqual(len(out["samples"]), 12)
        for row in out["samples"]:
            self.assertEqual(sum(row[k] for k in out["paid_fields"]), row["wall"])
            self.assertEqual(row["through12"]+row["after12"], row["wall"])
            self.assertEqual(row["pi_span"]+row["outside_pi"], row["wall"])
            self.assertEqual(row["pi_len"]+row["pi_to_busy"]+row["poll_uncertainty"], row["pi_span"])
            self.assertEqual(row["service9_off_clock"], 250)
            self.assertEqual(row["drain11"], 120)
            self.assertEqual(row["drain12"], 0 if row["refined"] else 40)
            self.assertEqual(row["pieces_with_busy"], 3 if row["refined"] else 2)
            self.assertGreater(row["fold_under_pi"], 0)
            self.assertIsNone(row["pi"][2]["busy_lo"])

    def test_correction_is_nested(self):
        out = score(capture())
        r = out["means"]["hr"]
        self.assertEqual([r[k] for k in ("low10_span","low11_span","low_span")], [90,100,190])
        self.assertEqual([r["fold10_after12"],r["after12"],r["post12_less_low"]], [200,600,410])
        self.assertEqual(r["fold_less_low"], 340)
        self.assertEqual(out["means"]["r_n_minus_h"]["bytes"], 32512)
        self.assertEqual(out["means"]["z_w_minus_h"]["bytes"], 32768)
        self.assertEqual(out["means"]["h_r_minus_z"]["wall"], 0)
        self.assertEqual(out["means"]["h_r_minus_z"]["after12"], 540)

    def test_mirror_sign_and_both_seeds(self):
        c = capture()
        r = c["result"]["cases"][3]
        r["wall1"] += 20
        r["wall"] += 20
        out = score(c)
        self.assertEqual([p["ids"] for p in out["pairs"]["z_n_minus_w"]], [[0,1],[11,10]])
        self.assertEqual([p["ids"] for p in out["pairs"]["r_w_minus_h"]], [[4,3],[7,8]])
        self.assertEqual([p["ids"] for p in out["seed_effects"]["h_r_minus_z"]], [[3,2],[8,9]])
        self.assertEqual([p["wall"] for p in out["pairs"]["r_n_minus_h"]], [-20,0])
        self.assertEqual(out["metrics"]["r_n_minus_h_wall"], -10)
        self.assertEqual(out["metrics"]["h_r_minus_z_wall"], 10)

    def test_reject_invalid_evidence(self):
        for edit in (lambda c:c.update(rom_zhash="r1"),
                     lambda c:c["result"]["cases"][3]["pi"][3].update(row=18),
                     lambda c:c["result"]["cases"][3]["pi"][2].update(last=1),
                     lambda c:c["result"]["cases"][0]["check"].update(score=0),
                     lambda c:c["result"]["cases"][3]["bands"][1].update(fold1=9800),
                     lambda c:c["result"]["profiles"][0].update(restored=0)):
            c = capture()
            edit(c)
            with self.assertRaises(ValueError):
                score(c)
        with self.assertRaises(ValueError):
            score(capture(False))

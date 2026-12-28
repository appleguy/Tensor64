"""Matched row-48 controls, complete wall and native fee handoff."""
import json
import unittest

from scripts.test_q8_capture import runner
from scripts.test_v6_gate48 import TARGET, receipt
from .v6_gate48_price import PIN, fees, score
from .v6_pi_lookahead import Gate48Probe


def capture(physical=True, busy=(8,)):
    wire = runner.Wire(None, None, TARGET)
    wire.text.extend(("\n".join(receipt(physical, busy))+"\n").encode())
    return dict(target=TARGET, state=TARGET, status="complete", evidence="physical-capture",
                sram_before="same", sram_after="same", readback_verified=True,
                rom_zhash=PIN, result=wire.result(TARGET, 0))


class Price(unittest.TestCase):
    def test_registration_trios_and_release(self):
        self.assertEqual(runner.IMAGES[TARGET], (671744, PIN))
        result = score(json.loads(json.dumps(capture(), sort_keys=True)))
        self.assertEqual(result["metrics"]["u_minus_c_minimum"], -33)
        self.assertEqual(result["metrics"]["steady_deferred"], 1)
        self.assertEqual(result["metrics"]["s_minus_c_count"], 83)
        self.assertEqual(result["metrics"]["s_minus_u_count"], 23)
        self.assertEqual(result["metrics"]["u_minus_c_count"], 60)
        pairs = result["details"]["paired"]["u_minus_c"]["pairs"]
        self.assertEqual([p["ids"] for p in pairs if p["included"]], [[5,3], [7,8], [10,9]])
        # The terminal busy case has 15 Count in the wait. Only the
        # subsequent 10 Count are an additional release fee.
        rows = result["details"]["fees"]
        self.assertEqual((rows[1]["suffix_join"], rows[3]["suffix_join"]), (10, 25))
        self.assertEqual((rows[2]["segment"], rows[2]["probe"]), (23, 10))
        self.assertNotIn("suffix_join", rows[2])
        self.assertEqual(Gate48Probe(**result["clocks"]["nominal"]),
                         Gate48Probe(7, 17, 22, 18, 23, first_work=155))
        self.assertEqual(Gate48Probe(**result["clocks"]["cautious"]),
                         Gate48Probe(10, 17, 22, 25, 23, first_work=155))

    def test_no_steady_hit_still_charges_deferred_work(self):
        result = score(capture(busy=(3,8,9)))
        self.assertEqual(result["clocks"], {})
        self.assertEqual(result["metrics"]["hits"], 1)
        self.assertEqual(result["metrics"]["steady_hits"], 0)
        self.assertEqual(result["metrics"]["u_minus_c_count"], -33)
        self.assertEqual(result["metrics"]["s_minus_c_count"], -10)
        self.assertEqual(result["metrics"]["s_minus_u_work"], 23)

    def test_slicing_and_extra_work_are_never_credits(self):
        rows = capture()["result"]["cases"]
        u, s, c = rows[5], rows[4], rows[3]
        self.assertEqual(fees(dict(u, work=300), s, c)["segment"], 0)
        self.assertEqual(fees(u, s, dict(c, body=180))["probe"], 7)
        self.assertEqual(fees(u, s, dict(c, body=225))["probe"], 17)

    def test_reject_fallback_stale_or_altered(self):
        with self.assertRaises(ValueError):
            score(capture(False))
        for key, bad in (("state", "idle"), ("evidence", "offline-replay"),
                         ("rom_zhash", "other"), ("readback_verified", False), ("sram_after", "new")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                score(dict(capture(), **{key:bad}))
        for key, part in (("prefix_wr", "pi"), ("ack_mid", "pi"), ("ack_end", "pi"),
                          ("prefix_idle", "pi"), ("suffix_join", "pi"), ("seam", "stamp"),
                          ("pi_bad", "check"), ("work", None), ("hit", None)):
            cap = capture()
            c = cap["result"]["cases"][3]
            (c if part is None else c[part])[key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                score(cap)


if __name__ == "__main__":
    unittest.main()

# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.200

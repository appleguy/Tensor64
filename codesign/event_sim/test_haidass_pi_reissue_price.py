"""The b39 comparison uses the paired local return, including deferrals."""
import json
import unittest

from scripts.test_q8_capture import runner
from scripts.test_haidass_pi_reissue import TARGET, receipt
from .haidass_pi_reissue_price import HZ, PIN, SIZE, score


def capture(physical=True, outcome="hit"):
    wire = runner.Wire(None, None, TARGET)
    wire.text.extend(("\n".join(receipt(physical, outcome))+"\n").encode())
    result = wire.result(TARGET, 0)
    return dict(target=TARGET, state=TARGET, status="complete", action="capture", phase="done",
                evidence="physical-capture", sram_before="same", sram_after="same", readback_verified=True,
                rom_zhash=PIN, rom_bytes=SIZE, result=result, terminal=result["terminal"])


def reference(r):
    witnesses = {}
    for pool in ("held", "split"):
        reads = [dict(cart=q["cart"], dram=q["dest"], size=q["bytes"]) for q in r["cuts"] if q["pool"] == pool]
        control = dict(joint_return=80000, sp=[80, 44635], pi_issue=[44635, 44714],
                       observed=None, polls=0, wall=82000000)
        sparse = dict(joint_return=60000, sp=[80, 44699], pi_issue=[23963, 24074],
                      observed=23899, polls=4, wall=81990000)
        witnesses[pool] = dict(id="b39", step=13, live=39, command="op:14.5.rsp",
                               reads=reads, weight=dict(r["plan"], rows=224),
                               cases=dict(sync=control, sparse_only=sparse, sparse=dict(joint_return=1)))
    return dict(work="trial-dlq.12.45.24.192", hz=HZ, witnesses=witnesses)


class Price(unittest.TestCase):
    def test_paired_steady_and_model_residual(self):
        self.assertEqual(runner.IMAGES[TARGET], (SIZE, PIN))
        body = json.loads(json.dumps(capture(), sort_keys=True))
        y = score(body, reference(body["result"]))
        m = y["metrics"]
        self.assertEqual(m["held_saved_wall"], 27205)
        self.assertEqual(m["split_saved_wall"], 21061)
        self.assertEqual(m["split_error_wall"], 1061)
        self.assertEqual(m["held_moves"], 6)
        self.assertEqual(m["split_busy_pending_samples"], 18)
        self.assertEqual(m["split_clear_pending_ticks"], 240)
        self.assertEqual(m["split_saved_work"], -100)
        self.assertEqual(m["held_saved_tail"], 27305)
        order = y["details"]["split"]["by_order_effect_polls"]
        self.assertEqual(order["cs_reissued_4"]["pairs"], [[16, 17], [20, 21], [24, 25]])
        self.assertEqual(order["sc_reissued_4"]["pairs"], [[19, 18], [23, 22], [27, 26]])
        for pool, panel in y["details"].items():
            pairs = panel["paired"]["pairs"]
            self.assertFalse(pairs[0]["included"])
            self.assertEqual(sum(x["included"] for x in pairs), 6)
            for x in pairs:
                self.assertEqual(x["launch"] + x["work"] + x["tail"], x["wall"])
                self.assertEqual(x["deferred_launch"] + x["drain"] + x["clear"], x["tail"])
                self.assertEqual(x["wall"], m[pool+"_saved_wall"])
            moved = panel["cases"][3]
            self.assertEqual(moved["issue_in_fence"], 50)
            self.assertEqual(moved["issue_after_output"], 0)

    def test_deferred_work_is_never_filtered(self):
        for outcome, reason in (("done", "fence_returned"), ("busy_done", "fence_returned"),
                                ("late", "cutoff"), ("skip", "cutoff"), ("busy", "busy")):
            with self.subTest(outcome=outcome):
                y = score(capture(outcome=outcome))
                self.assertEqual(y["metrics"]["held_moves"], 0)
                self.assertEqual(y["metrics"]["held_deferred"], 6)
                self.assertLess(y["metrics"]["held_saved_wall"], 0)
                case = y["details"]["split"]["cases"][3]
                self.assertEqual(case["effect"], reason)
                self.assertEqual(case["issue_after_output"], 50)
                self.assertEqual(case["before_output_after_len"], 0)

    def test_fallback_mismatched_or_altered(self):
        with self.assertRaises(ValueError):
            score(capture(physical=False))
        body = capture()
        ref = reference(body["result"])
        ref["witnesses"]["split"]["reads"][1]["dram"] += 1
        with self.assertRaises(ValueError):
            score(body, ref)
        with self.assertRaises(ValueError):
            score(dict(body, rom_bytes=SIZE+1))
        body["result"]["cases"][3]["poll_ticks"] = 39
        with self.assertRaises(ValueError):
            score(body)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.207

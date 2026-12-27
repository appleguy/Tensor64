"""An asymmetric test with wraparound, busy probes, nested hits and a drain."""
import unittest

from scripts.test_q8_capture import dense_fixture, runner
from .q8_packet_head import score


class FullPackets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt = dense_fixture(full=True, resident=True, packet=True)

    def fixture(self):
        return runner.logs.verify("full-packet", self.receipt)

    def test_mirror_and_accounting(self):
        record = self.fixture()
        # Add 100 Count to the shared non-compute tail in one pass.
        c = record["cases"][1]
        c["counts"]["other"] += 100
        c["total"] += 100
        c["counts"]["through_merge"] += 100
        result = score(record)
        metrics = result["metrics"]
        self.assertEqual([p["saved"] for p in result["pairs"]["packet"]], [-100, 0])
        self.assertEqual(metrics["retime_saved"], 50)
        self.assertEqual(metrics["combined_saved"], 0)
        self.assertEqual(metrics["a_head"], 250090)
        self.assertEqual(len(result["cases"][2]["cuts"]), 196)
        self.assertGreater(metrics["a_hits"], 0)
        self.assertLess(metrics["a_hits"], 196)
        self.assertEqual(metrics["a_hits"], metrics["b_hits"])

    def test_changed_prior(self):
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            score(self.fixture(), prior={"tiles": [1]*64})

    def test_retry_preserves_consumer_between_observations(self):
        receipt = dense_fixture(full=True, resident=True, retry=True)
        record = runner.logs.verify("packet-retry", receipt)
        log = runner.logs.q8_pipe_log
        prior = {"plans": {"control": (log.PACKET_TILES, [0]*64),
                           "single": (log.PACKET_SINGLE, [0]*64),
                           "retry": (log.PACKET_EARLY, list(log.PACKET_RETRY))},
                 "heldout": {"results": {}}}
        result = score(record, prior, retry=True)
        self.assertEqual(result["metrics"]["combined_saved"], 0)
        self.assertGreater(result["metrics"]["e_retry_hits"], 0)
        for c in result["cases"]:
            original = record["cases"][c["index"]]["counts"]
            self.assertEqual(c["terms"]["probe"], original["probe_count"])
            self.assertEqual(c["terms"]["consumer"], original["compute_without_probe"])
        prior["plans"]["retry"][1][1] = 0
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            score(record, prior, retry=True)
        record["cases"][2]["probes"][0]["initial"]["result"] = "hit"
        with self.assertRaisesRegex(ValueError,"observation"):
            score(record, retry=True)

    def test_match_layout_by_first_check_and_charge_once(self):
        raw = dense_fixture(full=True, resident=True, retry=True)
        record = runner.logs.verify("packet-layout", raw)
        reference = score(record, retry=True)
        arm = reference["cases"][2]
        arm["terms"]["consumer"] += 24000
        arm["head"] += 24000
        arm["sweep"] += 24000
        new = score(record, retry=True, layout_control=reference)
        self.assertEqual(new["metrics"]["layout_e_consumer_saved_per_tile"], 1)
        self.assertEqual(new["layout"][2]["saved"], 24000)
        self.assertEqual(new["layout"][3]["saved"], 0)
        cut = next(c for c in arm["cuts"] if "initial_tile" in c)
        cut["initial_tile"] += 1
        with self.assertRaisesRegex(ValueError, "changed checkpoint"):
            score(record, retry=True, layout_control=reference)

    def test_matched_callback_mirror(self):
        raw = dense_fixture(full=True, resident=True, path=True)
        record = runner.logs.verify("packet-path", raw)
        for index, penalty in ((1, 1000), (4, 1500), (0, 200), (5, 100)):
            c = record["cases"][index]
            c["total"] += penalty
            c["counts"]["other"] += penalty
            c["counts"]["through_merge"] += penalty
        m = score(record, path=True)["metrics"]
        self.assertEqual(m["fast_saved"], 1100)
        self.assertEqual(m["retime_saved"], 150)
        self.assertEqual(m["combined_saved"], 1250)
        self.assertEqual(m["f_retries"] + m["c_retries"], 0)
        self.assertGreater(m["e_retries"], 0)
        with self.assertRaisesRegex(ValueError, "mirror"):
            score(record, retry=True)

    def test_nested_hit(self):
        record = self.fixture()
        record["cases"][3]["counts"]["pi_outside_compute"] += 1
        with self.assertRaisesRegex(ValueError, "nested"):
            score(record)

    def test_fixed_single_observation_contrasts(self):
        raw = dense_fixture(full=True, resident=True, fixed=True)
        record = runner.logs.verify("packet-fixed", raw)
        pipe = runner.logs.q8_pipe_log
        fixed = dict(control=pipe.PACKET_TILES, alternate_single=pipe.PACKET_SINGLE,
                     primary=list(pipe.PACKET_EARLY))
        estimate = dict(saved_ms=1, hits=180, retries=0, suffix_ms=30)
        prior = dict(old_reference_replay=dict(frozen_fast=dict(central=dict(
            control=estimate, single=estimate, primary_only=estimate))))
        for i, charge in enumerate((1100, 500, 100, 200, 500, 1000)):
            c = record["cases"][i]
            c["total"] += charge
            c["counts"]["other"] += charge
            c["counts"]["through_merge"] += charge
        scored = score(record, prior, fixed=fixed)
        self.assertEqual(scored["metrics"]["single_saved"], 550)
        self.assertEqual(scored["metrics"]["primary_saved"], 350)
        self.assertEqual(scored["metrics"]["combined_saved"], 900)
        self.assertEqual(scored["predictions"]["central_primary_only"]["measured_retries"], 0)
        self.assertEqual(len(scored["fixed_splits"]), 196)
        with self.assertRaisesRegex(ValueError, "control schedules"):
            score(record, retry=True, fixed=fixed)
        fixed["primary"][5] = 48
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            score(record, fixed=fixed)

    def test_boot_and_wrong_order(self):
        record = self.fixture()
        record["mode"] = "boot"
        with self.assertRaisesRegex(ValueError, "physical"):
            score(record)
        record["mode"] = "image_c"
        record["cases"][1]["mode"] = "c"
        with self.assertRaisesRegex(ValueError, "mirror"):
            score(record)

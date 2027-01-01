import unittest

from decode_program import expand_decode, ordered
from io_program import run_program
from prices import TransferPrice


class DecodeProgramTests(unittest.TestCase):
    def test_independent_device_lanes_and_observation_delays(self):
        program = [
            dict(id="host", resource="CPU", work_us=3),
            dict(id="pi", resource="PI", bytes=512, starts=1, pi_class="stream",
                 pi_extra_us=2, after=["host"]),
            dict(id="rsp", resource="RSP", work_us=20, after_start_delay={"pi": 2}),
            dict(id="sp", resource="SP", work_us=2, after_start_delay={"rsp": 5}),
            dict(id="fold", resource="CPU", work_us=4, after_delay={"rsp": 1, "pi": 8}),
        ]
        edges = {}
        wall, work, transfers = run_program(ordered(program),
                                            lambda _: TransferPrice(64, 1, 0, None),
                                            edges=edges)
        self.assertEqual(edges["sp"], (10, 12))
        self.assertEqual(transfers, [(3, 14, 14)])
        self.assertEqual((wall, work["SP"], work["CPU"], work["PI"]), (30, 2, 7, 11))

    def test_decode_expansion_runs_only_the_selected_token(self):
        source = dict(sd_clock_mhz=100, stages=[], output={"old": 1}, work_source="old", decode_program={
            "source": "test receipt", "jobs": [dict(id="a", resource="CPU", work_us=3)],
            "phase_marks": [dict(end="a", phase="expert")], "inputs": ["history"]})
        result = expand_decode(source)
        self.assertTrue(result["score_once"])
        self.assertEqual(result["work_source"], "test receipt")
        self.assertEqual(result["stages"][0]["program_inputs"], ["history"])
        self.assertNotIn("output", result)
        self.assertEqual(result["stages"][0]["program_marks"], [dict(end="a", phase="expert")])
        self.assertIn("output", source)

    def test_bad_observation_and_unknown_dependencies(self):
        base = dict(id="a", resource="CPU", work_us=1)
        with self.assertRaisesRegex(ValueError, "unknown decode dependencies"):
            ordered([dict(base, after_delay={"missing": 2})])
        other = dict(id="b", resource="CPU", work_us=1, after_delay={"a": -1})
        with self.assertRaisesRegex(ValueError, "observation delay"):
            run_program([base, other], None)

    def test_captured_per_lane_issue_order_is_kept(self):
        jobs = [dict(id="p0", resource="PI", after=["work"]),
                dict(id="p1", resource="PI"), dict(id="work", resource="CPU")]
        self.assertEqual([row["id"] for row in ordered(jobs)], ["work", "p0", "p1"])

    def test_named_input_keeps_a_cross_lane_producer_before_its_consumer(self):
        jobs = [dict(id="route", resource="CPU", after=["ready"], produces=["ids"]),
                dict(id="preload", resource="PI", reads=["ids", "history"]),
                dict(id="ready", resource="fence")]
        self.assertEqual([row["id"] for row in ordered(jobs, ["history"])],
                         ["ready", "route", "preload"])

import unittest

import plan
from io_program import run_program
from layout_service import attach_layout_service
from prices import TransferPrice
from reply import replay_case


def layout(second):
    return dict(schema="ground.layout.v1", symbols=[
        dict(name="first", address=0x80004000, bytes=32),
        dict(name="second", address=second, bytes=32),
    ])


def ref(kind, obj, job="cpu", **fields):
    return dict({"kind": kind, "object": obj, "job": job, "bytes": 4,
                 "condition": "solo"}, **fields)


def price(ns, evidence="console"):
    return dict(ns=ns, lo_ns=ns, hi_ns=ns, evidence=evidence, source="test fixture")


class LayoutServiceTest(unittest.TestCase):
    def setUp(self):
        self.machine = dict(pi=dict(min_start_us=10),
                            sd=dict(clocks={"100": dict(rate_MBps=20, fixed_us=30, jump_us=0)}),
                            layout_prices={
                                "i_refill.solo": price(1000),
                                "uncached_read_4b.row_switch.solo": price(80),
                                "sp_read.row_switch.sp": price(500, "assumed"),
                            })
        self.trace = [ref("fetch", "first"), ref("fetch", "second"), ref("fetch", "first"),
                      ref("fetch", "second", mode="retry")]
        self.program = [dict(id="device", resource="RSP", work_us=10),
                        dict(id="cpu", resource="CPU", work_us=5),
                        dict(id="join", resource="fence", after=["device", "cpu"])]
        self.desc = dict(sd_clock_mhz=100, model="fixture", ram_fixed=[], cart_fixed=[], score_once=True,
                         stages=[dict(op="wave", blocks=[], pre_cpu=0, pre_rsp=0,
                                      program=self.program)])

    def configure(self, second=0x80008000, trace=None):
        comparison = dict(source="synthetic test", layout=layout(second),
                          reference=layout(0x80004020),
                          traces={"wave": self.trace if trace is None else trace})
        plan.configure(dict(self.desc, layout_memory=comparison), self.machine)

    def test_conflict_adds_service_and_is_hidden_by_join(self):
        plan.configure(self.desc, self.machine)
        choice = (1, 1, 0, "first", 0)
        baseline = plan.run(choice, True)
        self.configure()
        priced = plan.run(choice, True)
        self.assertEqual(baseline[5]["elapsed_ms"], priced[5]["elapsed_ms"])
        row, = priced[5]["layout_memory"]
        self.assertEqual(row["terms"]["service:i_refill.solo"]["count"], 1)
        self.assertEqual(row["events"]["retry:i_refill:solo"], 1)
        self.assertEqual(row["conflicts"]["service:i_refill:first:second"], 1)
        self.assertEqual(priced[1][1]["replay_cpu_ms"] - baseline[1][1]["replay_cpu_ms"], .001)
        self.assertNotIn("layout_service_us", self.program[1])
        self.program[0]["work_us"] = 5
        self.configure()
        self.assertAlmostEqual(plan.run(choice, True)[5]["elapsed_ms"], .006)

    def test_only_measured_same_path_row_transition_is_priced(self):
        trace = [ref("uncached_read", "first"), ref("uncached_read", "second"),
                 ref("uncached_read", "first"), ref("uncached_read", "second", bytes=8)]
        self.configure(trace=trace)
        row, = plan.D["layout_memory_report"]
        self.assertEqual(row["terms"]["service:uncached_read_4b.row_switch.solo"]["count"], 2)
        self.assertEqual(row["unpriced"]["service:uncached_read_8b.row_switch.unknown"], 1)
        self.assertEqual(row["bounds_us"], [.16, .16, .16])

    def test_notice_has_a_completion_and_runs_once(self):
        notice = ref("fetch", "first", "notice", mode="notice", completion="device")
        stage = dict(self.desc["stages"][0], program=[
            self.program[0], dict(id="notice", resource="CPU", work_us=0, after=["device"]),
        ], memory_trace=[notice])
        comparison = dict(source="test", layout=layout(0x80008000), base_excludes_memory=True)
        doc = dict(self.desc, stages=[stage], layout_memory=comparison)
        plan.configure(doc, self.machine)
        choice = (1, 1, 0, "first", 0)
        self.assertAlmostEqual(plan.run(choice, True)[5]["elapsed_ms"], .011)
        stage["program"][1]["after"] = []
        with self.assertRaisesRegex(ValueError, "must depend"):
            plan.configure(doc, self.machine)

    def test_pi_adjustment_changes_the_timed_transfer(self):
        job = dict(id="read", resource="PI", pi_class="default", bytes=128,
                   starts=2, layout_service_us=2)
        price_pi = lambda _: TransferPrice(32, 1, .5, None)
        end, work, transfers = run_program([job], price_pi)
        self.assertEqual(work["PI"], 8)
        self.assertEqual(end, 8.5)
        self.assertEqual(transfers, [(0, 4, 4.5), (4.5, 8.5, 9.)])

    def test_unmeasured_device_price_requires_explicit_opt_in(self):
        doc = dict(self.desc, layout_memory=dict(source="test", layout=layout(0x80008000),
                                                 reference=layout(0x80004020)))
        self.desc["stages"][0]["memory_trace"] = [
            ref("sp_read", obj, "device", condition="sp") for obj in ("first", "second")]
        report = attach_layout_service(doc, self.machine)["layout_memory_report"][0]
        self.assertEqual(report["bounds_us"], [0, 0, 0])
        self.assertEqual(report["unpriced"]["service:sp_read.row_switch.sp"], 1)
        doc["layout_memory"]["include_non_console_prices"] = True
        report = attach_layout_service(doc, self.machine)["layout_memory_report"][0]
        self.assertEqual(report["bounds_us"], [.5, .5, .5])

    def test_recorded_decode_adds_only_the_difference_in_cache_service(self):
        program = dict(source="recorded cache-priced work", jobs=[self.program[1]],
                       memory_trace=self.trace)
        comparison = dict(source="recorded references", layout=layout(0x80004020),
                          reference=layout(0x80004020))
        doc = dict(self.desc, decode_program=program, layout_memory=comparison)
        choice = (1, 1, 0, "first", 0)
        plan.configure(doc, self.machine)
        self.assertAlmostEqual(plan.run(choice, True)[5]["elapsed_ms"], .005)
        comparison["layout"] = layout(0x80008000)
        plan.configure(doc, self.machine)
        self.assertAlmostEqual(plan.run(choice, True)[5]["elapsed_ms"], .006)
        del comparison["reference"]
        comparison["base_excludes_memory"] = True
        with self.assertRaisesRegex(ValueError, "disagree on base work pricing"):
            plan.configure(doc, self.machine)
        program["work_excludes_memory"] = True
        plan.configure(doc, self.machine)
        self.assertAlmostEqual(plan.run(choice, True)[5]["elapsed_ms"], .008)

    def test_prompt_only_replay_prices_the_prompt_and_ignores_future_traces(self):
        comparison = dict(source="test", layout=layout(0x80008000), reference=layout(0x80004020),
                          traces={"prompt": self.trace, "token.0.decode": self.trace})
        desc = dict(self.desc, layout_memory=comparison)
        receipt = {}
        walls, cpu = replay_case(plan, desc, self.machine, [self.program[1]], (),
                                 (1, 1, 0, "first", 0), receipt=receipt)
        self.assertEqual(walls, [.006])
        self.assertEqual(cpu, [.006])
        row, = receipt["details"]["layout_memory"]
        self.assertEqual(row["stage"], "prompt")


if __name__ == "__main__":
    unittest.main()

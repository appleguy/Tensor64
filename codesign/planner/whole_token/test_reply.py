import unittest
import plan
from reply import evaluate


class ReplyTest(unittest.TestCase):
    def test_kept_contents_remove_the_startup_command(self):
        workload = dict(sd_clock_mhz=100, stages=[dict(op="load", pre_cpu=0, pre_rsp=0, blocks=[
            dict(name="resident", home="ram", bytes=512, cpu=1000, rsp=2000)
        ])], ram_fixed=[], cart_fixed=[])
        machine = dict(pi=dict(min_start_us=10), sd=dict(clocks={"100": dict(
            rate_MBps=20, fixed_us=30, jump_us=0)}))
        warm = [dict(id="prompt", resource="CPU", work_us=1000)]
        startup = dict(id="copy", resource="PI", pi_class="default", bytes=1024, starts=1)
        cold = [startup, dict(warm[0], after=["copy"])]
        result = evaluate(plan, workload, machine, dict(cold=cold, preloaded=warm),
                          [{}, {}], (1, 1, 0, "first", 0))
        self.assertEqual(result["preloaded"]["later_ms"], [3, 3])
        self.assertGreater(result["cold"]["first_ms"], result["preloaded"]["first_ms"])
        self.assertAlmostEqual(result["cold"]["reply_ms"] - result["preloaded"]["reply_ms"],
                               result["cold"]["first_ms"] - result["preloaded"]["first_ms"])

    def test_prompt_adapter_retains_order_and_landing_dependencies(self):
        from reply import prompt_program
        graph = dict(jobs=[
            dict(id="read", resource="PI", bytes=512, starts=1, landing_after=["release"]),
            dict(id="use", resource="RSP", work_ns=1000, after=["read"]),
            dict(id="release", resource="CPU", work_ns=2000),
        ])
        opts = dict(pi_class="default", sd_class="default", preloaded=["read"])
        result = prompt_program(graph, **opts)
        self.assertEqual([job["id"] for job in result], ["release", "read", "use"])
        self.assertEqual(result[1]["resource"], "fence")
        self.assertEqual(result[1]["after"], ("release",))

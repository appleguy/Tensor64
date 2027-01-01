import unittest

import plan
from workload import expand_host_jobs


class OutputTest(unittest.TestCase):
    def test_selected_row_cannot_prefetch_through_scan(self):
        scan = dict(op="scan", pre_cpu=0, pre_rsp=0,
                    blocks=[dict(name="index", bytes=512, home="cart", cpu=0, rsp=100)])
        selected = dict(op="selected", pre_cpu=0, pre_rsp=0, row_count=2,
                        blocks=[dict(name="pair", bytes=1024, home="cart", cpu=2, rsp=5, rows=2)])
        workload = dict(sd_clock_mhz=100, stages=[], output=dict(scan=scan, selection=selected),
                        ram_fixed=[], cart_fixed=[])
        machine = dict(pi=dict(min_start_us=10), sd=dict(clocks={"100": dict(
            rate_MBps=20, fixed_us=30, jump_us=0)}))
        plan.configure(workload, machine)
        _, result, _, transfers, _, _, _, _, uses = plan.run((2, 1, 0, "first", 0), True)
        self.assertGreater(result[1]["head_ms"], 0)
        for scan_io, pair_io in zip(transfers[::2], transfers[1::2]):
            scan_end = uses[scan_io["use"]]["last"]
            self.assertGreaterEqual(pair_io["start"], scan_end)
            self.assertEqual(pair_io["bytes"], 1024)
        self.assertNotIn("known_after", selected["blocks"][0])
        selected["row_count"] = 3
        with self.assertRaisesRegex(ValueError, "row count"):
            plan.configure(workload, machine)


class HostJobTest(unittest.TestCase):
    def test_host_job_is_priced_per_call_and_waits_for_its_input(self):
        stage = dict(op="a", program=[
            dict(id="make", resource="CPU", host_cost="enc", calls=3, produces=["x"]),
            dict(id="use", resource="RSP", work_us=1, reads=["x"])])
        machine = dict(host_costs=dict(enc=dict(us_per_call=2.5, source="probe")))
        jobs = expand_host_jobs(dict(sd_clock_mhz=100, stages=[stage]), machine)["stages"][0]["program"]
        self.assertEqual(jobs[0]["work_us"], 7.5)
        self.assertEqual(jobs[1]["after"], ["make"])
        with self.assertRaisesRegex(ValueError, "sourced price"):
            expand_host_jobs(dict(sd_clock_mhz=100, stages=[stage]), {})


if __name__ == "__main__":
    unittest.main()

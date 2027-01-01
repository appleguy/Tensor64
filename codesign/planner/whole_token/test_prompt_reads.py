import unittest

import joint
import plan
from reply import replay_case


MACHINE = dict(memory=dict(rdram_total=8*1024**2), cart=dict(total=64*1024**2),
               pi=dict(min_start_us=10),
               sd=dict(clocks={"100": dict(rate_MBps=1, fixed_us=10, jump_us=1)}))
SPAN = dict(id="table", bytes=1024, source=512, destination=0x10000400, last_use="output")
RESERVATION = dict(owner="table", base=0x10000400, bytes=1024, through="output")
OPTIONS = dict(prices=dict(sector_bytes=512, max_sectors=1, sector_ns=512_000,
                           post_ns=5_000, start_ns=10_000, jump_ns=1_000, restart_ns=11_000),
               free_credits=1, serial_upper_MBps={"RSP": 500})
DESC = dict(sd_clock_mhz=100, ram_fixed=[],cart_fixed=[],stages=[dict(op="later", blocks=[], pre_cpu=60, pre_rsp=0)],
            read_ahead_layers=[dict(certain_reads=[SPAN], cart_reservations=[RESERVATION])],
            prompt_read_ahead=OPTIONS)
PROGRAM = [
    dict(id="poll", resource="fence"),
    dict(id="rsp", resource="RSP", ready_us=1, work_us=1000, minimum_ns=1_000_000),
    dict(id="read", resource="SD", after=["rsp"], read_ahead_polls=["poll"],
         starts=1, bytes=1024, sd_class="default", certain_read="table",
         read_offset=0, card_sector=1, cart_address=0x10000400),
    dict(id="output", resource="CPU", work_us=20, after=["read"]),
]
CHOICE = (1, 1, 0, "first", 1)


class PromptReadsTest(unittest.TestCase):
    def score(self, description=DESC, program=PROGRAM, *, cold=True, enabled=None):
        receipt = {}
        times, cpu = replay_case(plan, description, MACHINE, program, [{}], CHOICE,
                                 receipt=receipt, cold=cold, read_ahead=enabled)
        return times, cpu, receipt["details"].get("read_ahead")

    def test_opt_in_whole_reply_and_exact_off(self):
        baseline, cpu, result = self.score()
        self.assertIsNone(result)
        self.assertEqual(self.score(enabled=True, cold=False), (baseline, cpu, result))
        actual, read_cpu, result = self.score(enabled=True)
        self.assertEqual(result["demand_sectors_saved"], 1)
        self.assertEqual(len(result["commands"]), 1)
        self.assertAlmostEqual(baseline[0]-actual[0], .512)
        self.assertAlmostEqual(baseline[1]-actual[1], .512)
        self.assertAlmostEqual(read_cpu[0]-cpu[0], .005)
        self.assertEqual(cpu[1:], read_cpu[1:])

    def test_known_other_demand_wins(self):
        program = [*PROGRAM[:-1],
                   dict(id="known", resource="SD", bytes=512, starts=1, sd_class="default",
                        cart_address=0x10002000),
                   PROGRAM[-1]]
        _, _, result = self.score(program=program, enabled=True)
        self.assertEqual(result["commands"], [])

    def test_no_bound_no_read(self):
        program = [dict(row, minimum_ns=0) if row["id"]=="rsp" else row for row in PROGRAM]
        _, _, result = self.score(program=program, enabled=True)
        self.assertEqual(result["commands"], [])


    def test_no_post_visit_still_blocks_launch_at_its_site(self):
        options = dict(OPTIONS, visit_prices_us={"check": dict(idle=40, busy=80)})
        desc = dict(DESC, prompt_read_ahead=options)
        poll = dict(PROGRAM[0], read_ahead_visit={"price": "check", "before_launch": "rsp"})
        rows = [poll, *PROGRAM[1:]]
        baseline, cpu, _ = self.score(description=desc, program=rows)
        timed, charged, receipt = self.score(description=desc, program=rows, enabled=True)
        self.assertEqual(receipt["commands"], [])
        self.assertEqual(len(receipt["visits"]), 1)
        self.assertAlmostEqual(timed[0]-baseline[0], .040)
        self.assertAlmostEqual(charged[0]-cpu[0], .040)

    def test_under_launch_cpu_overlaps_and_charges_busy_visit(self):
        options = dict(OPTIONS, visit_prices_us={"check": dict(idle=40, busy=80)})
        desc = dict(DESC, prompt_read_ahead=options)
        sd = dict(id="inflight", resource="SD", bytes=512, starts=1, sd_class="default",
                  cart_address=0x10002000)
        poll = dict(PROGRAM[0], read_ahead_visit={"price": "check", "under_job": "rsp"})
        rows = [sd, PROGRAM[1], poll, *PROGRAM[2:]]
        baseline, cpu, _ = self.score(description=desc, program=rows)
        timed, charged, receipt = self.score(description=desc, program=rows, enabled=True)
        self.assertEqual(receipt["commands"], [])
        self.assertEqual(receipt["visits"][0]["state"], "busy")
        self.assertEqual(timed, baseline)
        self.assertAlmostEqual(charged[0]-cpu[0], .080)

    def test_actual_post_and_check_share_launch_blocker(self):
        options = dict(OPTIONS, visit_prices_us={"check": dict(idle=40, busy=80)})
        desc = dict(DESC, prompt_read_ahead=options)
        poll = dict(PROGRAM[0], read_ahead_visit={"price": "check", "before_launch": "rsp", "deadline": "read"})
        rows = [poll, *PROGRAM[1:]]
        baseline, cpu, _ = self.score(description=desc, program=rows)
        timed, charged, receipt = self.score(description=desc, program=rows, enabled=True)
        self.assertEqual(len(receipt["commands"]), 1)
        self.assertTrue(receipt["visits"][0]["posted"])
        self.assertEqual(receipt["visits"][0]["end_us"]-receipt["visits"][0]["start_us"], 45)
        self.assertAlmostEqual(baseline[0]-timed[0], .467)
        self.assertAlmostEqual(charged[0]-cpu[0], .045)

    def test_search_ranks_default_and_enabled(self):
        case = dict(name="short", prompt_tokens=1, prompts={"one": PROGRAM}, routes=[{}],
                    mandatory_prompt=[])
        desc = dict(DESC, read_ahead_orders=[["table"]])
        result = joint.solve_replies(plan, desc, MACHINE, [case],
                                     [dict(name="one", choice=CHOICE)], [2], seconds=1)
        self.assertEqual(result["layout"]["read_ahead_order"], ["table"])
        self.assertEqual(len(result["evaluated"]), 2)


if __name__ == "__main__":
    unittest.main()

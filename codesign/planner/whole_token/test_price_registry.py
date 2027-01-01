"""Tests included in the proposed whole-token price registry patch."""
import unittest

import plan
from geometry import PlacementError
from io_program import run_program
from prices import BuildPrices, priced_banks


class PriceRegistryTests(unittest.TestCase):
    def setUp(self):
        self.machine = {
            "pi": {},
            "build_prices": {"warm": {
                "source": "133 MHz test receipt",
                "sd_clock_mhz": 133,
                "pi": {},
                "sd": {"default": dict(rate_MBps=45.24, fixed_us=257, jump_us=None)},
            }},
            "rsp_launch_prices": {
                "expert.slab": dict(us_per_launch=120, timing="emulator-scaled", source="fixture"),
            },
        }
        self.rsp = dict(id="slab", resource="RSP", rsp_cost="expert.slab")
        self.sd = dict(id="read", resource="SD", sd_class="default", starts=1, bytes=512)
        self.description = dict(model="fixture", build="warm", sd_clock_mhz=133,
                                score_once=True, ram_fixed=[], cart_fixed=[])

    def configure(self, *program):
        stage = dict(op="fixture", phase="expert", blocks=[], pre_rsp=0, pre_cpu=0, program=list(program))
        description = dict(self.description, stages=[stage])
        plan.configure(description, self.machine)

    def test_unknown_rsp_class(self):
        with self.assertRaisesRegex(ValueError, "needs a sourced price"):
            self.configure(dict(self.rsp, rsp_cost="unknown"))

    def test_rsp_price_missing_source(self):
        del self.machine["rsp_launch_prices"]["expert.slab"]["source"]
        with self.assertRaisesRegex(ValueError, "needs a sourced price"):
            self.configure(self.rsp)

    def test_rsp_price_cannot_also_be_inline(self):
        with self.assertRaisesRegex(ValueError, "no other price"):
            self.configure(dict(self.rsp, work_us=7))

    def test_rsp_fraction_above_one(self):
        with self.assertRaisesRegex(ValueError, "fraction exceeds one"):
            self.configure(dict(self.rsp, rsp_fraction=1.1))

    def test_unmeasured_133_class_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no matching SD price.*short"):
            self.configure(dict(self.sd, sd_class="short"))

    def test_missing_groupf_has_no_fallback(self):
        job = dict(self.sd, bank_class="groupf-133", cart_address=0, bank_pi_from=[])
        with self.assertRaisesRegex(PlacementError, "missing sourced SD bank price"):
            priced_banks(job, self.machine)

    def test_accepted_rsp_fraction_and_contiguous_sd(self):
        self.configure(dict(self.rsp, rsp_fraction=0.25), self.sd)
        self.assertEqual(plan.S[0]["program"][0]["work_us"], 30)
        self.assertEqual(plan.S[0]["program"][0]["price_timing"], "emulator-scaled")
        _, work, _ = run_program(plan.S[0]["program"], None, sd_price=lambda _: plan.PRICE.read({}))
        self.assertAlmostEqual(work["SD"], 257+512/45.24)
        self.assertEqual(work["RSP"], 30)

    def test_unknown_133_jump_is_refused_for_counted_and_dynamic_commands(self):
        prices = BuildPrices(dict(self.description, stages=[]), self.machine)
        rate = lambda _: prices.read({})
        with self.assertRaisesRegex(ValueError, "no measured SD jump price"):
            run_program([dict(self.sd,jumps=1)], None, sd_price=rate)
        policy = dict(short_skip_us=20, short_skip_sectors=512, join_lead_us=50)
        read = dict(self.sd, sector=10, sd_policy=policy)
        jump = dict(read, id="jump", sector=12)
        with self.assertRaisesRegex(ValueError, "no measured SD jump price"):
            run_program([read, jump], None, sd_price=rate)

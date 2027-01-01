import unittest

from prices import BuildPrices, priced_banks


class CardClockTests(unittest.TestCase):
    def setUp(self):
        sd = dict(rate_MBps=45.3, fixed_us=257, jump_us=120)
        self.machine = dict(pi={}, build_prices={"bench": dict(
            source="probe", pi={}, sd={"default": sd}, sd_clock_mhz=133)})
        self.description = dict(build="bench", stages=[], sd_clock_mhz=133)

    def test_matching_build_clock(self):
        self.assertEqual(BuildPrices(self.description,self.machine).read({}).rate_MBps,45.3)

    def test_rejects_clock_from_other_build(self):
        with self.assertRaisesRegex(ValueError, "card clock mismatch.*100.*133"):
            BuildPrices(dict(self.description,sd_clock_mhz=100),self.machine)

    def test_rejects_unlabeled_prices_for_clocked_plan(self):
        del self.machine["build_prices"]["bench"]["sd_clock_mhz"]
        with self.assertRaisesRegex(ValueError,"missing card clock"):
            BuildPrices(self.description,self.machine)

    def test_rejects_mixed_class_clock(self):
        self.machine["build_prices"]["bench"]["sd"]["default"]["sd_clock_mhz"] = 100
        with self.assertRaisesRegex(ValueError,"card clock mismatch.*133.*100"):
            BuildPrices(self.description,self.machine)

    def test_rejects_bank_override_from_other_clock(self):
        self.machine["sd_bank_overlap"] = {"old":dict(
            source="bank probe", sd_clock_mhz=100, bank_mask=0x3000000,
            idle_us_sector=11, same_us_sector=15, other_us_sector=12)}
        job = priced_banks(dict(id="test",resource="SD",bank_class="old",bank_pi_from=[],
                                bytes=512,cart_address=0x10000000),self.machine)
        self.description["stages"] = [dict(op="prompt",blocks=[],program=[job])]
        with self.assertRaisesRegex(ValueError,"card clock mismatch.*133.*100"):
            BuildPrices(self.description,self.machine)

    def test_rejects_legacy_100_on_133_plan(self):
        self.machine.update(pi=dict(min_start_us=0),sd=dict(clocks={"100":dict(
            rate_MBps=40,fixed_us=330,jump_us=120)}))
        with self.assertRaisesRegex(ValueError,"card clock mismatch.*133.*100"):
            BuildPrices(dict(sd_clock_mhz=133, stages=[]),self.machine)

    def test_legacy_default_bank_is_known_100_and_groupf_can_be_selected(self):
        machine = self.machine
        machine["sd_bank_overlap"] = {"r8-216":dict(
            source="r8 probe", bank_mask=0x3000000, idle_us_sector=11,
            same_us_sector=15, other_us_sector=12)}
        job = dict(id="test",resource="SD",bank_class="r8-216",bank_pi_from=[],
                   bytes=512,cart_address=0x10000000)
        stage = dict(op="prompt",blocks=[],program=[priced_banks(job,machine)])
        self.description["stages"] = [stage]
        with self.assertRaisesRegex(ValueError,"card clock mismatch.*133.*100"):
            BuildPrices(self.description,machine)
        machine["sd_bank_overlap"]["groupf-133"] = dict(
            source="fixture", sd_clock_mhz=133, bank_mask=0x3000000,
            idle_us_sector=512/45.30, same_us_sector=512/45.24, other_us_sector=512/45.24)
        stage["program"] = [priced_banks(dict(job,bank_class="groupf-133"),machine)]
        self.assertEqual(BuildPrices(self.description,machine).read({}).rate_MBps,45.3)
        self.assertAlmostEqual(stage["program"][0]["bank_samples"][1],512/45.24)

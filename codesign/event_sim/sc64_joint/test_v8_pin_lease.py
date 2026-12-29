"""Observed leases must follow the actual source even with early dispatch."""
import unittest

from .v8_pin_lease import observed_lifetimes


class AttachTest(unittest.TestCase):
    def setUp(self):
        self.pin = dict(pin=256, archived_lba=3000, sectors=204, decode1_local=6, pi_lo="0x12780000")
        self.row = dict(id=5, rail=0, lba=3000, sectors=204, cart=0x12000200, dram=0x280000,
                        ticks=dict(sd_lo=10, sd_result=20, pi_lo=21, pi_join=31),
                        use=dict(lo=40, hi=50, last=60))
        self.trace = dict(timing_usable=True, token_trace=dict(schema="tbtp-observed-v1",
                          waits=dict(complete=True), trace=dict(lo=1, hi=70), requests=[self.row]))

    def test_join_by_exact_source(self):
        hit, = observed_lifetimes([self.pin], self.trace)
        self.assertEqual((hit["observed_id"], hit["decode1_local"]), (5, 6))
        self.assertEqual((hit["scratch_pi"], hit["pi_lo"]), ("0x12000200", "0x12780000"))
        self.assertEqual((hit["count_pi_join"], hit["observed_last"]), (31, 60))

    def test_no_ambiguous_duplicate(self):
        self.trace["token_trace"]["requests"].append(dict(self.row))
        with self.assertRaisesRegex(ValueError, "2 matching"):
            list(observed_lifetimes([self.pin], self.trace))

    def test_no_sdk_or_short_match(self):
        for change in (dict(rail=1), dict(sectors=203), dict(lba=2999)):
            self.trace["token_trace"]["requests"] = [dict(self.row, **change)]
            with self.assertRaisesRegex(ValueError, "0 matching"):
                list(observed_lifetimes([self.pin], self.trace))

    def test_no_use_before_join(self):
        self.row["use"]["lo"] = 30
        with self.assertRaisesRegex(ValueError, "last use"):
            list(observed_lifetimes([self.pin], self.trace))

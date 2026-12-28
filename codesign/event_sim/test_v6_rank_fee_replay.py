import unittest

from .v6_rank_fee_replay import WORK_TERMS, fees, layer_delta


class RankFeeReplayTest(unittest.TestCase):
    def test_measured_quotes(self):
        q4 = dict(changed_nominal=58, unchanged_nominal=57, changed_selector=58,
                  order_excluding_pi_delta=1016.5, changed_high=100, unchanged_high=58,
                  lookup_total_delta=-210, indexed_total_delta=-849)
        q6 = dict(changed_nominal=1545, unchanged_nominal=1545, changed_high=3118,
                  unchanged_high=3118, ac_total_delta=1544)
        quote = fees(q4, q6, 1963)
        self.assertEqual([q["q4"] for q in quote.values()],
                         [(58, 57), (1075, 57), (2063, 58), (-210, -849)])
        self.assertEqual(quote["primary"]["q6"], (1545, 1545))

    def test_replace_instead_of_stack(self):
        components = dict.fromkeys(WORK_TERMS, 0)
        components.update(pi_bytes=4*1332*512, demand_sectors=3236, pi=138, cold_jobs=25,
                          exposed=800)
        old = dict(id="b01", step=1, layer=2, keys=[4, 18, 17, 11], early_slate=[], early_jobs=[],
                   cursor=85, body_wrap_count=0, combine_count=1, terminal_window=1,
                   depths=[4, 4, 3, 4], owners=[[1], [2], [3], [4]], components=components,
                   controller_count=640, expert_count=3000)
        lookup = old | dict(service_to_logical=[0, 1, 3, 2], service_keys=[4, 18, 11, 17],
                            depths=[4, 4, 4, 3], owners=[[1], [2], [4], [3]],
                            components=components | {"exposed": 200}, selector_count=512,
                            controller_count=1152, expert_count=2912)
        result = layer_delta(old, lookup, {"primary": {"q4": (58, 57)}})
        self.assertEqual((result["archived"], result["gross"], result["gains"]["primary"]),
                         (88, 600, 542))
        with self.assertRaisesRegex(ValueError, "unmatched traffic"):
            layer_delta(old, lookup | {"components": lookup["components"] | {"pi_bytes": 1}}, {})


if __name__ == "__main__":
    unittest.main()

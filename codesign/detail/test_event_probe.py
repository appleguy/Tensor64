import unittest

from event_probe import split_scores


def forecast(quiet, loaded):
    case = dict(probe="7", name="part", a="1", b="0", heat="cold", in_cache_ticks="8",
                i_refills="1", d_refills="2", writebacks="0")
    return [dict(case, load="alone", model_ticks=str(quiet)),
            dict(case, load="rsp full", model_ticks=str(loaded)),
            dict(case, heat="warm", load="alone", model_ticks="8")]


class SplitScoreTest(unittest.TestCase):
    def test_uses_independent_quiet_controls(self):
        measured = {
            ("7", "part", "1", "0", "cold", "alone"): (20, 19, 21),
            ("7", "part", "1", "0", "cold", "rsp full"): (24, 23, 25),
        }
        _, loaded, warm = split_scores("7", forecast(22, 25), forecast(22, 30), measured)
        self.assertEqual(loaded["quiet_error_pct"], 10)
        self.assertEqual(loaded["console_added_ticks"], 4)
        self.assertEqual(loaded["added_error_128_pp"], -5)
        self.assertEqual(loaded["added_error_256_pp"], 20)
        self.assertNotIn("quiet_error_pct", warm)
        self.assertNotIn("added_error_128_pp", warm)

    def test_turns_share_quiet_forecast(self):
        with self.assertRaisesRegex(ValueError, "changed the quiet control"):
            list(split_scores("7", forecast(22, 25), forecast(23, 30), {}))


if __name__ == "__main__":
    unittest.main()

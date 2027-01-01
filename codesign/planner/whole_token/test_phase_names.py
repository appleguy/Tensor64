"""Stage names of another model must raise, not count as V6's dense part."""
import unittest

from score_run import stage_mapping
from v6_phases import phase


def forecast(**extra):
    spans = [{"resource": "wall", "cause": "elapsed", "phase": name} for name in ("dense", "expert", "head")]
    return {"prediction": {"spans": spans}, **extra}


class PhaseNames(unittest.TestCase):
    def test_recorded_names(self):
        for name, expected in (("0 start", "dense"), ("1 op 0", "dense"), ("7 op 10", "dense"),
                               ("8 op 5", "expert"), ("9 chosen", "expert"), ("267 op 9", "head"),
                               ("launch 12", "dense")):
            self.assertEqual(phase(name), expected, name)

    def test_unknown_names_raise(self):
        for name in ("mlp", "self_attn.o", "router", "lm_head", "moe", "12 op 12"):
            with self.assertRaisesRegex(ValueError, "no phase known"):
                phase(name)

    def test_forecast_needs_its_own_mapping(self):
        with self.assertRaisesRegex(ValueError, "phase_by_op"):
            stage_mapping(forecast())
        self.assertEqual(stage_mapping(forecast(phase_by_op={"3": "head"})), {"3": "head"})
        self.assertEqual(stage_mapping(forecast(inputs={"schedule": {"legacy_phase_reader": True}}))["9"], "head")


if __name__ == "__main__":
    unittest.main()

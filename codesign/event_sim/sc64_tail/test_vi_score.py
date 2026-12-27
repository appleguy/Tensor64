import unittest

from .vi_score import phase, interaction, crossover


class BeamTest(unittest.TestCase):
    def test_wrap_and_interior(self):
        def span(start, end):
            return phase(dict(start_current=start, end_current=end), 146, 402, 525)
        self.assertEqual(span(196,324), "active")
        self.assertEqual(span(430,32), "blank")
        self.assertEqual(span(430,146), "edge")
        self.assertEqual(span(0,402), "edge")
        self.assertEqual(span(400,402), "edge")
        self.assertEqual(span(146,401), "active")

    def test_interaction_removes_both_offsets(self):
        self.assertEqual(interaction(dict(high_196=117, low_196=103,
                                          high_430=109, low_430=100)), 5)

    def test_matched_display_shift(self):
        def cases(origin, penalty):
            rows = []
            for a, t in (("low", 196), ("high", 196), ("high", 430), ("low", 430)):
                cfg = dict(control=2, origin=origin, width=320, h_start=1, v_start=146*65536+402,
                           v_sync=525, x_scale=1, y_scale=1)
                vi = dict(arm=cfg, done=cfg, target=t, dram=a)
                address = 0x200000 if a == "high" else 0x100000
                cost = penalty if t == 196 and a == "high" else 0
                pi = [dict(dram=address, band=min(i,3), bytes=n, len_lo=100*i,
                           join_hi=100*i+10+cost, vi=dict(start_current=t, end_current=t+2))
                      for i,n in enumerate((52224,52224,52224,32768,19456))]
                rows.append(dict(vi=vi, case=a+str(t), pi=pi, first_sample=500, first_head=8, wall_count=550))
            return dict(mode="image_c", timing_usable=True, trace_usable=True, cases=rows+rows[::-1])
        forecast = dict(low_196=410, high_196=420, low_430=410, high_430=410)
        a = cases(0x244080, 10)
        result = crossover(a, cases(0x344080, 0), forecast)
        self.assertEqual(result["effect"]["wire"]["mirrored"], [50,50])
        self.assertEqual(result["prediction_error"], 0)
        with self.assertRaisesRegex(ValueError, "display shift"):
            crossover(a, a, forecast)

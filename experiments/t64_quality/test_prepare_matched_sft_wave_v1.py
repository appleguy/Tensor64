import unittest
from experiments.t64_quality import prepare_matched_sft_wave_v1 as W
from experiments.t64_quality import queue_english_facts_long_wrx80_v2 as q


class T(unittest.TestCase):
    def test_wave_validates_in_queue(self):
        wave = W.build("L200_lead_5b", 600, ["A=default", "B=data_x:" + "a" * 64], "n")
        taken = {"L200_lead_5b", "L200_lead_5b_eval"}
        for e in wave:
            q.validate_append_entry(e, taken)
            taken.add(e["id"])
        self.assertEqual(wave[2]["sft"]["data_dir"], "data_x")
        with self.assertRaises(ValueError):
            q.validate_append_entry({"id": "C", "sft": {"base": "L200_lead_5b", "data_dir": "x"}}, taken)

if __name__ == "__main__":
    unittest.main()

import unittest

from experiments.t64_quality.e2e_decoder_v1.verify_e2e_physical_sram_v1 import verify_decode_ticks, verify_timing_rows


class TimingRowBindingTest(unittest.TestCase):
    def setUp(self):
        self.results = [{"ids": [1, 2]}, {"ids": [3]}]
        self.rows = [
            "T64BENCH,E2E_PROMPT,p=1,len=1,gen=2",
            "T64BENCH,E2E_PROMPT,p=0,len=2,gen=2",
            "T64BENCH,E2E_STAGES,p=0,scope=prefill,tokens=1",
            "T64BENCH,E2E_STAGES,p=0,scope=decode,tokens=2",
            "T64BENCH,E2E_STAGES,p=1,scope=prefill,tokens=0",
            "T64BENCH,E2E_STAGES,p=1,scope=decode,tokens=2",
        ]

    def test_reordered_prompts_are_bound_by_identity(self):
        prompts, stages = verify_timing_rows(self.rows, self.results, 2)
        self.assertEqual(prompts[0]["len"], "2")
        self.assertEqual(stages[(1, "prefill")]["tokens"], "0")

    def test_duplicate_missing_and_wrong_shapes_are_rejected(self):
        for index, replacement in [
            (0, self.rows[1]),
            (0, "T64BENCH,E2E_PROMPT,p=1,len=2,gen=2"),
            (4, self.rows[2]),
            (4, "T64BENCH,E2E_STAGES,p=1,scope=prefill,tokens=1"),
            (5, "T64BENCH,E2E_STAGES,p=2,scope=decode,tokens=2"),
        ]:
            rows = self.rows.copy()
            rows[index] = replacement
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                verify_timing_rows(rows, self.results, 2)
        with self.assertRaises(ValueError):
            verify_timing_rows(self.rows[:-1], self.results, 2)

    def test_count_deltas_and_prompt_sum(self):
        tokens = [{"start": "4294967290", "end": "5", "ticks": "11"},
                  {"start": "10", "end": "30", "ticks": "20"}]
        self.assertEqual(verify_decode_ticks(tokens, {"decode_ticks": "31"}), [11, 20])
        for key, value in [("ticks", "12"), ("start", "-1"), ("end", "4294967296"),
                           ("ticks", "0"), ("ticks", "2147483648")]:
            changed = [dict(t) for t in tokens]
            changed[0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                verify_decode_ticks(changed, {"decode_ticks": "31"})
        with self.assertRaises(ValueError):
            verify_decode_ticks(tokens, {"decode_ticks": "30"})


if __name__ == "__main__":
    unittest.main()

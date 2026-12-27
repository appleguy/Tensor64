"""Synthetic checks for the paired head and free-history comparison."""

import unittest

from benchmarks.n64.tinybrain.q8_head_quality import quality


def step(index, prev, chosen, *, native, first, gap, mode, count=0, piece=""):
    ids = [first, 10 if first != 10 else 11, 12, 13]
    return dict(name="T", step=index, input=prev, native_id=native, ids=ids,
                native_rank=ids.index(native) + 1, native_gap=0.2, q8_top=1,
                rescore2_id=native, rescore4_id=native, gap=gap, mode=mode,
                positions=1 if index else 3, chosen_id=chosen, piece_hex=piece.encode().hex(),
                rms=0.02, max_error=0.1, rescored=count)


class Quality(unittest.TestCase):
    def setUp(self):
        self.native = [
            step(0, 25, 10, native=10, first=11, gap=0.05, mode="matched", piece="a"),
            step(1, 10, 7, native=7, first=7, gap=1, mode="matched")]
        self.raw = [
            step(0, 25, 11, native=10, first=11, gap=0.05, mode="free", piece="b"),
            step(1, 11, 18, native=18, first=18, gap=1, mode="free", piece="c"),
            step(2, 18, 7, native=7, first=7, gap=1, mode="free")]
        self.rescued = [dict(row, mode="free", rescored=2 if i == 0 else 0)
                        for i, row in enumerate(self.native)]

    def compare(self):
        return quality(self.native, self.raw, self.rescued, 0.05)

    def test_inclusive_threshold_and_separate_histories(self):
        result = self.compare()
        self.assertEqual(result["metrics"]["positions"], 4)
        self.assertEqual(result["metrics"]["q8_changes"], 1)
        self.assertEqual(result["metrics"]["raw_answers_changed"], 1)
        self.assertEqual(result["metrics"]["raw_eos_changed"], 1)
        self.assertEqual(result["metrics"]["gap2_eos_changed"], 0)
        self.assertEqual(result["metrics"]["gap2_streams_changed"], 0)
        self.assertEqual(result["metrics"]["gap2_rescored"], 1)
        self.assertEqual(result["free"]["T"]["raw"]["first_difference"], 0)

    def test_bad_prefix(self):
        self.raw[0]["input"] += 1
        with self.assertRaisesRegex(ValueError, "before divergence"):
            self.compare()

    def test_gap_is_binary32(self):
        for run in (self.native, self.raw, self.rescued):
            run[0]["gap"] = 0.0500000007  # %.9g representation of 0.05f
        self.assertEqual(self.compare()["metrics"]["gap2_rescored"], 1)
        for run in (self.native, self.raw, self.rescued):
            run[0]["gap"] = 0.0500000045  # next binary32 value above 0.05f
        with self.assertRaisesRegex(ValueError, "policy"):
            self.compare()

    def test_same_stop_position_different_id(self):
        self.raw.pop()
        self.raw[1].update(chosen_id=1, ids=[1, 10, 12, 13], piece_hex="")
        self.assertEqual(self.compare()["metrics"]["raw_eos_changed"], 1)

    def test_bad_history_after_fork(self):
        self.raw[1]["input"] = 10
        with self.assertRaisesRegex(ValueError, "history"):
            self.compare()

    def test_truncated_continuation(self):
        self.rescued.pop()
        with self.assertRaisesRegex(ValueError, "truncated"):
            self.compare()

    def test_wrong_rescue(self):
        self.rescued[0]["rescored"] = 0
        with self.assertRaises(ValueError):
            self.compare()


if __name__ == "__main__":
    unittest.main()

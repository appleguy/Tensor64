import unittest
from reply_score import reply_score, search_reply


class ReplyScoreTest(unittest.TestCase):
    def test_uses_one_first_and_n_minus_one_later_tokens(self):
        row = reply_score([(10,3),(12,4)],[(1,.5),(3,1.5)], [1,16])
        self.assertEqual(row[1]["total_ms"], 11)
        self.assertEqual(row[16]["total_ms"], 41)
        self.assertEqual(row[16]["cpu_first_ms"], 3.5)
        self.assertEqual(row[16]["cpu_later_ms"], 15)
        self.assertEqual(row[16]["samples"], (2,2))

    def test_shared_layout_uses_fit_only_and_breaks_ties_by_cpu(self):
        def prompt(layout, case):
            self.assertEqual(case, "fit prompt")
            return (100-layout, 8-layout)

        def later(layout, case):
            self.assertEqual(case, "fit later token")
            return None if layout == 3 else (10+layout, 2)

        layout, score, attempts, _ = search_reply(
            0, lambda _: [(1, 2, 3)], prompt, later,
            ["fit prompt"], ["fit later token"], [2],
        )
        self.assertEqual((layout, score, attempts), (2, (110, 8), 3))

import unittest

from v8_combined_three import build, parse


class CombinedThree(unittest.TestCase):
    def test_combined_only(self):
        src = build()
        self.assertIn('live_ranks=i ? 3 : 4', src)
        self.assertIn('TABLE_TYPE = Q4_K', src)
        self.assertIn('TB_GGUF_BYTES 218452192u', src)
        self.assertNotIn('layer < 9 && layer % 3 ? Q4_K', src)

    def test_rank_trace(self):
        rows = [[-1,0,0,i,0,2,4,6] for i in range(12)] + [[23,32,512]]
        rows += [[-1,1,1,i,3,2,0] for i in range(12)] + [[7,32,512]]
        ids, steps = parse([5], 23, rows)
        self.assertEqual(ids, [23,7])
        self.assertEqual([s['fanout'] for s in steps], [4,3])
        for invalid in (rows[1:], rows[:-1], rows + rows[-1:], rows[:13]+rows[14:]):
            with self.assertRaises(ValueError):
                parse([5], 23, invalid)
        with self.assertRaises(ValueError):
            parse([5], 22, rows)
        rows[-2].append(6)
        with self.assertRaises(ValueError):
            parse([5], 23, rows)

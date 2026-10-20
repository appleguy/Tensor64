import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import check_icache_alias as c

NM = """80000870 000000e4 T lrintf
80014460 00000500 T attention
80012ae0 00000500 T attention_clear
00000000 00000000 a junk
"""


class T(unittest.TestCase):
    def test_overlap(self):
        s = c.parse_nm(NM)
        s['attention'] = (0x80014828, 0xe4)  # offset 0x0828 -> lines overlap lrintf at 0x0870
        r = c.check_pairs(s, [('attention', 'lrintf')])[0]
        self.assertTrue(r['overlap'])
        self.assertGreater(r['overlap_lines'], 0)

    def test_no_overlap(self):
        s = c.parse_nm(NM)
        s['attention'] = (0x80012ae0, 0x500)
        self.assertFalse(c.check_pairs(s, [('attention', 'lrintf')])[0]['overlap'])

    def test_wrap(self):  # 16 KiB aliasing: 0x80004870 maps onto 0x80000870
        self.assertEqual(c.line_set(0x80004870, 4), c.line_set(0x80000870, 4))

    def test_missing(self):
        with self.assertRaises(KeyError):
            c.check_pairs(c.parse_nm(NM), [('nope', 'lrintf')])


if __name__ == '__main__':
    unittest.main()

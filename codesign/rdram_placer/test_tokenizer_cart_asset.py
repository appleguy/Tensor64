import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tokenizer_cart_asset as t
from check_ledger import check_ledger

SAMPLE = ['Hello, world!', 'The N64 has 4 MiB of RDRAM.', 'café naïve 日本語 \U0001f600', '  tabs\tand\nnewlines  ', '']


@unittest.skipUnless(t.TOK_ROOT.exists(), 'private tokenizers absent')
class CartAssetTests(unittest.TestCase):
    def test_all_sizes(self):
        for v in t.SIZES:
            p = t.TOK_ROOT / str(v) / 'tokenizer.json'
            _, a = t.build_asset(p)
            _, b = t.build_asset(p)
            self.assertEqual(t.sha(a), t.sha(b))
            led = t.derived_ledger(t.sha(p.read_bytes()), a, 5343264)
            self.assertEqual(check_ledger(led)['verdict'], 'PASS_LEDGER_V2_LIMITED')
            self.assertEqual(t.round_trip(p, a, [x for x in SAMPLE if x])['mismatches'], 0)

    def test_ledger_rejects_missing_asset(self):
        led = t.derived_ledger('0' * 64, b'x', 0)
        led['tokenizer_cart_asset'] = None
        self.assertEqual(check_ledger(led)['verdict'], 'FAIL')


if __name__ == '__main__':
    unittest.main()

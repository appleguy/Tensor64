import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tokenizer_cart_asset as t
from check_ledger import check_ledger

SAMPLE = ['Hello, world!', 'The N64 has 4 MiB of RDRAM.', 'café naïve 日本語 \U0001f600', '  tabs\tand\nnewlines  ', '']


class CartAssetTests(unittest.TestCase):
    @unittest.skipUnless(t.TOK_ROOT.exists(), 'private tokenizers absent')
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
        led = t.derived_ledger('0' * 64, b'x', 5343264)
        led['tokenizer_cart_asset'] = None
        self.assertEqual(check_ledger(led)['verdict'], 'FAIL')

    def test_candidate_must_fit_fixture_slot(self):
        base = json.loads(t.BASE_LEDGER.read_text())['tokenizer_cart_asset']
        start, size = base['rom_offset'], base['bytes']
        for blob, offset in ((b'x', 0), (b'x', start + 1), (b'x' * (size + 1), start)):
            with self.subTest(offset=offset, size=len(blob)):
                with self.assertRaisesRegex(ValueError, 'fixture slot'):
                    t.derived_ledger('0' * 64, blob, offset)
        led = t.derived_ledger('0' * 64, b'x' * size, start)
        self.assertEqual(led['candidate_layout_scope']['evidence_class'], 'HOST_FIXTURE_ONLY')
        result = check_ledger(led)
        self.assertEqual(result['verdict'], 'PASS_LEDGER_V2_LIMITED')
        self.assertIn('not a candidate ROM link or measurement', result['note'])
        for change in ({'bytes': size + 1}, {'rom_offset': str(start)}):
            with self.subTest(change=change):
                candidate = {**led, 'tokenizer_cart_asset': {**led['tokenizer_cart_asset'], **change}}
                self.assertEqual(check_ledger(candidate)['verdict'], 'FAIL')


if __name__ == '__main__':
    unittest.main()

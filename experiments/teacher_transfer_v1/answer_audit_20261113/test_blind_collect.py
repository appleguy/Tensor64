import json
from pathlib import Path
import tempfile
import unittest

import blind_collect as c


class CollectorTest(unittest.TestCase):
    def test_complete_and_invalid_reviews(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'review.jsonl'
            row = {'item_id': 'a', 'responsiveness': 'yes', 'coherence': 'unclear', 'repetition': 'no'}
            p.write_text(json.dumps(row) + '\n')
            self.assertEqual(c.read_review(p, {'a'})['a']['coherence'], 'unclear')
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                c.read_review(p, {'a', 'b'})
            p.write_text((json.dumps(row) + '\n') * 2)
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                c.read_review(p, {'a'})
            row['coherence'] = 'maybe'; p.write_text(json.dumps(row) + '\n')
            with self.assertRaisesRegex(ValueError, 'invalid'):
                c.read_review(p, {'a'})

    def test_real_packet_with_synthetic_readers(self):
        root = Path('/Volumes/NVM/Tensor64-Private/working/answer-audit-20261113/fixed95-blind-descriptive-v2')
        if not root.exists():
            self.skipTest('private packet unavailable')
        ids = [x['item_id'] for x in c.rows(root / 'review/items.jsonl')]
        with tempfile.TemporaryDirectory() as d:
            one, two = Path(d) / 'one', Path(d) / 'two'
            def write(path, first):
                with path.open('w') as f:
                    for index, item in enumerate(ids):
                        row = {'item_id': item, 'responsiveness': 'yes', 'coherence': 'unclear' if index == 0 and first else 'yes', 'repetition': 'no'}
                        f.write(json.dumps(row) + '\n')
            write(one, True); write(two, False)
            result = c.analyze(root / 'review', root / 'key', one, two)
            self.assertEqual(result['agreement']['coherence']['exact_agreement'], 1519)
            self.assertEqual(len(result['per_reader_seed']), 48)
            self.assertTrue(all(r['denominator_per_arm'] == 95 for r in result['per_reader_seed']))
            with self.assertRaisesRegex(ValueError, 'same review file'):
                c.analyze(root / 'review', root / 'key', one, one)
            two.write_text(two.read_text().splitlines()[0] + '\n')
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                c.analyze(root / 'review', root / 'key', one, two)


if __name__ == '__main__':
    unittest.main()

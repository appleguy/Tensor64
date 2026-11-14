import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import blind_packet as b


class BlindPacketTest(unittest.TestCase):
    def test_real_cohort_and_fail_closed(self):
        root = Path('/Volumes/NVM/Tensor64-Private/working/loop-quality-20261113/seed18_input')
        refs = Path('/Volumes/NVM/Tensor64-Private/working/answer-audit-20261113/fixed95-source-20261113/references.jsonl')
        readiness = Path(__file__).parent.parent / 'loop_quality_20261113/seed18_closeout/readiness.json'
        if not root.exists() or not refs.exists():
            self.skipTest('private generation cohort unavailable')
        hashes = json.loads(readiness.read_text())['generations']['sha256']
        records = b.collect(root, refs, hashes)
        self.assertEqual(len(records), 1520)
        bad = dict(hashes); bad['sqce11'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            b.collect(root, refs, bad)
        with tempfile.TemporaryDirectory() as d:
            badrefs = Path(d) / 'bad.jsonl'
            rows = b.read_jsonl(refs); rows[-1] = rows[0]
            badrefs.write_text(''.join(json.dumps(x) + '\n' for x in rows))
            with self.assertRaisesRegex(ValueError, 'duplication'):
                b.collect(root, badrefs, hashes)

    def test_review_has_no_mapping_and_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'packet'
            b.write_packet(out, [('sqce11', 'source-id', 'question?', 'answer')], {'scope': 'test'})
            review = b.read_jsonl(out / 'review/items.jsonl')
            key = b.read_jsonl(out / 'key/mapping.jsonl')
            self.assertEqual(set(review[0]), {'item_id', 'question', 'response'})
            self.assertEqual(review[0]['item_id'], key[0]['item_id'])
            self.assertNotIn('sqce11', (out / 'review/items.jsonl').read_text())
            with self.assertRaises(FileExistsError):
                b.write_packet(out, [], {})
            manifest = json.loads((out / 'key/manifest.json').read_text())
            self.assertEqual(manifest['review_sha256'], hashlib.sha256((out / 'review/items.jsonl').read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()

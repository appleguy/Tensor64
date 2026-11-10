import json
import tempfile
import unittest
from pathlib import Path
from candidates import candidates


class CandidateTest(unittest.TestCase):
    def test_latest_role_and_dedup(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root) / 'shard1-w1/run/units/a/b'
            d.mkdir(parents=True)
            def row(i, role, question):
                return {'candidate_id': i, 'role': role, 'messages': [{'role': 'user', 'content': question}]}
            (d / 'drafts-v1.json').write_text(json.dumps({'candidates': [row('a', 'train', 'old'), row('b', 'train', 'same')]}))
            (d / 'drafts-v2.json').write_text(json.dumps({'candidates': [row('a', 'dev', 'old'), row('c', 'train', 'same')]}))
            self.assertEqual([x['candidate_id'] for x in candidates(root)], ['b'])


if __name__ == '__main__':
    unittest.main()

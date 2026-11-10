import tempfile
import unittest
from pathlib import Path
import numpy as np
from storage import commit, committed


class StorageTest(unittest.TestCase):
    def test_commit_resume_and_conflict(self):
        with tempfile.TemporaryDirectory() as root:
            row = {'candidate_id': 'a', 'answer_token_ids': [7]}
            top = [(list(range(32)), [-1.] * 32)]
            commit(root, 0, row, 'secret', top)
            self.assertEqual(list(committed(root)), ['a'])
            commit(root, 0, row, 'secret', top)
            with np.load(Path(root) / 'topk-0000.npz') as data:
                self.assertEqual(data['0_sampled'].tolist(), [7])
            with self.assertRaises(RuntimeError):
                commit(root, 0, row, 'different', top)

    def test_uncommitted_ignored(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / 'thinking-0000.jsonl').write_text('partial')
            self.assertEqual(committed(root), {})


if __name__ == '__main__':
    unittest.main()

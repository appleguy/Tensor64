"""Check the local tokenizer binding fails closed on changed inputs."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import run


class BindingTest(unittest.TestCase):
    def test_bound_id_and_digest_failures(self):
        eos = run.bound_eos()
        self.assertEqual(eos, 1)  # Expected ID from the pinned control map.
        with tempfile.TemporaryDirectory(prefix='t64-eos-binding-') as tmp:
            root = Path(tmp)
            target = root / 'experiments/g2b_tokenizer/p1_v1'
            target.mkdir(parents=True)
            source = run.ROOT / 'experiments/g2b_tokenizer/p1_v1'
            for name in ('id_map.json', 'tokenizer.json'):
                (target / name).write_bytes((source / name).read_bytes())
            with patch.object(run, 'ROOT', root):
                self.assertEqual(run.bound_eos(), eos)
                for name in ('id_map.json', 'tokenizer.json'):
                    path = target / name
                    original = path.read_bytes()
                    path.write_bytes(original + b' ')
                    with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                        run.bound_eos()
                    path.write_bytes(original)


if __name__ == '__main__':
    unittest.main()

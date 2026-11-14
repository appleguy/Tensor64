import hashlib
import tempfile
import unittest
from pathlib import Path
from check_fixtures import check


class CheckFixtures(unittest.TestCase):
    def test_pin_and_reject_missing_changed_and_link_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'build/g5l2'
            source = base / 'source/benchmarks/n64/e2e_decoder_v1'
            source.mkdir(parents=True)
            rom, c = base / 'x5v6_g5l2.z64', source / 'main.c'
            rom.write_bytes(b'rom')
            c.write_bytes(b'source')
            sha = lambda b: hashlib.sha256(b).hexdigest()
            lock = {'arms': {'B': {'build': 'build/g5l2', 'rom_sha256': sha(b'rom'),
                                   'compiled_source_sha256': {'main.c': sha(b'source')}}}}
            self.assertEqual(check(lock, root), [])
            c.write_bytes(b'changed')
            self.assertIn('sha256', check(lock, root)[0])
            c.unlink()
            self.assertTrue(check(lock, root))
            c.symlink_to(c)
            self.assertTrue(check(lock, root))


if __name__ == '__main__':
    unittest.main()

import hashlib
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import verify_copy as v

class VerifyCopyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        (self.root / 'original').mkdir()
        (self.root / 'original/a').write_bytes(b'original bytes')
        self.item = {'destination': 'original/a', 'sha256': hashlib.sha256(b'original bytes').hexdigest()}

    def test_real_zhash_and_corruption(self):
        self.assertEqual(v.verify(self.root, [self.item])['verified_files'], 1)
        (self.root / 'original/a').write_bytes(b'corrupt bytes')
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            v.verify(self.root, [self.item])

    def test_traversal_collision_and_symlink(self):
        for dest in ('../outside', 'original/../a', 'original//a', 'original/evil\nname'):
            with self.subTest(dest=dest), self.assertRaises(ValueError):
                v.verify(self.root, [dict(self.item, destination=dest)])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            v.verify(self.root, [self.item, self.item])
        (self.root / 'original/link').symlink_to(self.root / 'original/a')
        with self.assertRaisesRegex(ValueError, 'unsafe'):
            v.verify(self.root, [dict(self.item, destination='original/link')])

    def test_zhash_incomplete_or_timeout_never_passes(self):
        with patch.object(v.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '', '')):
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                v.verify(self.root, [self.item])
        with patch.object(v.subprocess, 'run', side_effect=subprocess.TimeoutExpired('zhash', 1)):
            with self.assertRaises(subprocess.TimeoutExpired):
                v.verify(self.root, [self.item], timeout=1)

if __name__ == '__main__':
    unittest.main()

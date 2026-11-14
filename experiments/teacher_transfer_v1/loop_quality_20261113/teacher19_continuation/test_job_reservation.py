from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import tempfile
import unittest
import job_reservation as r

class ReservationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        (self.root/'retired').mkdir()
        self.owner = self.root/'owner.py'; self.owner.write_bytes(b'owner bytes')

    def test_single_job_collision_and_preserved_retirement(self):
        rec = r.reserve(self.root,'abc12345',self.owner,10)
        self.assertEqual(rec['owner_sha256'], hashlib.sha256(b'owner bytes').hexdigest())
        self.assertEqual(rec['pid'], os.getpid())
        with self.assertRaises(FileExistsError):
            r.reserve(self.root,'xyz12345',self.owner,10)
        with self.assertRaises(ValueError):
            r.retire(self.root, dict(rec, token='wrong'))
        r.retire(self.root, rec)
        self.assertEqual(json.loads((self.root/'retired/abc12345/owner.lock/owner.json').read_text()), rec)
        with self.assertRaises(FileExistsError):
            r.reserve(self.root,'abc12345',self.owner,10)
        r.reserve(self.root,'xyz12345',self.owner,10)

    def test_simultaneous_claims_only_one_wins(self):
        def claim(i):
            try:
                r.reserve(self.root, 'claim%03d' % i, self.owner, 5)
                return True
            except FileExistsError:
                return False
        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(sum(pool.map(claim, range(8))), 1)

    def test_bad_inputs_and_symlinks_fail_before_claim(self):
        link = self.root/'ownerlink'; link.symlink_to(self.owner)
        for owner, ident, budget in ((link,'abc12345',5),(self.owner,'../bad',5),(self.owner,'abc12345',0),
                                    (self.owner,'abc12345',float('inf')),(self.owner,'abc12345',43201)):
            with self.subTest(ident=ident,budget=budget), self.assertRaises(ValueError):
                r.reserve(self.root,ident,owner,budget)
        self.assertFalse((self.root/'owner.lock').exists())

if __name__ == '__main__':
    unittest.main()

import json
import multiprocessing
import tempfile
import unittest
from pathlib import Path
from campaign_guard_unclean import Uncertain, read_journal
from offline_journal_unclean import append_record

def write_intent(path,n):
    append_record(path,'campaign',{'campaign':'campaign','event':'intent','name':str(n),'deadline':10})

class Tests(unittest.TestCase):
    def test_roundtrip_and_rejected_append_preserves_original(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'journal'
            write_intent(path,1)
            before=path.read_bytes()
            with self.assertRaises(Uncertain): write_intent(path,1)
            self.assertEqual(before,path.read_bytes())
            self.assertEqual(read_journal(path,'campaign')['1']['deadline'],10)
    def test_corrupt_prior_file_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'journal'; path.write_text('{broken\n')
            with self.assertRaises(Uncertain): write_intent(path,1)
            self.assertEqual(path.read_text(),'{broken\n')
    def test_concurrent_writers_do_not_lose_intents(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'journal'
            ps=[multiprocessing.Process(target=write_intent,args=(path,n)) for n in range(8)]
            for p in ps: p.start()
            for p in ps: p.join(10); self.assertEqual(p.exitcode,0)
            self.assertEqual(len(read_journal(path,'campaign')),8)
if __name__=='__main__': unittest.main()

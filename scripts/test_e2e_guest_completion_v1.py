"""Pipe-level completion gates: startup and failed saves never authorize capture."""
import io
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_e2e_decoder_v1_physical import wait_for_guest_save

class GuestCompletion(unittest.TestCase):
    def listen(self,source):
        p=subprocess.Popen([sys.executable,'-u','-c',source],stdout=subprocess.PIPE)
        try:
            log=io.StringIO()
            row,cancelled=wait_for_guest_save(p,2,None,log,emit=lambda *a,**k:None)
            self.assertFalse(cancelled)
            return row,log.getvalue()
        finally:
            if p.poll() is None:p.terminate()
            p.communicate(timeout=2)

    def test_run_is_not_completion(self):
        row,log=self.listen("print('T64BENCH,SAVE_DMA_COMPLETE,RUN,seq=1')")
        self.assertIsNone(row);self.assertIn('RUN',log)

    def test_incomplete_is_not_completion(self):
        row,_=self.listen("print('T64BENCH,SAVE_DMA_COMPLETE,INCOMPLETE_TRUNCATED,seq=2')")
        self.assertIsNone(row)

    def test_waits_through_startup_for_done(self):
        done='T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=2'
        row,log=self.listen("print('T64BENCH,SAVE_DMA_COMPLETE,RUN,seq=1');print('SOL5,p=0,prefill=16/127');print("+repr(done)+")")
        self.assertEqual(row,done);self.assertIn('prefill=16',log)

    def test_fragmented_done_line(self):
        done='T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=23'
        row,_=self.listen("import sys,time;sys.stdout.write('T64BENCH,SAVE_DMA_COMPLETE,DO');sys.stdout.flush();time.sleep(.02);print('NE,seq=23')")
        self.assertEqual(row,done)

    def test_malformed_or_quoted_done_is_not_completion(self):
        row,_=self.listen("print('T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=0');print('warning: T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=2')")
        self.assertIsNone(row)

if __name__=='__main__':unittest.main()

"""Host-only passive-listener boundary tests; never connect to SC64."""
from __future__ import annotations
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('resident_rsp_runner',
    ROOT/'scripts/run_resident_rsp_block_v2_physical.py')
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

class PassiveGuestWait(unittest.TestCase):
    def child(self,code):
        proc=subprocess.Popen([sys.executable,'-u','-c',code],stdout=subprocess.PIPE)
        self.addCleanup(self.close_child,proc)
        return proc

    @staticmethod
    def close_child(proc):
        if proc.poll() is None:proc.terminate()
        proc.wait(timeout=2)
        proc.stdout.close()

    def wait(self,proc,timeout=2,cancel=None):
        log=io.StringIO()
        result=runner.wait_for_guest_save(proc,timeout,cancel,log,
            emit=lambda *args,**kwargs:None)
        return result,log.getvalue()

    def test_burst_with_multiple_lines_reaches_terminal(self):
        proc=self.child("import os,time; os.write(1,b'[Debug]: Started\\nprogress\\nT64BENCH,SAVE_DMA_COMPLETE,DONE\\n'); time.sleep(5)")
        (terminal,cancelled),log=self.wait(proc)
        self.assertEqual(terminal,'T64BENCH,SAVE_DMA_COMPLETE,DONE')
        self.assertFalse(cancelled)
        self.assertIn('progress\n',log)

    def test_split_terminal_line(self):
        proc=self.child("import os,time; os.write(1,b'T64BENCH,SAVE_DMA_'); time.sleep(.02); os.write(1,b'COMPLETE,FAILED\\n')")
        (terminal,cancelled),_=self.wait(proc)
        self.assertEqual(terminal,'T64BENCH,SAVE_DMA_COMPLETE,FAILED')
        self.assertFalse(cancelled)

    def test_eof_with_partial_marker_does_not_authorize_capture(self):
        proc=self.child("import os; os.write(1,b'T64BENCH,SAVE_DMA_COMPLETE,')")
        (terminal,cancelled),log=self.wait(proc)
        self.assertIsNone(terminal)
        self.assertFalse(cancelled)
        self.assertEqual(log,'T64BENCH,SAVE_DMA_COMPLETE,')

    def test_cancel_does_not_wait_or_claim_completion(self):
        with tempfile.TemporaryDirectory() as d:
            cancel=Path(d)/'cancel';cancel.touch()
            proc=self.child('import time; time.sleep(5)')
            (terminal,cancelled),_=self.wait(proc,cancel=cancel)
            self.assertIsNone(terminal)
            self.assertTrue(cancelled)

if __name__=='__main__':unittest.main()

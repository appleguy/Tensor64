import hashlib, importlib.util, pathlib, tempfile, types, unittest
from unittest.mock import patch
s=importlib.util.spec_from_file_location('control',pathlib.Path(__file__).with_name('queue_control.py')); c=importlib.util.module_from_spec(s); s.loader.exec_module(c)
class Tests(unittest.TestCase):
 def setUp(self):
    self.tmp=tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp'); t=pathlib.Path(self.tmp.name)
    c.ITEMS=('sqce18','sqmix18'); c.R=t/'root'; c.Q=c.R/'seeds/quality-queue-15-18'; c.D=t/'dest'; c.SCRIPT=c.D/'rescue-v2.py'; c.SCRIPT_SHA=hashlib.sha256(b'script').hexdigest()
    def put(p,b): p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(b)
    self.put=put; put(c.SCRIPT,b'script')
    for n in (0,1): put(c.Q/f'gpu{n}.pid',b'123'); put(c.Q/f'gpu{n}.status',b'RUNNING')
    for i in c.ITEMS:
     for p in (c.R/('out-'+i)/'final.pt',c.R/('out-'+i)/'final.sha',c.R/('exp-'+i)/'manifest.json',c.R/'seeds'/('panel-'+i+'t75')/'summary.json'): put(p,b'x')
    self.ps=patch.object(c.subprocess,'run',return_value=types.SimpleNamespace(returncode=0,stdout='worker.sh'))
    self.launch=patch.object(c.subprocess,'Popen',return_value=types.SimpleNamespace(pid=1357)); self.alive=patch.object(c,'live',return_value=True)
    self.loader=patch.object(c,'load_verifier',return_value=types.SimpleNamespace()); self.loader.start()
    self.ps.start(); self.p=self.launch.start(); self.alive.start()
 def tearDown(self): self.loader.stop(); self.alive.stop(); self.launch.stop(); self.ps.stop(); self.tmp.cleanup()
 def test_check_has_no_side_effect(self):
    x=c.tick(False); self.assertEqual(x['items']['sqce18'],'READY'); self.assertFalse(self.p.called)
 def test_serializes_and_polls_handle(self):
    x=c.tick(True); self.assertEqual(x['items']['sqce18'],'COPYING'); self.assertEqual(x['items']['sqmix18'],'READY')
    y=c.tick(True); self.assertEqual(y['items']['sqce18'],'COPYING'); self.assertEqual(self.p.call_count,1)
 def test_failed_worker_is_reported_and_not_retried(self):
    c.tick(True); self.put(c.D/'job-sqce18/attempt-1/exit',b'1'); y=c.tick(True)
    self.assertIn('rc=1',y['failures']['sqce18']); self.assertEqual(y['items']['sqce18'],'COPYING'); self.assertEqual(y['items']['sqmix18'],'READY')
 def test_invalid_receipt_does_not_block_other_item(self):
    self.put(c.D/'sqce18-123/receipt.json',b'{}')
    with patch.object(c,'load_verifier',return_value=types.SimpleNamespace(verify_receipt=lambda _: (_ for _ in ()).throw(ValueError('corrupt')))):
     result=c.tick(True)
    self.assertTrue(result['items']['sqce18'].startswith('FAILED invalid receipt')); self.assertEqual(result['items']['sqmix18'],'COPYING')
 def test_script_pin_fails(self):
    self.loader.stop(); self.put(c.SCRIPT,b'tampered')
    with self.assertRaisesRegex(ValueError,'pin mismatch'): c.tick(True)

if __name__=='__main__': unittest.main()

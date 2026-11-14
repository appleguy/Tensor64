import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).with_name('teacher19.sh').read_text()
class AdmissionTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
  root=pathlib.Path(self.tmp.name); self.t=root/'T'; self.q=self.t/'seeds/quality-queue-19'; self.q.mkdir(parents=True)
  data=root/'input'; data.write_text('reviewed')
  self.man=self.q/'teacher19.manifest'; self.man.write_text(hashlib.sha256(data.read_bytes()).hexdigest()+'  '+str(data)+'\n')
  text=SCRIPT.replace('/srv/wrx-windows/T/Tensor64/b-vi34-sqresume',str(self.t))
  text=re.sub(r'EXPECTED_MANIFEST=[0-9a-f]{64}', 'EXPECTED_MANIFEST='+hashlib.sha256(self.man.read_bytes()).hexdigest(),text)
  norm=''.join(x for x in text.splitlines(keepends=True) if not x.startswith('EXPECTED_SELF=')); text=re.sub(r'EXPECTED_SELF=[0-9a-f]{64}', 'EXPECTED_SELF='+hashlib.sha256(norm.encode()).hexdigest(),text)
  self.script=root/'teacher19.sh'; self.script.write_text(text)
  self.bin=root/'bin'; self.bin.mkdir()
  (self.bin/'df').write_text('#!/bin/sh\nprintf "head\\nfs 1 2 50000000 0 /\\n"\n'); (self.bin/'df').chmod(0o755)
  (self.bin/'nvidia-smi').write_text('#!/bin/sh\n[ "$SMI" = fail ] && exit 9\ncase "$*" in *--query-gpu=uuid*) echo GPU-abcd-1234;; *) [ "$SMI" = occupied ] && echo GPU-abcd-1234;; esac\nexit 0\n'); (self.bin/'nvidia-smi').chmod(0o755)
  for a in ('sqce','sqmix'):
   for s in range(15,19):
    (self.t/f'seeds/{a}{s}.loopdone').touch(); d=self.t/f'seeds/loop-{a}{s}'; d.mkdir(); (d/'summary.json').write_text('{}'); (d/'generations.jsonl').write_text('{}\n'*400)
 def runjob(self,gpu='0',state='fail'):
  env=dict(os.environ,PATH=str(self.bin)+os.pathsep+os.environ['PATH'],SMI=state)
  return subprocess.run(['bash',str(self.script),gpu,'sqqwen','--lease-confirmed'],env=env,capture_output=True,text=True)
 def test_invalid_gpu(self): self.assertEqual(self.runjob('2').returncode,2)
 def test_manifest_drift(self):
  self.man.write_text('tampered'); self.assertIn('manifest-drift',self.runjob().stderr)
 def test_partial_prior(self):
  (self.t/'seeds/loop-sqce16/generations.jsonl').write_text('{}\n'); self.assertIn('incomplete',self.runjob().stderr)
 def test_gpu_failure_fails_closed(self):
  r=self.runjob(); self.assertIn('gpu-query-failed',r.stderr); self.assertEqual(list((self.q/'attempts').glob('*/status'))[0].read_text(),'ERROR rc=1\n')
 def test_occupied(self): self.assertIn('gpu-occupied',self.runjob(state='occupied').stderr)
 def test_gpu_lock(self):
  (self.q/'gpu0.lock').mkdir(); self.assertIn('gpu-claim-exists',self.runjob().stderr)
if __name__=='__main__': unittest.main()

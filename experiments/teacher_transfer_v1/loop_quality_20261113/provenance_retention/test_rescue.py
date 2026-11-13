import hashlib, importlib.util, json, pathlib, tempfile, unittest
from unittest.mock import patch

def load(name):
    s=importlib.util.spec_from_file_location(name,pathlib.Path(__file__).with_name(name+'.py')); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
r=load('rescue')
class Tests(unittest.TestCase):
 def setUp(self):
    self.tmp=tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp'); t=pathlib.Path(self.tmp.name)
    r.ROOT=t/'root'; r.DEST=t/'preserved'; r.E=t/'e'; r.TOK=t/'tok'; r.FLOOR=0
    def put(p,b): p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(b)
    self.put=put; self.ck=r.ROOT/'out-sqce18/final.pt'; put(self.ck,b'complete')
    self.h=hashlib.sha256(b'complete').hexdigest(); put(self.ck.with_name('final.sha'),(self.h+'\n').encode())
    put(r.TOK/'tokenizer.json',b'token'); put(r.TOK/'architecture.json',b'arch')
    dig=lambda b:hashlib.sha256(b).hexdigest()
    m={'schema':'t64-g3-export-v1','checkpoint_sha256':self.h,'tokenizer_sha256':dig(b'token'),'architecture_sha256':dig(b'arch'),'files':{'w':{'bytes':1,'sha256':dig(b'w')}}}
    put(r.ROOT/'exp-sqce18/manifest.json',json.dumps(m).encode()); put(r.ROOT/'exp-sqce18/w',b'w')
    put(r.ROOT/'seeds/panel-sqce18t75/summary.json',b'{}')
    for p in ['seeds/quality-queue-15-18/runitem.sh','seeds/quality-queue-15-18/worker.sh']: put(r.ROOT/p,b'script')
    put(r.ROOT/'out-sqce18/sft_log.jsonl',b'{"meta":{"seed":18}}\n')
    for p in ['code/experiments/g2b_sft_design/sft_open.py','code/experiments/g2b_sft_design/export_g3_checkpoint.py','sq-ce.jsonl','s4_replay3k.jsonl']: put(r.E/p,b'data')
    r.DEST.mkdir()
 def tearDown(self): self.tmp.cleanup()
 def test_ready_preserves_and_idempotent(self):
    self.assertTrue(r.rescue('sqce18').startswith('PRESERVED ')); self.assertTrue(r.rescue('sqce18').startswith('ALREADY '))
 def test_requires_panel_and_manifest_binding(self):
    (r.ROOT/'seeds/panel-sqce18t75/summary.json').unlink(); self.assertEqual(r.rescue('sqce18'),'NOT_READY sqce18')
    self.put(r.ROOT/'seeds/panel-sqce18t75/summary.json',b'{}'); self.put(self.ck.with_name('final.sha'),b'0'*64)
    with self.assertRaisesRegex(ValueError,'manifest binding'): r.rescue('sqce18')
 def test_checksum_failure_no_receipt(self):
    self.put(self.ck,b'corrupted')
    with self.assertRaisesRegex(ValueError,'checkpoint digest mismatch'): r.rescue('sqce18')
    self.assertFalse(list(r.DEST.glob('*/receipt.json')))
 def test_floor_fails_closed(self):
    with patch.object(r.shutil,'disk_usage',return_value=type('S',(),{'free':0})()):
     with self.assertRaisesRegex(ValueError,'space floor'): r.rescue('sqce18')
 def test_partial_copy_resume_and_tampered_receipt_rejected(self):
    d=r.DEST/('sqce18-'+self.h[:12]); self.put(d/'final.pt',b'comp')
    self.assertTrue(r.rescue('sqce18').startswith('PRESERVED '))
    m=d/'export/manifest.json'; original=m.read_bytes(); self.put(m,bytes([original[0]^1])+original[1:])
    with self.assertRaisesRegex(ValueError,'receipt digest mismatch export/manifest.json'): r.rescue('sqce18')
 def test_existing_conflict_rejected(self):
    d=r.DEST/('sqce18-'+self.h[:12]); self.put(d/'final.pt',b'other')
    with self.assertRaisesRegex(ValueError,'destination conflict'): r.rescue('sqce18')

if __name__=='__main__': unittest.main()

import importlib.util, json, os, sys, tempfile, types, unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('audit', Path(__file__).with_name('audit.py'))
audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)
class Tokenizer:
    @classmethod
    def from_file(cls, _): return cls()
    def encode(self, text): return types.SimpleNamespace(ids=text.split())

class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp'); self.root=Path(self.temp.name)
        self.tok=self.root/'tokenizer.json'; self.tok.write_text('{}')
        a={'record_id':'a','turns':[['user','question'],['assistant','review']]}
        req={'id':'a','question':'question','reviewed_answer':'review','messages':[{'role':'system','content':'source'},{'role':'user','content':'question'}]}
        def train(text): return {'record_id':'a','turns':[['user','question'],['assistant',text]]}
        self.files={'admitted.jsonl':[a], 'seqkd_inputs.jsonl':[req], 'seqkd-qwen.jsonl':[{'id':'a','answer':'q','finish':'stop','n_tokens':1}], 'seqkd-nemo.jsonl':[{'id':'a','answer':'n','finish':'stop','n_tokens':1}], 'sq-qwen.jsonl':[train('q')], 'sq-nemo.jsonl':[train('n')], 'sq-ce.jsonl':[a], 's4_replay3k.jsonl':[{'record_id':'b'}]}
        self.write()
        self.patcher=patch.dict(sys.modules, {'tokenizers':types.SimpleNamespace(Tokenizer=Tokenizer)}); self.patcher.start()
    def tearDown(self): self.patcher.stop(); self.temp.cleanup()
    def write(self):
        for name, rs in self.files.items(): (self.root/name).write_text(''.join(json.dumps(r)+'\n' for r in rs))
    def run_audit(self): return audit.audit(self.root,self.tok)
    def test_join(self): self.assertEqual(self.run_audit()['common_valid'],1)
    def test_duplicate_rejected(self):
        self.files['seqkd-qwen.jsonl'] *= 2; self.write()
        with self.assertRaisesRegex(ValueError,'duplicate'): self.run_audit()
    def test_wrong_target_rejected(self):
        self.files['sq-nemo.jsonl'][0]['turns'][-1][1]='wrong'; self.write()
        with self.assertRaisesRegex(ValueError,'content mismatch'): self.run_audit()
    def test_missing_response_rejected(self):
        self.files['seqkd-qwen.jsonl']=[]; self.write()
        with self.assertRaisesRegex(ValueError,'coverage mismatch'): self.run_audit()
    def test_mix_requires_exact_source_record(self):
        p=self.root/'mix.jsonl'; p.write_text(json.dumps(self.files['sq-qwen.jsonl'][0])+'\n')
        self.assertEqual(audit.audit(self.root,self.tok,p)['mix']['full_record_matches'], {'qwen':1})
        p.write_text(json.dumps({'record_id':'a','turns':[['user','question'],['assistant','other']]})+'\n')
        with self.assertRaisesRegex(ValueError,'mix target/source mismatch'): audit.audit(self.root,self.tok,p)
    def test_filter_and_replay_overlap_rejected(self):
        self.files['seqkd-qwen.jsonl'][0]['finish']='length'; self.write()
        with self.assertRaisesRegex(ValueError,'filter mismatch'): self.run_audit()
        self.files['seqkd-qwen.jsonl'][0]['finish']='stop'; self.files['s4_replay3k.jsonl'][0]['record_id']='a'; self.write()
        with self.assertRaisesRegex(ValueError,'overlap'): self.run_audit()

class InventoryTests(unittest.TestCase):
    def test_missing_and_wrong_bytes_fail(self):
        spec=importlib.util.spec_from_file_location('verify_inventory',Path(__file__).with_name('verify_inventory.py'))
        v=importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
        with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as t:
            root=Path(t); inv={'files':{'x':{'bytes':1,'sha256':'0'*64}}}
            with self.assertRaisesRegex(ValueError,'file set mismatch'): v.verify(root,inv)
            (root/'x').write_text('a')
            with self.assertRaisesRegex(ValueError,'inventory mismatch'): v.verify(root,inv)

if __name__=='__main__': unittest.main()

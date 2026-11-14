import hashlib, importlib.util, json, random, tempfile, unittest
from pathlib import Path
p=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('audit',p/'audit.py'); a=importlib.util.module_from_spec(spec); spec.loader.exec_module(a)
source=p.parents[2]/'g2b_sft_design'  # replaced below with repository-relative discovery
source=next(parent for parent in p.parents if (parent/'experiments/g2b_sft_design/sft_open.py').is_file())/'experiments/g2b_sft_design'
class Encoding:
    def __init__(self, ids): self.ids=ids
class FakeTokenizer:
    def encode(self,text,add_special_tokens=False): return Encoding([20+ord(c)%30 for c in text])
class Tests(unittest.TestCase):
    def setUp(self):
        self.env={'__builtins__':__builtins__,'hashlib':hashlib,'PAD':3,'IGNORE':-100,'BOS':0,'EOS':1,'EOT':2,'SYSTEM':4,'USER':5,'ASSISTANT':6}
        a.extract(source/'templates.py',('text_ids','chat'),self.env)
        a.extract(source/'sft_open.py',('sha16','split','batches'),self.env)
    def test_mask_and_window(self):
        x,y=self.env['chat'](FakeTokenizer(),[('user','ab'),('assistant','cd'),('user','e'),('assistant','f')],256)
        self.assertEqual(len(x),len(y)); self.assertEqual([z for z in y if z!=-100],[29,30,32,1])
        with self.assertRaises(ValueError): self.env['chat'](FakeTokenizer(),[('user','abc'),('assistant','d')],2)
        with self.assertRaises(ValueError): self.env['chat'](FakeTokenizer(),[('assistant','d')],256)
    def test_groups_and_drop_tail(self):
        ws=[{'id':str(i),'group':str(i//2)} for i in range(100)]
        train,val=self.env['split'](ws,.05)
        self.assertFalse({w['group'] for w in train}&{w['group'] for w in val})
        batches=list(self.env['batches'](ws,32,random.Random(15))); self.assertEqual([len(b) for b in batches],[32]*3)
        self.assertEqual(len({w['id'] for b in batches for w in b}),96)
    def test_classification_and_order(self):
        row={'record_id':'x','turns':[1]}; alt={'ce':{},'qwen':{'x':row},'nemo':{'x':row}}
        self.assertEqual(a.classify(row,alt),'qwen+nemo')
        with self.assertRaises(ValueError): a.classify({'record_id':'bad'},alt)
        self.assertNotEqual(a.order_hash([{'id':'a'},{'id':'b'}]),a.order_hash([{'id':'b'},{'id':'a'}]))
    def test_duplicate_and_wrong_pin(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'sq-ce.jsonl'; path.write_text('{"record_id":"x"}\n'*2)
            with self.assertRaisesRegex(ValueError,'wrong pin'): a.read(path)
            old=a.PINS[path.name]; a.PINS[path.name]=a.digest(path)
            try:
                with self.assertRaisesRegex(ValueError,'duplicate'): a.read(path)
            finally: a.PINS[path.name]=old
    def test_receipt_arithmetic(self):
        r=json.loads((p/'receipt.json').read_text())
        for arm in r['arms'].values():
            for seed in arm['seeds'].values():
                self.assertEqual(seed['presented']['records']+seed['omitted']['records'],arm['nominal']['records'])
                self.assertEqual(seed['presented']['labels']+seed['omitted']['labels'],arm['nominal']['labels'])
                self.assertEqual(seed['omitted']['records'],14)
if __name__=='__main__': unittest.main()

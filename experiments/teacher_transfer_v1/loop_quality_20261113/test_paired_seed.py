import json
import tempfile
import unittest
from pathlib import Path
import paired_seed as p

class PairedTests(unittest.TestCase):
 def test_matching_and_incomplete(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp)
   rows=[{'kind':'evalq' if i < 95 else 'trainq','prompt':str(i),'max_4gram':3,'stop':'eos'} for i in range(400)]
   for arm in ('sqce','sqmix'):
    for seed in (11,12):
     path=root/f'loop-{arm}{seed}'/'generations.jsonl'; path.parent.mkdir(); path.write_text(''.join(json.dumps(x)+'\n' for x in rows))
   data,_=p.load(root,('sqce','sqmix'),(11,12))
   out=p.analyze(data,('sqce','sqmix'),(11,12),100)
   self.assertEqual(out['evalq']['metrics']['loop']['rates_percent']['sqce'],[100,100])
   self.assertEqual(out['evalq']['metrics']['eos']['comparisons']['sqmix-sqce']['verdict'],'EQUIVALENT')
   path.write_text(''.join(json.dumps(x)+'\n' for x in rows[:-1]))
   with self.assertRaises(ValueError): p.load(root,('sqce','sqmix'),(11,12))
   rows[-1]['prompt']='different'; path.write_text(''.join(json.dumps(x)+'\n' for x in rows))
   with self.assertRaises(ValueError): p.load(root,('sqce','sqmix'),(11,12))
   path.unlink()
   with self.assertRaises(FileNotFoundError): p.load(root,('sqce','sqmix'),(11,12))
if __name__ == '__main__': unittest.main()

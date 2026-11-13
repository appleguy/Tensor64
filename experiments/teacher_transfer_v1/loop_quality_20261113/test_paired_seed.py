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

class ThresholdTests(unittest.TestCase):
 def test_loop_threshold_and_direction(self):
  keys=[('evalq',str(i)) for i in range(95)]+[('trainq',str(i)) for i in range(305)]
  data={}
  for s in (1,2,3,4):
   data['sqce',s]={k:{'max_4gram':2,'stop':'length'} for k in keys}
   data['sqmix',s]={k:{'max_4gram':3,'stop':'eos'} for k in keys}
  out=p.analyze(data,('sqce','sqmix'),(1,2,3,4),100)
  for metric in ('loop','eos'):
   c=out['evalq']['metrics'][metric]['comparisons']['sqmix-sqce']
   self.assertEqual(c['verdict'],'B_HIGHER')
   self.assertEqual(c['ci95_pp'],[100,100])
 def test_duplicate_prompts_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp); path=root/'loop-sqce11'/'generations.jsonl'; path.parent.mkdir()
   row={'kind':'evalq','prompt':'same','max_4gram':2,'stop':'length'}
   path.write_text((json.dumps(row)+'\n')*400)
   with self.assertRaisesRegex(ValueError,'unique'): p.load(root,('sqce','sqmix'),(11,12))

class BoundaryTests(unittest.TestCase):
 def test_strict_equivalence_and_failed_superiority(self):
  self.assertEqual(p.verdict_for(-.05,.04), "UNRESOLVED")
  self.assertEqual(p.verdict_for(-.04,.05), "UNRESOLVED")
  self.assertEqual(p.verdict_for(-.049,.049), "EQUIVALENT")
  self.assertEqual(p.verdict_for(-.08,.01), "UNRESOLVED")

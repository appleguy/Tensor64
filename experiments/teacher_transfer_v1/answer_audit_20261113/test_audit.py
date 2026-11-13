import copy, unittest
from audit import score

def good():
 return {'reference_provenance':'independent_human','reference_source_sha256':'x','exposure_source_sha256':'y','references':[{'id':'q','reference':'a b'}],'exposed_ids':['z'],'arms':['ce','mix'],'seeds':[11,12], 'runs':[{'arm':a,'seed':s,'checkpoint_sha256':'x','source_sha256':'y','generation_settings':{'sampler':'greedy'},'outputs':[{'id':'q','answer':'a b'}]} for a in ['ce','mix'] for s in [11,12]]}
class Test(unittest.TestCase):
 def test_good(self): self.assertEqual(score(good())['difference'],0)
 def test_bad(self):
  for change in ['duplicate','mismatch','reference','exposed','missing_run','settings']:
   d=good()
   if change=='duplicate': d['runs'][0]['outputs'].append(copy.deepcopy(d['runs'][0]['outputs'][0]))
   if change=='mismatch': d['runs'][0]['outputs'][0]['id']='wrong'
   if change=='reference': d['references'][0]['reference']=''
   if change=='exposed': d['exposed_ids'].append('q')
   if change=='missing_run': d['runs'].pop()
   if change=='settings': d['runs'][0]['generation_settings']['sampler']='t75'
   with self.subTest(change=change), self.assertRaises(ValueError): score(d)
if __name__=='__main__': unittest.main()

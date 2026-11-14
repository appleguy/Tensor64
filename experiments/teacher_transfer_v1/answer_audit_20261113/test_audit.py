import copy, unittest
from audit import score

def good():
 d='a'*64
 return {'reference_provenance':'independent_human','reference_source_sha256':d,'exposure_source_sha256':d,'references':[{'id':'q','reference':'a b'}],'exposed_ids':['z'],'arms':['ce','mix'],'seeds':[11,12], 'runs':[{'arm':a,'seed':s,'checkpoint_sha256':format(i+1,'064x'),'source_sha256':d,'base_checkpoint_sha256':d,'architecture_sha256':d,'tokenizer_sha256':d,'generation_settings':{'sampler':'greedy','context_tokens':256,'max_new_tokens':128,'prompt_template_sha256':d,'decode_impl_sha256':d},'outputs':[{'id':'q','answer':'a b'}]} for i,(a,s) in enumerate((a,s) for a in ['ce','mix'] for s in [11,12])]}
class Test(unittest.TestCase):
 def test_good(self):
  result=score(good());self.assertEqual(result['difference'],0);self.assertIn('Very weak',result['uncertainty_note'])
 def test_bad(self):
  for change in ['duplicate','mismatch','reference','exposed','missing_run','settings','bad_digest','bad_checkpoint','different_base','empty_settings','not_human']:
   d=good()
   if change=='duplicate': d['runs'][0]['outputs'].append(copy.deepcopy(d['runs'][0]['outputs'][0]))
   if change=='mismatch': d['runs'][0]['outputs'][0]['id']='wrong'
   if change=='reference': d['references'][0]['reference']=''
   if change=='exposed': d['exposed_ids'].append('q')
   if change=='missing_run': d['runs'].pop()
   if change=='settings': d['runs'][0]['generation_settings']['sampler']='t75'
   if change=='bad_digest': d['reference_source_sha256']='x'
   if change=='bad_checkpoint': d['runs'][0]['checkpoint_sha256']=d['runs'][1]['checkpoint_sha256']
   if change=='different_base': d['runs'][0]['base_checkpoint_sha256']='b'*64
   if change=='empty_settings': d['runs'][0]['generation_settings']={}
   if change=='not_human': d['reference_provenance']='model'
   with self.subTest(change=change), self.assertRaises(ValueError): score(d)
if __name__=='__main__': unittest.main()

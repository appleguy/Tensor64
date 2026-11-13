import hashlib, json, tempfile, unittest
from pathlib import Path
import freeze_candidate as fc
from lineage import check_seal, legacy_f1, select
class TestLineage(unittest.TestCase):
 def test_seal(self):
  d={'answer':'sealed'}; d['candidate_sha256']=hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest();check_seal(d,'candidate_sha256');d['answer']='changed'
  with self.assertRaises(ValueError): check_seal(d,'candidate_sha256')
 def test_legacy(self):
  self.assertAlmostEqual(legacy_f1("Can't!",'can t'),0);self.assertEqual(legacy_f1('',''),0)
 def test_selection_duplicate(self):
  row={'record_id':'same','turns':[['user','x']]}
  with self.assertRaises(ValueError): select([row,row])
 def test_freeze(self):
  with tempfile.TemporaryDirectory() as temp:
   p=Path(temp); rows=[{'id':str(i),'kind':'qa','split':'dev','source_family':'sciq','provenance':'human','prompt':f'q{i}','reference':'r'} for i in range(285)]
   rows.append({'id':'locked','kind':'qa','split':'lockbox','prompt':'secret'})
   (p/'panel').write_text(''.join(json.dumps(r)+'\n' for r in rows)); (p/'admitted').write_text(json.dumps({'turns':[['user','different']]})+'\n');(p/'baseline').write_text(json.dumps({'prompt':'different'})+'\n'); old=fc.PIN; fc.PIN=hashlib.sha256((p/'panel').read_bytes()).hexdigest()
   try:
    refs,payload,meta=fc.freeze(p/'panel',p/'admitted',p/'baseline'); self.assertEqual(len(refs),285);self.assertNotIn('locked',{r['id'] for r in payload}); self.assertEqual(meta['exact_prompt_overlaps']['admitted'],0)
    (p/'admitted').write_text(json.dumps({'turns':[['user','q1']]})+'\n')
    with self.assertRaises(ValueError):fc.freeze(p/'panel',p/'admitted',p/'baseline')
    (p/'panel').write_text('corrupt')
    with self.assertRaises(ValueError):fc.freeze(p/'panel',p/'admitted',p/'baseline')
   finally:fc.PIN=old
if __name__=='__main__': unittest.main()

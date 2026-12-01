"""CPU-only synthetic receipt/guard tests; no CUDA, host admission or lease."""
import importlib.util,json,unittest
from pathlib import Path
p=Path(__file__).with_name('UNCLEAN_j4_eval_supervisor_candidate_v1.py')
s=importlib.util.spec_from_file_location('j4eval',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
plan=json.loads(Path(__file__).with_name('j4_eval_argv_candidate_0324.json').read_text())
class Tests(unittest.TestCase):
 def test_four_bpb_receipts(self):
  for job in (j for j in plan['jobs'] if j['name'].endswith('BPB')):
   a=job['argv'];get=lambda x:a[a.index(x)+1]
   r={'label':'UNCLEAN','arm':get('--arm'),'checkpoint_sha256':get('--checkpoint-sha'),'tokenizer_sha256':get('--tokenizer-sha'),'panel_manifest_sha256':'fd57fbbaea35d61a927b71a006fa70e1cf302e16fab23455d1f461f6f24d0881','documents':[{}]*499,'bytes':2588362}
   m.validate_output(job,r)
   for field,value in [('arm','8K'),('bytes',2588361),('checkpoint_sha256','bad'),('panel_manifest_sha256','bad')]:
    bad=dict(r);bad[field]=value
    with self.assertRaises(ValueError):m.validate_output(job,bad)
 def test_four_generation_receipts(self):
  for job in (j for j in plan['jobs'] if j['name'].endswith('GEN')):
   a=job['argv'];get=lambda x:a[a.index(x)+1]
   r={'label':'UNCLEAN','arm':get('--arm'),'checkpoint_sha256':get('--checkpoint-sha'),'tokenizer_sha256':get('--tokenizer-sha'),'prompt_rubric_sha256':get('--prompts-sha'),'results':[{}]*40,'max_new_tokens':128,'temperature':0.7}
   m.validate_output(job,r)
   for field,value in [('results',[{}]*39),('max_new_tokens',127),('prompt_rubric_sha256','bad'),('temperature',0.8)]:
    bad=dict(r);bad[field]=value
    with self.assertRaises(ValueError):m.validate_output(job,bad)
 def test_plan_rejects_reordering(self):
  bad=dict(plan);bad['jobs']=plan['jobs'][::-1]
  with self.assertRaises(ValueError):m.validate_manifest(bad)
 def test_plan_rejects_wrong_gpu(self):
  bad=dict(plan);bad['gpu_uuid']='wrong'
  with self.assertRaises(ValueError):m.validate_manifest(bad)
if __name__=='__main__':unittest.main()

class ControlTests(unittest.TestCase):
 def trial(self,mode):
  import datetime as dt,tempfile,types,sys
  from unittest.mock import patch
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);m.ROOT=root/'eval';m.GATE=root/'gate';m.GUARD=root/'guard.py';m.MANIFEST=root/'manifest.json';m.PINS={}
   jobs=[]
   for i in range(8):jobs.append({'name':str(i),'argv':['python','--out',str(m.ROOT/(str(i)+'.json'))]})
   m.MANIFEST.write_text(json.dumps({'jobs':jobs})); prior=root/'prior.json';prior.write_text(json.dumps({'exit_code':0,'final_exists':True,'lease_release_sha256':'ok'}));calls=[]
   class Seq:
    def __init__(self,s):pass
    def admission(self):
     calls.append('admission')
     if mode=='held':raise RuntimeError('held')
     return {}
    def lease_update(self,old,new,note):calls.append('acquire' if old=='free' else 'release');return 'ok'
    def admission_recheck_gpu(self):
     if mode=='recheck':raise RuntimeError('changed')
    def compute_users(self):return []
   fake=types.ModuleType('gpu_sequence_supervisor_v11_gpu1_cofit_sco301');fake.Seq=Seq;fake.now=lambda:dt.datetime.now(dt.timezone.utc);fake.EVENT_RECORD_EXCLUSIONS=[];fake.EVENT_EXCLUSION_AUTHORITY='test';fake.smi=lambda *a:('GPU-X,123,C:\\evil.exe' if mode=='other' else '')
   guard=types.ModuleType('j4_release_guard_v1');guard.blockers=lambda rows,uuid,pids:rows if mode=='other' else []
   class Child:
    pid=42
    returncode=1 if mode=='fail' else 0
    def poll(self):return self.returncode
   def launch(argv,**kwargs):
    calls.append('launch');Path(argv[-1]).write_text('{}');return Child()
   def path(v):return prior if str(v).endswith('SUPERVISOR_KD1997_V1\\UNCLEAN_EXIT.json') else Path(v)
   with patch.object(m,'Path',side_effect=path),patch.object(m,'sha',return_value='a'*64),patch.object(m,'validate_manifest'),patch.object(m,'validate_output'),patch.object(m.subprocess,'check_output',return_value='60000000'),patch.object(m.subprocess,'Popen',side_effect=launch),patch.object(m.time,'sleep'),patch.dict(sys.modules,{'gpu_sequence_supervisor_v11_gpu1_cofit_sco301':fake,'j4_release_guard_v1':guard}):
    m.PINS={str(m.MANIFEST):'a'*64}
    try:m.main()
    except SystemExit:pass
   return calls,json.loads((m.ROOT/'EXIT.json').read_text())
 def test_admission_refused_no_lease(self):
  calls,r=self.trial('held');self.assertEqual(calls,['admission']);self.assertIn('error_type',r)
 def test_recheck_releases(self):
  calls,r=self.trial('recheck');self.assertEqual(calls,['admission','acquire','release'])
 def test_worker_failure_releases(self):
  calls,r=self.trial('fail');self.assertEqual(calls,['admission','acquire','launch','release']);self.assertIn('error_type',r)
 def test_unknown_compute_retains_lease(self):
  calls,r=self.trial('other');self.assertNotIn('release',calls);self.assertEqual(r['release_error'],'RuntimeError')
 def test_success_all_eight_then_release(self):
  calls,r=self.trial('ok');self.assertEqual(calls.count('launch'),8);self.assertEqual(calls[-1],'release');self.assertEqual(len(r['jobs']),8)

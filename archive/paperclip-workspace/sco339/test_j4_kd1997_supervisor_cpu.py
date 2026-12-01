"""UNCLEAN simulated control-flow tests; no WRX, GPU, lease, or real child."""
import datetime as dt,importlib.util,json,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch

src=Path(__file__).with_name('UNCLEAN_j4_kd1997_supervisor_candidate_v1.py')
spec=importlib.util.spec_from_file_location('test_j4_supervisor',src)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class FakeChild:
 pid=12345
 returncode=0
 def poll(self):return self.returncode
class FakeStoppingChild:
 pid=23456
 returncode=None
 def poll(self):return self.returncode
 def wait(self,timeout=None):self.returncode=0;return 0

class ControlTests(unittest.TestCase):
 def trial(self,mode):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);m.ROOT=root/'run';m.BASE=root;m.GATE=root/'gate';m.GATE.mkdir()
   m.SPECS=root/'specs.json';m.BOUND=root/'bound.py';m.SOURCE_PINS=root/'pins.json';m.PY=root/'python.exe';m.GUARD=root/'guard.py'
   save=root/'saved'
   m.SPECS.write_text(json.dumps({'arms':[{}, {}, {}, {'arm':'KD','seed':1997,'save_dir':str(save),'trainer_argv':['--pause-file','old']}]}))
   m.SOURCE_PINS.write_text(json.dumps({'pinned_files':{},'python_inventory':{}}))
   ce_root=root/'ce_supervisor';ce_root.mkdir();ce_save=root/'ce_save';ce_save.mkdir()
   (ce_root/'UNCLEAN_EXIT.json').write_text(json.dumps({'exit_code':0,'final_exists':True,'lease_release_sha256':'a'*64}))
   (ce_save/'UNCLEAN_INITIAL_STATE.json').write_text(json.dumps({'seed':1997,'arm':'CE','trainer_sha256':'91daf640aa770a6baa48fb829df406879bbb0a86f0c042c6da4aae2b09d79262','initial_state_sha256':'3f34a1b42e627c042ecdee7aa6ce9eddf233683c7318c65961234447981b2b5e'}))
   (ce_save/'final.pt').touch()
   def fake_path(v):
    if str(v).endswith('SUPERVISOR_CE1997_V1'):return ce_root
    if str(v).endswith('1997_CE'):return ce_save
    return Path(v)
   calls=[]
   class Seq:
    def __init__(self,s):calls.append('construct')
    def admission(self):
     calls.append('admission')
     if mode=='held':raise RuntimeError('held')
     return {'captured_utc':'synthetic'}
    def lease_update(self,expected,holder,notes):
     calls.append('acquire' if expected=='free' else 'release')
     return 'synthetic lease'
    def compute_users(self):return []
    def admission_recheck_gpu(self):
     calls.append('recheck')
     if mode=='recheck':raise RuntimeError('changed')
   fake=types.ModuleType('gpu_sequence_supervisor_v11_gpu1_cofit_sco301')
   fake.Seq=Seq;fake.now=lambda:dt.datetime.now(dt.timezone.utc);fake.EVENT_RECORD_EXCLUSIONS=[];fake.EVENT_EXCLUSION_AUTHORITY='synthetic';fake.smi=lambda *a:('GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9, 4321, C:\\other\\worker.exe' if mode=='other_compute' else ('GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9, 42, C:\\Windows\\System32\\dwm.exe' if mode=='desktop' else ''))
   digests={str(m.GUARD):m.GUARD_SHA,str(m.SPECS):m.SPEC_SHA,str(m.BOUND):m.WRAPPER_SHA,str(m.SOURCE_PINS):m.PINS_SHA,str(m.GATE/'gpu_sequence_supervisor_v11_gpu1_cofit_sco301.py'):m.GATE_SHA,str(m.PY):'3638cd6a1236660910fe5e278994d309c073fb4bb49ee061f48bd4ccaaa0a191',r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\replay\x.npy':'ce4d5c81b6aa329936eb5940c9717186bb44621ee449fd502ce117c3b1ff7dc0',r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\replay\y.npy':'27272cfac658637a055632d521292a15ba12acaaafe3d5d55a964c68feb9e5a6',r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\replay\left.npy':'d2d99d6b47a3d254cf05bb130d49dcfcca081764724c2158fba8be29cdc87173',r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json':'b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98'}
   def fake_sha(path):return digests.get(str(path),'0'*64)
   def popen(*a,**kw):
    calls.append('launch')
    if mode=='spawn':raise OSError('simulated spawn failure')
    return FakeStoppingChild() if mode=='disk_low' else FakeChild()
   disk=types.SimpleNamespace(free=1 if mode=='disk_low' else 100*(1<<30))
   with patch.object(m,'Path',side_effect=fake_path),patch.dict(sys.modules,{'gpu_sequence_supervisor_v11_gpu1_cofit_sco301':fake,'j4_release_guard_v1':__import__('sco339.j4_release_guard_v1',fromlist=['blockers'])}),patch.object(m,'sha',side_effect=fake_sha),patch.object(m.subprocess,'check_output',return_value='30000000'),patch.object(m.subprocess,'Popen',side_effect=popen),patch.object(m.shutil,'disk_usage',return_value=disk),patch.object(m.time,'sleep'):
    try:m.main()
    except SystemExit:pass
   exit_data=json.loads((m.ROOT/'UNCLEAN_EXIT.json').read_text())
   return calls,exit_data
 def test_held_refuses_without_lease(self):
  calls,result=self.trial('held');self.assertEqual(calls,['construct','admission']);self.assertEqual(result['error_type'],'RuntimeError')
 def test_recheck_failure_releases_without_child(self):
  calls,result=self.trial('recheck');self.assertEqual(calls,['construct','admission','acquire','recheck','release']);self.assertIn('lease_release_sha256',result)
 def test_spawn_failure_releases(self):
  calls,result=self.trial('spawn');self.assertEqual(calls,['construct','admission','acquire','recheck','launch','release']);self.assertEqual(result['error_type'],'OSError')
 def test_completed_child_releases(self):
  calls,result=self.trial('ok');self.assertEqual(calls,['construct','admission','acquire','recheck','launch','release']);self.assertEqual(result['exit_code'],0)
 def test_desktop_only_releases(self):
  calls,result=self.trial('desktop');self.assertIn('release',calls);self.assertEqual(result['exit_code'],0)
 def test_disk_floor_requests_step_boundary_stop(self):
  calls,result=self.trial('disk_low');self.assertEqual(result['stop_reason'],'disk_floor');self.assertIn('stop_requested_utc',result);self.assertEqual(calls[-1],'release')
 def test_other_gpu_compute_keeps_lease(self):
  calls,result=self.trial('other_compute');self.assertNotIn('release',calls);self.assertEqual(result['release_error'],'RuntimeError')

if __name__=='__main__':unittest.main()

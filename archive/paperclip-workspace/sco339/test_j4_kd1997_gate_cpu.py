"""UNCLEAN: isolated CE-completion gate tests, no GPU or host changes."""
import ast,json,tempfile,unittest
from pathlib import Path

src=Path(__file__).with_name('UNCLEAN_j4_kd1997_supervisor_candidate_v1.py')
module=ast.parse(src.read_text(encoding='utf-8'))
body=next(n.body for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='main')
start=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ce_root' for t in n.targets))
end=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Subscript) and isinstance(t.slice,ast.Constant) and t.slice.value=='paired_initial_state_sha256' for t in n.targets))
code=compile(ast.fix_missing_locations(ast.Module(body=body[start:end+1],type_ignores=[])),str(src),'exec')
TRAINER='91daf640aa770a6baa48fb829df406879bbb0a86f0c042c6da4aae2b09d79262'
class GateTests(unittest.TestCase):
 def execute(self,*,exit_updates=None,initial_updates=None,checkpoint=True):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);cr=root/'supervisor';ce=root/'ce';cr.mkdir();ce.mkdir()
   status={'exit_code':0,'final_exists':True,'lease_release_sha256':'a'*64};status.update(exit_updates or {})
   initial={'seed':1997,'arm':'CE','trainer_sha256':TRAINER,'initial_state_sha256':'3f34a1b42e627c042ecdee7aa6ce9eddf233683c7318c65961234447981b2b5e'};initial.update(initial_updates or {})
   (cr/'UNCLEAN_EXIT.json').write_text(json.dumps(status));(ce/'UNCLEAN_INITIAL_STATE.json').write_text(json.dumps(initial))
   if checkpoint:(ce/'final.pt').touch()
   def path(value):return cr if str(value).endswith('SUPERVISOR_CE1997_V1') else ce
   env={'Path':path,'json':json,'arm':{}}
   exec(code,env)
   return env['arm']['paired_initial_state_sha256']
 def test_valid_ce_binds_initial(self):self.assertEqual(self.execute(),'3f34a1b42e627c042ecdee7aa6ce9eddf233683c7318c65961234447981b2b5e')
 def test_failure_refused(self):
  for change in ({'exit_code':1},{'final_exists':False},{'lease_release_sha256':None},{'release_error':'RuntimeError'}):
   with self.subTest(change=change),self.assertRaises(RuntimeError):self.execute(exit_updates=change)
 def test_checkpoint_missing_refused(self):
  with self.assertRaises(FileNotFoundError):self.execute(checkpoint=False)
 def test_wrong_seed_refused(self):
  with self.assertRaises(ValueError):self.execute(initial_updates={'seed':1996})

if __name__=='__main__':unittest.main()

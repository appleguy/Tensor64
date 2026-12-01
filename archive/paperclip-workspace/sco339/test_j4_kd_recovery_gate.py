"""CPU-only checks of v3 CE completion and recovered-release guard."""
import ast,json,unittest
from pathlib import Path
src=Path(__file__).with_name('UNCLEAN_j4_kd_supervisor_v3.py')
module=ast.parse(src.read_text(encoding='utf-8'))
body=next(n.body for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='main')
start=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ce_root' for t in n.targets))
end=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ce_save' for t in n.targets))
code=compile(ast.fix_missing_locations(ast.Module(body=body[start:end],type_ignores=[])),str(src),'exec')
exitsha='173c603e7aaae529e0716235f2f90b2485f9818296fc878d62cb90a19bd2d207'
recsha='e300872f95bd4b35c3de21232f7256dc5e4673160490bd11ac3b31daabcdef79'
class Fake:
 def __init__(self,s):self.s=str(s)
 def __truediv__(self,k):return Fake(k)
 def read_text(self,encoding=None):
  if self.s=='UNCLEAN_EXIT.json':return json.dumps(Exit)
  return json.dumps(Recovery)
def fake_sha(p):return exitsha if p.s=='UNCLEAN_EXIT.json' else recsha if p.s=='UNCLEAN_RELEASE_RECOVERY_V1.json' else ''
Exit={'exit_code':0,'final_exists':True,'release_error':'RuntimeError'}
Recovery={'holder':'SCO-339-J4-CE1996-GPU1-20261102-V1','original_exit_sha256':exitsha,'lease_readback_sha256':'a'*64}
class Tests(unittest.TestCase):
 def test_accept(self):exec(code,{'Path':Fake,'json':json,'sha':fake_sha})
 def test_refuse_failed_exit(self):
  old=Exit['exit_code'];Exit['exit_code']=1
  try:
   with self.assertRaises(RuntimeError):exec(code,{'Path':Fake,'json':json,'sha':fake_sha})
  finally:Exit['exit_code']=old
 def test_refuse_changed_hash(self):
  with self.assertRaises(RuntimeError):exec(code,{'Path':Fake,'json':json,'sha':lambda p:'wrong'})
 def test_refuse_wrong_recovery_holder(self):
  old=Recovery['holder'];Recovery['holder']='other'
  try:
   with self.assertRaises(RuntimeError):exec(code,{'Path':Fake,'json':json,'sha':fake_sha})
  finally:Recovery['holder']=old
if __name__=='__main__':unittest.main()

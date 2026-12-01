"""Bind current host audit inputs; does not assert compatibility or acceptance."""
import datetime, hashlib, json, pathlib, subprocess
HERE=pathlib.Path(__file__).resolve().parent
OLD=HERE.parent/'novel_n1_packed_abi'/'input_manifest.json'
ROOT=pathlib.Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
def item(p):
 p=pathlib.Path(p); before=p.stat(); h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 after=p.stat()
 if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns): raise RuntimeError('input changed while hashing: '+str(p))
 return {'path':str(p),'size':after.st_size,'sha256':h.hexdigest()}
def main():
 old=json.loads(OLD.read_text())
 paths=[x['path'] for x in old['sources']]+[old['tokenizer']['path']]
 paths += [str(HERE/x) for x in ['abi_v2.py','router_v2.py','export_tile_bits_v2.py','test_abi_v2.py','test_router_v2.py','pin_v2.py']]
 paths += [str(HERE.parent/'novel_n1_packed_abi'/x) for x in ['graph_audit.py','primitive_audit.py','reproduce.py','common.py','contract.json']]
 result={'schema':'sco340-input-binding-v1','label':'HOST CPU / UNCLEAN; input binding only, not acceptance',
  'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
  'canonical_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
  'inputs':[item(p) for p in paths],
  'remote_checkpoint':{'host':'WRX80','path':r'E:\Tensor64\runs\lightning16k_ce_control_seed1996_20261029\final.pt',
   'size':3741192153,'modified_utc':'2026-10-29T21:08:43.6437965Z','sha256':'0fffd9c7f16ea7e369e140fd2a2ff0478c467dc55e3883c752bb3d08d8608983',
   'measurement':'Get-FileHash SHA256 and Get-Item on WRX80, 2026-11-01 UTC; reverify on execution host before loading'},
  'residuals':old['residuals']}
 out=HERE/'input_binding_v1.json'
 if out.exists(): raise FileExistsError('preserve existing binding; choose a new version')
 out.write_text(json.dumps(result,indent=2)+'\n')
 print(item(out)['sha256'])
if __name__=='__main__':main()

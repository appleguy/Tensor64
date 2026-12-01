#!/usr/bin/env python3
"""HOST graph-serialization audit; not a packed interpreter or RSP oracle."""
import hashlib, json, os, pathlib, sys, time, types
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='0'
os.environ['OMP_NUM_THREADS']='2'
os.environ['VECLIB_MAXIMUM_THREADS']='2'
HERE=pathlib.Path(__file__).resolve().parent
ROOT=pathlib.Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
sys.path.insert(0,str(HERE.parent/'novel_n1_packed_abi'))
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(ROOT))
from common import sha_file
import torch
from tokenizers import Tokenizer
import graph_audit as ga
import export_tile_bits_v2 as ex
from router_v2 import route_top1

ga.ex=ex
BINDING=HERE/'input_binding_v1.json'
CP=pathlib.Path('/Volumes/NVM/Tensor64-Private/sco340/ce-final-0fffd9c7.pt')
EXPECTED='0fffd9c7f16ea7e369e140fd2a2ff0478c467dc55e3883c752bb3d08d8608983'

def check_inputs():
 manifest=json.loads(BINDING.read_text())
 bad=[x['path'] for x in manifest['inputs'] if sha_file(x['path']) != x['sha256']]
 if bad: raise RuntimeError('input changed: '+repr(bad))
 if sha_file(CP)!=EXPECTED: raise RuntimeError('checkpoint hash mismatch')
 return manifest

def install(model):
 model._route=types.MethodType(route_top1,model)

def all_flips(ref, cand):
 out=[]
 for call,(a,b) in enumerate(zip(ref,cand)):
  assert a['router']==b['router'] and a['ids'].shape==b['ids'].shape
  for pos in torch.nonzero((a['ids']!=b['ids']).reshape(-1),as_tuple=False).reshape(-1).tolist():
   out.append({'router_call':call,'router':a['router'],'position':pos,
    'reference_id':int(a['ids'][pos,0]),'candidate_id':int(b['ids'][pos,0]),
    'reference_margin':float(a['margin'][pos]),'candidate_margin':float(b['margin'][pos])})
 return out

def main():
 run=HERE/'ce_graph_audit_v2'
 run.mkdir(exist_ok=False)
 harness_hash=sha_file(__file__); binding_hash=sha_file(BINDING)
 mfest=check_inputs()
 cfg=json.loads((ROOT/'experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json').read_text())
 tok_path=next(x['path'] for x in mfest['inputs'] if x['path'].endswith('/tokenizer.json'))
 ck=torch.load(CP,map_location='cpu',weights_only=True,mmap=True)
 if ck['arch_config']!=cfg: raise ValueError('checkpoint architecture does not match pinned draft')
 m=ga.make_model(cfg);m.load_state_dict(ck['model_state_dict'],strict=True);del ck
 m.enable_qat(True);install(m)
 other=ga.make_model(cfg);install(other)
 print('export start',flush=True)
 weights=ga.export_into(m,other,'q15')
 (run/'weights.json').write_text(json.dumps(weights,indent=2)+'\n')
 tok=Tokenizer.from_file(tok_path)
 fixtures=[{'name':f'public_{i}','ids':tok.encode('User: '+p+'\nAssistant:',add_special_tokens=False).ids[:512]} for i,p in enumerate(ex.PROMPTS)]
 fixtures += [{'name':'synthetic_0','ids':[0]},{'name':'synthetic_1','ids':[0,1,16383,0,1,42,16383,0]}]
 results=[]
 for f in fixtures:
  ref=ga.Trace(m);rlog=ref.run(f['ids'])
  candidate=ga.Trace(other);clog=candidate.run(f['ids'])
  fixed=ga.Trace(other,'fixed',ref.routes);flog=fixed.run(f['ids'])
  flips=all_flips(ref.routes,candidate.routes)
  results.append({'fixture':f['name'],'ids':f['ids'],'fixed':ga.summarize_logits(rlog,flog),
   'dynamic':ga.summarize_logits(rlog,clog),'route_total':sum(x['ids'].numel() for x in ref.routes),'flips':flips})
  print(f['name'],'flips',len(flips),'fixed_max',results[-1]['fixed']['max_abs'],flush=True)
  (run/'partial.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
 check_inputs()
 if sha_file(__file__)!=harness_hash or sha_file(BINDING)!=binding_hash: raise RuntimeError('audit changed during execution')
 out={'label':'HOST CPU / UNCLEAN; PyTorch graph reused; not RSP oracle','checkpoint_sha256':EXPECTED,
  'binding_sha256':binding_hash,'harness_sha256':harness_hash,'epsilon':0.01,'fixed_threshold':0.0102,
  'torch':torch.__version__,'time_unix':time.time(),'results':results,
  'fixed_pass':all(x['fixed']['max_abs']<=0.0102 for x in results),
  'margin_pass':all(f['reference_margin']<0.01 for x in results for f in x['flips'])}
 (run/'result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print('COMPLETE fixed_pass',out['fixed_pass'],'margin_pass',out['margin_pass'],flush=True)
if __name__=='__main__': main()

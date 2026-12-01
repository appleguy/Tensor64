import json,sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
sys.path.insert(0,r'E:\Tensor64\sco165\source_v2')
sys.path.insert(0,r'N:\Paperclip\workspaces\tensor64\sco228')
from eval_replay_validation_v1 import load_model
from torch.nn.functional import cross_entropy
p=Path(r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json')
t=Tokenizer.from_file(str(p)); torch.set_num_threads(4)
m,meta=load_model(Path(r'E:\Tensor64\runs\lfm8b_lightning16k_kd_seed1996_20261029_v1\final.pt'),t,torch.device('cpu'))
ids=t.encode('A small synthetic validation sentence.',add_special_tokens=False).ids
x=[0]+ids[:-1]; v=t.get_vocab_size(with_added_tokens=True)
with torch.inference_mode():
    out=m(torch.tensor([x]),left_ctx=torch.full((1,2),v,dtype=torch.long)); logits=(out[0] if isinstance(out,tuple) else out).float()[0]
    y=torch.tensor(ids); summed=cross_entropy(logits,y,reduction='sum').item(); manual=-torch.log_softmax(logits,dim=-1).gather(-1,y[:,None]).sum().item()
if not torch.isfinite(logits).all() or abs(summed-manual)>1e-4:raise ValueError('forward/loss mismatch')
print(json.dumps({'label':'UNCLEAN','device':'CPU','checkpoint':'KD final','step':meta['step'],'qat_enabled':meta['qat_enabled'],'targets':len(ids),'nll_nats':summed,'loss_consistency':'PASS','logits_finite':True,'cuda_initialized':torch.cuda.is_initialized()}),flush=True)

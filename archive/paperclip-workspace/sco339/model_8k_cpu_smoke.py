import json,sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
sys.path.insert(0,r'E:\Tensor64\sco165\source_v2')
sys.path.insert(0,r'N:\Paperclip\workspaces\tensor64\sco228')
from eval_replay_validation_v1 import load_model
t=Tokenizer.from_file(r'E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1\tokenizer.json');torch.set_num_threads(4)
m,meta=load_model(Path(r'T:\z-scratch\t64q1\runs\t64lead_a2_cdb3moe\final.pt'),t,torch.device('cpu'))
ids=t.encode('A small synthetic validation sentence.',add_special_tokens=False).ids
v=t.get_vocab_size(with_added_tokens=True)
with torch.inference_mode():
    out=m(torch.tensor([[0]+ids[:-1]]),left_ctx=torch.full((1,2),v,dtype=torch.long)); logits=(out[0] if isinstance(out,tuple) else out).float()[0]
    y=torch.tensor(ids); summed=torch.nn.functional.cross_entropy(logits,y,reduction='sum').item();manual=-torch.log_softmax(logits,dim=-1).gather(-1,y[:,None]).sum().item()
if not torch.isfinite(logits).all() or abs(summed-manual)>1e-4:raise ValueError('forward/loss mismatch')
print(json.dumps({'label':'UNCLEAN','device':'CPU','checkpoint':'8K MoE final','step':meta['step'],'qat_enabled':meta['qat_enabled'],'targets':len(ids),'loss_consistency':'PASS','logits_finite':True,'cuda_initialized':torch.cuda.is_initialized()}),flush=True)

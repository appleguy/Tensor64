#!/usr/bin/env python3
"""Score lockbox answer text in UTF-8 bits/byte; controls/EOS excluded."""
import argparse,hashlib,json,math
from pathlib import Path
import torch
import torch.nn.functional as F
from experiments.g2b_sft_design.templates import load_tokenizer
from experiments.g2b_sft_design.g2b_window_replay_binding import sha
from experiments.t64_quality.t64cs_hybrid import T64CSConfig,T64CSHybrid
PANEL='3fd4d49e6c55d3750052a54bb96646e2cabcb421bbab687d4036044a8264b957'

def score_row(model,tok,row,device,context=256):
 prompt=tok.encode(row['prompt'],add_special_tokens=False).ids;answer=tok.encode(row['answer'],add_special_tokens=False).ids
 if not answer or any(t<9 for t in prompt+answer):raise ValueError('empty answer or control injection')
 ids=[0,5,*prompt,2,6,*answer,1]; first=4+len(prompt);last=first+len(answer);t=first;nll=0.
 while t<last:
  start=max(0,t-context);end=min(len(ids)-1,start+context); stop=min(last,end+1)
  x=torch.tensor([ids[start:end]],dtype=torch.long,device=device);left=([3]*max(0,2-start)+ids[max(0,start-2):start])[-2:]
  with torch.no_grad():logits,_=model(x,left_ctx=torch.tensor([left],dtype=torch.long,device=device))
  logits=logits[0,t-1-start:stop-1-start,:].float();targets=torch.tensor(ids[t:stop],device=device)
  nll+=F.cross_entropy(logits,targets,reduction='sum').item();t=stop
 return {'nll_nats':nll,'bytes':len(row['answer'].encode('utf8')),'answer_tokens':len(answer),'prompt_clipped':first-1>context-1}

def main():
 p=argparse.ArgumentParser();p.add_argument('--panel',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--device',default='cuda');p.add_argument('--max-rows',type=int);a=p.parse_args()
 if sha(a.panel)!=PANEL:raise ValueError('lockbox SHA mismatch')
 tok=load_tokenizer(a.tokenizer);ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
 if ck.get('g2b_replay_tokenizer_sha256')!=sha(a.tokenizer):raise ValueError('checkpoint/tokenizer binding mismatch')
 cfg=T64CSConfig(**ck['arch_config']);model=T64CSHybrid(cfg);model.load_state_dict(ck['model_state_dict'],strict=True);model.enable_qat(bool(ck.get('qat_enabled')));model.to(a.device).eval();del ck
 panel=[json.loads(l) for l in a.panel.open(encoding='utf8') if l.strip()];all_rows=[]
 for i,row in enumerate(panel[:a.max_rows]):
  item=score_row(model,tok,row,a.device);item['index']=i;all_rows.append(item)
 n=sum(x['bytes'] for x in all_rows);nll=sum(x['nll_nats'] for x in all_rows)
 print(json.dumps({'panel_sha256':PANEL,'tokenizer_sha256':sha(a.tokenizer),'checkpoint_sha256':sha(a.checkpoint),'rows':len(all_rows),'diagnostic_partial':len(all_rows)!=len(panel),'answer_bytes':n,'answer_nll_nats':nll,'answer_bpb':nll/math.log(2)/n,'clipped_prompts':sum(x['prompt_clipped'] for x in all_rows),'per_prompt':all_rows},indent=2))
if __name__=='__main__':main()

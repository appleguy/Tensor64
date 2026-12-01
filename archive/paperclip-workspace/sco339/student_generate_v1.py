#!/usr/bin/env python3
"""UNCLEAN private CE/KD generations for the SCO-339 exploratory prompt panel."""
import argparse,json,random
from pathlib import Path
from student_bpb_v1 import digest,RESIDUALS

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--checkpoint-sha',required=True);p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--tokenizer-sha',required=True);p.add_argument('--prompts',type=Path,required=True);p.add_argument('--prompts-sha',required=True);p.add_argument('--arm',choices=['CE','KD'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');a=p.parse_args()
    import torch
    from tokenizers import Tokenizer
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    from experiments.t64_quality.t64cs_hybrid import build_model,bf16_autocast
    if a.out.exists():raise FileExistsError(a.out)
    pins=((a.checkpoint,a.checkpoint_sha),(a.tokenizer,a.tokenizer_sha),(a.prompts,a.prompts_sha))
    if any(digest(path)!=sha for path,sha in pins):raise ValueError('pin mismatch')
    prompts=json.loads(a.prompts.read_text(encoding='utf8'))['prompts']
    if len(prompts)!=20 or len({p['id'] for p in prompts})!=20:raise ValueError('prompt count/identity')
    tok=Tokenizer.from_file(str(a.tokenizer));vocab=tok.get_vocab_size(with_added_tokens=True)
    if tok.token_to_id('<|endoftext|>')!=0:raise ValueError('EOS mismatch')
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if ck.get('arch')!='t64cs_hybrid' or ck['arch_config']['vocab_size']!=vocab:raise ValueError('model/tokenizer mismatch')
    apply_qat_bits(int(ck.get('qat_bits',4)));model=build_model(ck['arch_config']);model.load_state_dict(ck['model_state_dict'],strict=True);model.enable_qat(bool(ck.get('qat_enabled',False))); maxctx=int(ck['arch_config'].get('max_seq_len',512));del ck
    device=torch.device(a.device);model.to(device).eval();results=[]
    with torch.inference_mode():
        for ix,row in enumerate(prompts):
            prompt=tok.encode(row['text'],add_special_tokens=False).ids
            if not prompt or len(prompt)+128>maxctx:raise ValueError('prompt/context overflow')
            for mode in ('greedy','temperature_0.7'):
                seed=339000+ix; torch.manual_seed(seed)
                if device.type=='cuda':torch.cuda.manual_seed_all(seed)
                ids=list(prompt);generated=[]
                for _ in range(128):
                    x=torch.tensor([ids],dtype=torch.long,device=device);left=torch.full((1,2),vocab,dtype=torch.long,device=device)
                    with bf16_autocast(device):out=model(x,left_ctx=left)
                    logits=(out[0] if isinstance(out,tuple) else out)[0,-1].float()
                    if not torch.isfinite(logits).all():raise ValueError('nonfinite logits')
                    nxt=int(torch.argmax(logits).item()) if mode=='greedy' else int(torch.multinomial(torch.softmax(logits/0.7,dim=-1),1).item())
                    generated.append(nxt);ids.append(nxt)
                    if nxt==0:break
                results.append({'prompt_id':row['id'],'prompt':row['text'],'condition':mode,'seed':seed,'token_ids':generated,'text':tok.decode(generated,skip_special_tokens=True),'ended_eos':generated[-1]==0,'rubric':'unscored'})
    if any(digest(path)!=sha for path,sha in pins):raise ValueError('input changed')
    result={'label':'UNCLEAN','residuals':RESIDUALS,'arm':a.arm,'checkpoint_sha256':a.checkpoint_sha,'tokenizer_sha256':a.tokenizer_sha,'prompt_rubric_sha256':a.prompts_sha,'max_new_tokens':128,'temperature':0.7,'top_k':None,'top_p':None,'prompt_format':'raw prompt text; no chat template','results':results}
    with a.out.open('x',encoding='utf8') as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Small, independent held-out SFT-A loss check, no model server.

Emulates the deployed Q15/Q4 head in a PyTorch attention override. This is
an ML checkpoint sensitivity test, NOT bit-exact RSP execution proof.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F

from experiments.t64_quality.t64cs_hybrid import (T64CSConfig,T64CSHybrid,
    apply_rotary_pos_emb, qat_quantizer, fake_quantize_tile_int4)
from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
from experiments.g2b_sft_design.templates import PAD,IGNORE,chat,load_tokenizer

CK=Path("/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/final-e1.pt")
TOK=Path("/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-c/tokenizer.json")
VAL=Path("/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/s3_screened_v3/heldout_clean_sft.jsonl")
LANE=Path(__file__).resolve().parent

def get_validation(tok,count:int,max_tokens:int):
    result=[]
    for line in VAL.open():
        record=json.loads(line)
        if record.get("accepted_for_training") is False:continue
        msgs=record.get("turns") or record.get("messages")
        if not msgs:continue
        try:
            turns=[(m["role"],m["content"]) if isinstance(m,dict) else tuple(m) for m in msgs]
            x,y=chat(tok,turns,max_tokens=256)
        except Exception:
            continue
        x,y=x[:max_tokens],y[:max_tokens]
        if len(x)>0 and sum(t!=IGNORE for t in y)>=4:
            result.append((record.get("record_id","redacted"),x,y))
        if len(result)>=count:break
    assert len(result)==count,"insufficient short held-out windows"
    return result

LUT=torch.tensor([min(32767,int(math.floor(math.exp(-i/16)*32767+.5))) for i in range(257)],dtype=torch.int64)
class AttentionStats:
    def __init__(self):
        self.total=0
        self.err_sum=0.
        self.max=0.
        self.by_head={}
    def update(self,values):
        self.total+=values.numel()
        self.err_sum+=float(values.sum())
        self.max=max(self.max,float(values.max()))
        for h in range(values.shape[1]):
            a=values[:,h]
            entry=self.by_head.setdefault(h,{"sum":0.,"n":0,"max":0.})
            entry["sum"]+=float(a.sum())
            entry["n"]+=a.numel()
            entry["max"]=max(entry["max"],float(a.max()))
    def summary(self):
        return {"samples":self.total,"mean_abs_probability_error":self.err_sum/max(1,self.total),
                "max_abs_probability_error":self.max,
                "by_head":{str(h):{"mean":v["sum"]/v["n"],"max":v["max"]}
                           for h,v in sorted(self.by_head.items())}}

def new_attention(stats):
    def replacement(attn,x,cos,sin,qat,kv=None,gate=None):
        b,s,_=x.shape
        q_fn=qat_quantizer(attn,fake_quantize_tile_int4) if qat else (lambda w:w)
        q=F.linear(x,q_fn(attn.q_proj.weight)).view(b,s,attn.n_heads,attn.head_dim).transpose(1,2)
        if kv is None:
            k=F.linear(x,q_fn(attn.k_proj.weight)).view(b,s,attn.n_kv_heads,attn.head_dim).transpose(1,2)
            v=F.linear(x,q_fn(attn.v_proj.weight)).view(b,s,attn.n_kv_heads,attn.head_dim).transpose(1,2)
            q,k=apply_rotary_pos_emb(q,k,cos,sin)
        else:
            k,v=kv
            q,_=apply_rotary_pos_emb(q,q[:,:1],cos,sin)
        k8=k.repeat_interleave(attn.num_kv_groups,dim=1)
        v8=v.repeat_interleave(attn.num_kv_groups,dim=1)
        qs=q.abs().amax(-1,keepdim=True).clamp(min=1e-8)/8191
        ks=k8.abs().amax(-1,keepdim=True).clamp(min=1e-8)/127
        vs=v8.abs().amax(-1,keepdim=True).clamp(min=1e-8)/127
        qc=torch.round(q/qs).clamp(-8191,8191)
        kc=torch.round(k8/ks).clamp(-127,127)
        vc=torch.round(v8/vs).clamp(-127,127)
        dot=torch.matmul(qc,kc.transpose(-1,-2)).round().to(torch.int64)
        gain=torch.round(qs*ks.transpose(-1,-2)*134217728.).to(torch.int64).clamp(0,32767)
        dhi=torch.div(dot+1024,2048,rounding_mode="floor")
        score_q4=torch.div(dhi*gain*2+32768,65536,rounding_mode="floor")
        causal=torch.ones((s,s),device=x.device,dtype=torch.bool).tril()
        score_q4=score_q4.masked_fill(~causal,-20000)
        delta=(score_q4.amax(-1,keepdim=True)-score_q4)
        expq=torch.where(delta<=256,LUT[delta.clamp(0,256)],0)
        expsum=expq.sum(-1,keepdim=True)
        assert torch.all(expsum>0)
        vs16=torch.round(vs*65536).to(torch.int64).clamp(1,65535)
        p=expq*vs16.transpose(-1,-2)
        maxp=p.amax(-1,keepdim=True)
        den=maxp.clone()
        sh=torch.zeros_like(den)
        for _ in range(16):
            above=den>32767
            den=torch.where(above,den>>1,den)
            sh+=above.to(sh.dtype)
        half=torch.where(sh>0,torch.ones_like(sh)<<torch.clamp(sh-1,min=0),0)
        more=((maxp+half)>>sh)>32767
        sh+=more.to(sh.dtype)
        half=torch.where(sh>0,torch.ones_like(sh)<<torch.clamp(sh-1,min=0),0)
        code=((p+half)>>sh).clamp(0,32767)
        dots=torch.matmul(code.float(),vc)
        scale=(torch.ones_like(sh)<<sh).float()/(expsum.float()*65536.)
        out=dots*scale
        with torch.no_grad():
            true=F.softmax((q.float()@k8.float().transpose(-1,-2)*.125).masked_fill(~causal,float("-inf")),dim=-1)
            stats.update((true-(expq.float()/expsum.float())).abs())
        if gate is not None:
            out=out*torch.sigmoid(gate(x)).transpose(1,2).unsqueeze(-1)
        out=F.linear(out.transpose(1,2).contiguous().view(b,s,-1),q_fn(attn.o_proj.weight))
        return out,(k,v)
    return replacement

@torch.inference_mode()
def loss(model,examples,max_tokens):
    nll=0.;labels=0;agree=0;total=0
    for name,x,y in examples:
        x_t=torch.tensor([x],dtype=torch.long)
        y_t=torch.tensor([y],dtype=torch.long)
        left=torch.full((1,2),PAD,dtype=torch.long)
        logits,_=model(x_t,left_ctx=left)
        l=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),y_t.reshape(-1),ignore_index=IGNORE,reduction="sum")
        nll+=float(l);labels+=int((y_t!=IGNORE).sum())
    return {"labels":labels,"nll_total":nll,"cross_entropy":nll/max(labels,1),
            "perplexity":math.exp(min(30,nll/max(labels,1)))}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--examples",type=int,default=1)
    ap.add_argument("--max-tokens",type=int,default=64)
    ap.add_argument("--threads",type=int,default=4)
    a=ap.parse_args()
    torch.set_num_threads(a.threads)
    tok=load_tokenizer(TOK)
    examples=get_validation(tok,a.examples,a.max_tokens)
    print("VALIDATION:",{"windows":len(examples),"tokens":[len(x) for _,x,_ in examples],
         "supervised":[sum(z!=IGNORE for z in y) for _,_,y in examples]},flush=True)
    ck=torch.load(CK,map_location="cpu",weights_only=False,mmap=True)
    cfg=T64CSConfig(**ck["arch_config"])
    apply_qat_bits(4)
    model=T64CSHybrid(cfg).cpu()
    model.set_qat_scale("q15")
    model.moe_dispatch="static"
    for blk in model.blocks:
        if blk.experts is not None:blk.experts.dispatch_mode="static"
    model.load_state_dict(ck["model_state_dict"],strict=True)
    del ck
    model.enable_qat(True)
    model.eval()
    standard=loss(model,examples,a.max_tokens)
    print("FP32:",json.dumps(standard),flush=True)
    stats=AttentionStats()
    for blk in model.blocks:
        blk.attn._opt_attention=new_attention(stats)
    fixed=loss(model,examples,a.max_tokens)
    print("FIXED:",json.dumps(fixed),flush=True)
    result={"heldout_source":str(VAL),"checkpoint":str(CK),
            "windows":len(examples),"max_tokens":a.max_tokens,
            "fp32":standard,"fixed":fixed,"attention_weight_error":stats.summary(),
            "delta_cross_entropy":fixed["cross_entropy"]-standard["cross_entropy"],
            "qualifier":"tiny heldout subset, PyTorch emulates fixed RSP quant; not bit-exact overlay proof"}
    (LANE/"heldout-quality.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print("RESULT:",json.dumps({"fp32":standard,"fixed":fixed,
          "delta_cross_entropy":result["delta_cross_entropy"],
          "attention_error":stats.summary()}),flush=True)

if __name__=="__main__":
    main()

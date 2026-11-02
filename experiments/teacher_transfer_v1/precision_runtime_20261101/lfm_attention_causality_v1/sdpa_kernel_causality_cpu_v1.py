"""Synthetic CPU test: does PyTorch SDPA itself mix future keys into earlier rows?

No model weights, no user/C1 data, no GPU. Original LFM2.5 architecture uses
32 query heads x 64 head dim; this probes the CPU attention primitive alone.
Cannot establish behavior of the complete LFM/MoE model or CUDA kernel.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["OMP_NUM_THREADS"]="2"
os.environ["MKL_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="2"
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

SEEDS=tuple(range(8))
LENGTHS=(64,128,256)
PREFIX_LEN=25
HEADS=32
DIM=64


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manual_attention(q,k,v):
    s=q.size(-2)
    scale=DIM**(-.5)
    logits=torch.matmul(q.float(),k.float().transpose(-2,-1))*scale
    mask=torch.ones((s,s),dtype=torch.bool,device=q.device).tril()
    logits=logits.masked_fill(~mask,torch.finfo(logits.dtype).min)
    a=torch.softmax(logits,dim=-1,dtype=torch.float32)
    return torch.matmul(a,v.float()).to(q.dtype)


def diff(a,b):
    x=(a.float()-b.float()).abs()
    return [float(x.max()), float(x.mean())]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError("Create-only synthetic control receipt")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    records=[]
    for total in LENGTHS:
        for seed in SEEDS:
            g=torch.Generator(device="cpu").manual_seed(20261102+seed+total)
            q=torch.randn((1,HEADS,total,DIM),generator=g,dtype=torch.float32).to(torch.bfloat16)
            k=torch.randn((1,HEADS,total,DIM),generator=g,dtype=torch.float32).to(torch.bfloat16)
            v=torch.randn((1,HEADS,total,DIM),generator=g,dtype=torch.float32).to(torch.bfloat16)
            qpre,kpre,vpre=q[:,:,:PREFIX_LEN],k[:,:,:PREFIX_LEN],v[:,:,:PREFIX_LEN]
            base=F.scaled_dot_product_attention(q,k,v,is_causal=True)
            short=F.scaled_dot_product_attention(qpre,kpre,vpre,is_causal=True)
            kchanged=k.clone()
            vchanged=v.clone()
            # Change the content, not a paired permutation of keys and values.
            # Paired permutations preserve unrestricted attention and cannot
            # serve as a positive control for future-token dependence.
            kchanged[:,:,PREFIX_LEN:,:]=-k[:,:,PREFIX_LEN:,:]
            vchanged[:,:,PREFIX_LEN:,:]=-v[:,:,PREFIX_LEN:,:]
            mut=F.scaled_dot_product_attention(q,kchanged,vchanged,is_causal=True)
            assert base.shape==(1,HEADS,total,DIM)
            assert mut.shape==base.shape and short.shape==(1,HEADS,PREFIX_LEN,DIM)
            mask=torch.ones((total,total),dtype=torch.bool).tril()
            explicit=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=False)
            manual=manual_attention(q,k,v)
            noncausal=F.scaled_dot_product_attention(q,k,v,is_causal=False)
            noncausal_mut=F.scaled_dot_product_attention(q,kchanged,vchanged,is_causal=False)
            target=PREFIX_LEN-1
            records.append({
             "full_length":total,"seed":seed,
             "causal_full_vs_prefix_max_mean":diff(base[:,:,target,:],short[:,:,target,:]),
             "causal_suffix_changed_max_mean":diff(base[:,:,target,:],mut[:,:,target,:]),
             "causal_explicit_mask_max_mean":diff(base[:,:,target,:],explicit[:,:,target,:]),
             "causal_eager_fp32_roundtrip_max_mean":diff(base[:,:,target,:],manual[:,:,target,:]),
             "noncausal_suffix_changed_max_mean":diff(noncausal[:,:,target,:],noncausal_mut[:,:,target,:]),
             "data":"synthetic independent Gaussian BF16 queries/keys/values",
            })
    if not all(r["noncausal_suffix_changed_max_mean"][0]>0.001 for r in records):
        raise ValueError("Noncausal changed-suffix positive control failed")
    report={"schema":"tensor64-pytorch-sdpa-cpu-synthetic-causality-v1",
            "library":str(torch.__version__),
            "device":"cpu",
            "source_role":"SYNTHETIC_ONLY_NO_MODEL_WEIGHTS_NO_C1",
            "architecture_related_dims":{"heads":HEADS,"head_dim":DIM,
                                         "target_prefix_length":PREFIX_LEN,
                                         "full_lengths":list(LENGTHS)},
            "seeds":list(SEEDS),
            "cases":len(records),
            "results":records,
            "max_target_diff":{"sdpa_full_vs_prefix":max(x["causal_full_vs_prefix_max_mean"][0] for x in records),
                   "sdpa_suffix_changed_same_shape":max(x["causal_suffix_changed_max_mean"][0] for x in records),
                   "sdpa_vs_explicit_causal_mask":max(x["causal_explicit_mask_max_mean"][0] for x in records),
                   "sdpa_vs_fp32_eager_causal":max(x["causal_eager_fp32_roundtrip_max_mean"][0] for x in records),
                   "noncausal_suffix_positive_control_min":min(x["noncausal_suffix_changed_max_mean"][0] for x in records)},
            "limitations":["Causal attention kernel alone, not LFM/MoE architecture, expert dispatch, attention mask creation, convolution, or HF model",
                           "CPU PyTorch SDPA, not GPU native CUDA/ggml; cannot isolate real teacher correctness",
                           "Synthetic random attention tensors, no source bytes or model weights; no real logits/training"],
            "GPU_used":False}
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2,sort_keys=True)
        f.write("\n")
    if json.loads(args.out.read_text(encoding="utf8"))!=report:
        raise IOError("Result write/read drift")
    print("SYNTHETIC_SDPA_CONTROL_OK",json.dumps({"receipt_sha256":sha(args.out),
           "cases":len(records),"max_diffs":report["max_target_diff"]},sort_keys=True))


if __name__=="__main__":
    main()

#!/usr/bin/env python3
"""CPU-only native 16K head/BOS/EOS/EOT/role/think gradient integration.

Uses the actual Tensor64 T64CSHybrid (tiny geometry for code integration),
the NEW separately trained English ASCII student native tokenizer and explicit
role protocol. This is NOT trained language quality, a candidate faithful
151M checkpoint or a physical N64 runtime. No CUDA, GPU leases, inference
models or teacher logits required.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

from sco396_ascii_native_student_v1 import (
    IDS,WIDTH,ASCII_BYTES,SPECIALS,bytepiece_table,
    encode_dialogue,decode_visible,sha)

SNAPSHOT_ROOT=Path(r"F:\Tensor64\teacher_candidates\t64-sco396-gpu2-ce-source-snapshot-20261103")
SOURCE_MODEL_SHAS={
 "t64cs_hybrid.py":"cbdb21af61ca5c1335f5d8978383ca20d64e3f59967f267fb0345431e06732b1",
 "model.py":"0dbd63994c330de2912b5b2b55318ebc2fe899c7b53071d6753307153aec8cd0",
 "moe_lookahead.py":"8d2e0dfb47524121bb67c68bbdd2bc0bbb7e4c26c4623b2dd6ee6d3c88126ab0",
}

def run(args):
    if args.out.exists():
        raise FileExistsError("Write-once student head/control CPU receipt already exists")
    from tokenizers import Tokenizer
    import torch
    import torch.nn.functional as F
    for name,expected in SOURCE_MODEL_SHAS.items():
        p=SNAPSHOT_ROOT/"experiments"/"t64_quality"/name
        if sha(p)!=expected:
            raise RuntimeError("Original model-code source snapshot hash drift")
    source_manifest=json.loads(args.manifest.read_text(encoding="utf-8"))
    if (source_manifest.get("schema")!="t64-sco396-ascii-English-native-student16K-v1" or
        source_manifest["tokenizer_SHA256"]!=sha(args.tokenizer) or
        source_manifest["student_vocab_size"]!=WIDTH):
        raise RuntimeError("New native ASCII tokenizer original candidate SHA drift")
    student=Tokenizer.from_file(str(args.tokenizer))
    raw,bases=bytepiece_table(json.loads(args.tokenizer.read_text(encoding="utf-8")))
    if student.get_vocab_size(with_added_tokens=True)!=WIDTH:
        raise RuntimeError("New student output head not exactly 16K")
    # Controls supplied by trusted typed metadata, never guessed from text.
    msgs=[
      {"role":"system","content":"Use standard English."},
      {"role":"user","content":"What did the Nintendo 64 Expansion Pak change?"},
      {"role":"assistant","thinking":"Explain expanded RDRAM simply.",
       "content":"It increased available memory for games."},
    ]
    tokens=encode_dialogue(student,msgs,ending=True)
    if (len(tokens)>128 or tokens[0]!=IDS["bos"] or tokens[-1]!=IDS["eos"] or
        tokens.count(IDS["eot"])!=3 or
        tokens.count(IDS["think_start"])!=1 or
        tokens.count(IDS["think_end"])!=1):
        raise RuntimeError("New native BOS/EOS/EOT/thinking control grammar invalid")
    sys.path.insert(0,str(SNAPSHOT_ROOT))
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig,T64CSHybrid
    torch.set_num_threads(2)
    torch.manual_seed(20261103)
    cfg=T64CSConfig(vocab_size=WIDTH,d_model=64,n_heads=2,
        n_kv_heads=1,head_dim=32,max_seq_len=128,n_physical_layers=1,
        loops=2,shared_ffn_hidden=128,num_experts=2,
        expert_ffn_hidden=64,top_k=1,use_moe=False,use_engram=False,
        head_rank=32,head_tied_input=False)
    model=T64CSHybrid(cfg).cpu()
    model.train()
    param_count=sum(p.numel() for p in model.parameters())
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.0005)
    a=tokens.index(IDS["assistant"])
    seq=tokens[:-1]
    targets=[tokens[i+1] if i>=a else -100 for i in range(len(seq))]
    if any(t in (-100,) for t in targets[a:]) or not all(
          x in targets for x in (IDS["think_start"],IDS["think_end"],IDS["eot"],IDS["eos"])):
        raise RuntimeError("Assistant native control supervision labels missing")
    x=torch.tensor([seq],dtype=torch.long)
    y=torch.tensor([targets],dtype=torch.long)
    first=next(model.parameters())
    before=first.detach().clone()
    optimizer.zero_grad(set_to_none=True)
    logits,_=model(x)
    if tuple(logits.shape)!=(1,len(seq),WIDTH):
        raise RuntimeError("Native output head dimension incorrect")
    logits.retain_grad()
    loss=F.cross_entropy(logits.float().reshape(-1,WIDTH),
                         y.reshape(-1),ignore_index=-100)
    if not torch.isfinite(loss):
        raise RuntimeError("Student ASCII native control CE loss not finite")
    loss.backward()
    gradients={}
    for special in ("think_start","think_end","eot","eos"):
        idx=IDS[special]
        at=(y[0]==idx).nonzero(as_tuple=True)[0].tolist()
        norm=sum(abs(float(logits.grad[0,pos,idx])) for pos in at)
        if not at or norm<=0:
            raise RuntimeError(f"Actual source student output head has no gradient for {special}")
        gradients[special]={"positions":at,"sum_abs_logit_gradient":norm}
    if not all(torch.isfinite(p.grad).all().item()
               for p in model.parameters() if p.grad is not None):
        raise RuntimeError("Nonfinite student native control optimizer gradients")
    optimizer.step()
    if torch.equal(before,first.detach()):
        raise RuntimeError("No actual native 16K output-head model weight change")
    report={
      "schema":"sco396-new-ASCII16K-native-BOS-EOS-EOT-role-think-CPU-model-integration-v1",
      "student_tokenizer_SHA256":sha(args.tokenizer),
      "source_manifest_SHA256":sha(args.manifest),
      "student_output_head_vocab_rows":WIDTH,
      "model_class":"real T64CSHybrid integration geometry",
      "model_geometry":asdict(cfg),
      "model_parameter_count":param_count,
      "typed_student_native_control_IDs":IDS,
      "student_message_tokens":len(tokens),
      "student_role_assistant_prefix_index":a,
      "assistant_only_supervised_positions":sum(t!=-100 for t in targets),
      "true_native_BOS_count":tokens.count(IDS["bos"]),
      "true_native_EOT_count":tokens.count(IDS["eot"]),
      "true_native_EOS_count":tokens.count(IDS["eos"]),
      "true_native_think_boundary_count":
        tokens.count(IDS["think_start"])+tokens.count(IDS["think_end"]),
      "positive_native_control_logit_gradients":gradients,
      "supervised_CE_nats_per_target":float(loss.detach()),
      "actual_model_parameter_update":True,
      "student_model_weights_saved_or_promoted":False,
      "English_generation_quality_proven":False,
      "no_raw_UTF8_coverage_needed":True,
      "new_student_nonASCII_byte_base_tokens":0,
      "student_BPE_ASCII_base_count":len(bases),
      "student_control_only_no_teacher_token_ID_runtime":True,
      "physical_N64_binary_compiled":False,
      "GPU_used":False,
      "orig_sources_unmodified":True,
    }
    args.out.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print("SCO396_ASCII_STUDENT_HEAD_NATIVE_CONTROLS_GRADIENTS_OK",json.dumps({
        "model_params":param_count,"vocab":WIDTH,
        "native_controls":len(IDS),
        "assistant_positions":report["assistant_only_supervised_positions"],
        "EOT_grad":gradients["eot"]["sum_abs_logit_gradient"],
        "EOS_grad":gradients["eos"]["sum_abs_logit_gradient"],
        "loss":report["supervised_CE_nats_per_target"],
        "receipt_SHA256":sha(args.out),
    },sort_keys=True),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
if __name__=="__main__":main()

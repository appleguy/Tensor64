#!/usr/bin/env python3
"""Private external-source-family model NLL probe on three SHA-pinned Pan Docs.

No raw copyrighted text or token IDs enter git reports. Sources pre-existed
the training runs, are from a separately declared source family, and are NOT
included as an extra training stream. This is useful out-of-family evidence,
but full upstream FineWeb near-duplicate exclusion is not proven.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.t64_quality.eval_persona_quality import load_tokenizer
from experiments.t64_quality.t64cs_hybrid import T64CSHybrid,T64CSConfig
from experiments.t64_quality.probe_ultra_engram_gain_curve import GainScaledEngram
from experiments.t64_quality.ultra_architecture_sweep import sha

ROOT=Path("/Volumes/NVM/Tensor64-Private/working/t64-corpus/cc0_pandocs_pilot_20261011")
LOCK=Path(__file__).resolve().parents[2]/"training_material/source_manifests/pandocs_cc0_pilot.lock.json"
QUEUE=Path(__file__).resolve().parents[2]/"docs/research_notes/2026-10-11_matched_kv_train_queue_v1.json"
MAC_12K=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/mature_control_20261012_v1")
FOLLOWON=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/architecture_followon_v1_20261012")
EXPECTED_TOKENIZER_SHA="1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"
SOURCES={"pan_oam":"OAM.md","pan_palettes":"Palettes.md","pan_tile_data":"Tile_Data.md"}
CHECKPOINTS={
 "A2_12k":MAC_12K/"study12k_A2_recur3_shared",
 "E1_12k":MAC_12K/"study12k_E1_engram_shared",
 "M3_12k":MAC_12K/"study12k_M3_moe_top2_routetied",
 "F1_hybrid_12k":FOLLOWON/"study_F1_hybrid_top1_cap15_control",
 "F2_hybrid_12k":FOLLOWON/"study_F2_hybrid_top1_cap3"
}

def pinned_docs(root:Path,lock:Path,tokenizer,seq:int):
 if seq<16 or seq>256:raise ValueError("invalid sequence length")
 locked=json.loads(lock.read_text())
 sha_by_id={row["source_id"]:row["artifact_sha256"] for row in locked["identities"]}
 if set(sha_by_id)!=set(SOURCES):raise ValueError("unknown source IDs in manifest lock")
 groups={}
 for sid,name in SOURCES.items():
    p=root/"raw"/name
    if not p.is_file() or p.is_symlink() or sha(p)!=sha_by_id[sid]:
        raise ValueError("external evidence source bytes do not match pinned manifest: "+sid)
    ids=tokenizer(p.read_text(encoding="utf8"),add_special_tokens=False)["input_ids"]
    rows=[]
    for off in range(0,len(ids)-seq-3,seq):
        block=ids[off:off+seq+3]
        if len(block)!=seq+3:break
        # EOS is not inserted between windows, so every sample is within one document.
        rows.append((block[2:-1],block[3:],block[:2]))
    if len(rows)<2:raise RuntimeError("source too short for evaluation: "+sid)
    groups[sid]=rows
 return groups,sha(lock)

def checkpoint(path:Path):
 rec=json.loads((path/"training_launch_receipt.json").read_text())
 pt=path/"final.pt"
 if pt.is_symlink() or rec.get("status")!="FINISHED_EXIT_0" or sha(pt)!=rec.get("final.pt_sha256"):
    raise ValueError("unverified checkpoint "+str(path))
 ck=torch.load(pt,map_location="cpu",weights_only=True)
 if ck.get("step")!=12000 or not ck.get("qat_enabled"):
    raise RuntimeError("matched mature checkpoint was not complete + QAT")
 cfg=T64CSConfig(**ck["arch_config"])
 model=T64CSHybrid(cfg)
 model.load_state_dict(ck["model_state_dict"],strict=True)
 model.eval()
 model.enable_qat(True)
 return model,ck,rec

def evaluate(model,groups,*,gain=1.,device="cpu"):
 mem=model.engram
 if mem is not None:
    model.engram=GainScaledEngram(mem,gain)
 by={}
 try:
    with torch.no_grad():
     for sid,rows in groups.items():
        nll=0.;tokens=0
        for start in range(0,len(rows),4):
            chunk=rows[start:start+4]
            xt=torch.tensor([x for x,_,_ in chunk],dtype=torch.long,device=device)
            yt=torch.tensor([y for _,y,_ in chunk],dtype=torch.long,device=device)
            lt=torch.tensor([left for _,_,left in chunk],dtype=torch.long,device=device)
            logits,_=model(xt,left_ctx=lt)
            loss=F.cross_entropy(logits.float().reshape(-1,logits.size(-1)),yt.reshape(-1),reduction="sum")
            nll+=float(loss);tokens+=yt.numel()
        by[sid]=dict(nll=round(nll/tokens,6),evaluated_tokens=tokens,windows=len(rows))
 finally:
    model.engram=mem
 total=sum(v["evaluated_tokens"] for v in by.values())
 avg=sum(v["nll"]*v["evaluated_tokens"] for v in by.values())/total
 return dict(microaverage_nll=round(avg,6),by_source=by)

def run(args):
 if args.output.exists() or args.output.is_symlink():
    raise RuntimeError("create-only output occupied")
 q=json.loads(QUEUE.read_text())
 a=q["jobs"][0]["trainer_argv"]
 data=Path(a[a.index("--data-dir")+1])
 tokpath=data/"tokenizer"/"tokenizer.json"
 if not tokpath.is_file() or sha(tokpath)!=EXPECTED_TOKENIZER_SHA:raise RuntimeError("tokenizer bytes changed")
 tokenizer=load_tokenizer(str(data/"tokenizer"))
 groups,locksha=pinned_docs(args.root,args.lock,tokenizer,args.seq)
 torch.set_num_threads(4)
 result={
  "schema":"t64-source-family-out-of-training-mixture-validation-v1",
  "private_only":True,"release_authorized":False,"fully_independent_web_corpus_proven":False,
  "heldout_provenance_note":"CC0 Pan Docs local pilot raw bytes SHA-pinned; not deliberately included in declared training mixture. FineWeb near duplicate/source contamination NOT excluded.",
  "era_warning":"modern Pan Docs markdown wording not individually certified pre-2002",
  "tokenizer_sha256":EXPECTED_TOKENIZER_SHA,"source_lock_sha256":locksha,
  "training_queue_sha256":sha(QUEUE),
  "evaluation_only":True,"source_text_and_token_ids_redacted":True,
  "models":[]
 }
 for name in args.models:
    directory=CHECKPOINTS[name]
    if not directory.is_dir() or directory.is_symlink():
        raise RuntimeError("checkpoint dir absent/unsafe "+name)
    model,chk,rec=checkpoint(directory)
    report=dict(name=name,trained_steps=chk["step"],training_tokens=chk["tokens_seen"],
                checkpoint_sha256=rec["final.pt_sha256"],use_engram=model.cfg.use_engram,
                num_parameters=sum(p.numel() for p in model.parameters()))
    gains=[0.0,1.0] if model.cfg.use_engram else [1.0]
    for gain in gains:
        report["gain_"+str(gain)]=evaluate(model,groups,gain=gain)
        print("PANDOCS",name,"gain",gain,report["gain_"+str(gain)]["microaverage_nll"],flush=True)
    result["models"].append(report)
 with args.output.open("x") as f:
    json.dump(result,f,sort_keys=True,indent=2);f.write("\n")

def main():
 parser=argparse.ArgumentParser()
 parser.add_argument("--root",type=Path,default=ROOT)
 parser.add_argument("--lock",type=Path,default=LOCK)
 parser.add_argument("--output",type=Path,required=True)
 parser.add_argument("--seq",type=int,default=128)
 parser.add_argument("--models",nargs="+",choices=CHECKPOINTS,default=["A2_12k","F1_hybrid_12k","F2_hybrid_12k"])
 a=parser.parse_args();run(a)
if __name__=="__main__":main()

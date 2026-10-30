#!/usr/bin/env python3
"""SCO-301 FP32-master curriculum-mixture healing. Versioned successor of live v3.
Only a hash-pinned private mixture schedule can supply training gradients.
The disjoint, identical inner-development set is scored without gradients.
No Stage A/B, lockbox, persona, paid inference or extra model slots.
"""
from __future__ import annotations
import argparse, datetime as dt, hashlib, json, math, os, random, statistics, sys, time
from pathlib import Path
from typing import Any
try:
    from . import lfm25_vocab16k_heal_train_v2 as v2
    from . import lfm25_vocab16k_heal_train_v1 as v1
    from . import lfm25_base_vocab16k_heal_v1 as heal
    from . import lfm25_16k_curriculum_mix_v1 as mix
except ImportError:
    import lfm25_vocab16k_heal_train_v2 as v2
    import lfm25_vocab16k_heal_train_v1 as v1
    import lfm25_base_vocab16k_heal_v1 as heal
    import lfm25_16k_curriculum_mix_v1 as mix

SPLIT_SHA = "467aac36a082f244c425a86a9ede0255109c7bbf990affbb55c96dff4dd9d0bb"
SUPERVISOR_SHA = "98cb0efe4f60f604ec95808e1b165a12103ee52123357d3cb2456a674e5136f7"
LABEL = "UNCLEAN"
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def utc():
    return dt.datetime.now(dt.timezone.utc)
def atom_json(path,obj):
    p=Path(path); tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str)+"\n",encoding="utf-8")
    os.replace(tmp,p)
def require(cond,why):
    if not cond: raise ValueError(why)

def partition(rows,split_path):
    split_path=Path(split_path)
    require(split_path.is_file() and not split_path.is_symlink(),"inner split missing or unsafe")
    require(digest(split_path)==SPLIT_SHA,"inner split bytes changed")
    split=json.loads(split_path.read_text(encoding="utf-8"))
    require(split.get("schema")=="tensor64-sco301-inner-split-v1" and
            split.get("parent_train_manifest_sha256")==v2.TRAIN_MANIFEST_SHA256 and
            str(split.get("lockbox_access","")).startswith("none"),"inner split role/parent invalid")
    key_rows={r["item_key_sha256"]:r for r in rows}
    require(len(key_rows)==222,"full train parent count changed")
    groups=[]; keys=set(); hashes=[]
    for name,expected in (("optimization",200),("validation",22)):
        subset=split[name]
        require(len(subset)==expected,"inner subset count changed")
        ids=set()
        for item in subset:
            key=item["item_key_sha256"]
            require(key not in keys and key in key_rows,"unrecognized/duplicate split item")
            r=key_rows[key]
            require(item["normalized_sha256"]==r["content_sha256"] and
                    item["utf8_bytes"]==r["utf8_bytes"],"split item no longer matches verified bytes")
            ids.add(key); keys.add(key)
        subset_rows=[r for r in rows if r["item_key_sha256"] in ids]
        hashes.append({r["content_sha256"] for r in subset_rows})
        groups.append(subset_rows)
    require(len(keys)==222 and not (hashes[0]&hashes[1]),"train/development overlap")
    return groups[0],groups[1]

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("model_dir","train_root","train_manifest","tokenizer_json","inner_split","output",
              "admitted_receipt","admitted_receipt_sha256","until_utc"):
        p.add_argument("--"+k.replace("_","-"),required=True)
    p.add_argument("--schedule-root",type=Path,required=True)
    p.add_argument("--schedule-receipt-sha256",required=True)
    p.add_argument("--arm",choices=tuple(mix.ARMS),required=True)
    p.add_argument("--train-manifest-sha256",default=v2.TRAIN_MANIFEST_SHA256)
    p.add_argument("--sequence-length",type=int,default=128)
    p.add_argument("--max-steps",type=int,default=150000)
    p.add_argument("--seed",type=int,default=20261030)
    p.add_argument("--learning-rate",type=float,default=1e-5)
    p.add_argument("--grad-clip",type=float,default=1.0)
    p.add_argument("--row-relative-cap",type=float,default=.01)
    p.add_argument("--eval-every",type=int,default=1000)
    args=p.parse_args(argv)
    for k in ("model_dir","train_root","train_manifest","tokenizer_json","inner_split","output","admitted_receipt"):
        setattr(args,k,Path(getattr(args,k)))
    require(args.train_manifest_sha256==v2.TRAIN_MANIFEST_SHA256,"wrong immutable train lineage")
    until=dt.datetime.fromisoformat(args.until_utc.replace("Z","+00:00"))
    require(until.tzinfo is not None and until>utc(),"end time must be future offset-aware")
    require(args.max_steps>=100 and args.eval_every>=100 and
            0<args.learning_rate<=2e-4 and 0<args.row_relative_cap<=.05 and
            args.sequence_length in (64,128),"unsupported training hyperparameters")
    require(not args.output.exists() and args.output.parent.is_dir(),"output must be create-only under existing directory")
    require(os.environ.get("T64_WRX_EXPECTED_SUPERVISOR_SHA256","").lower()==SUPERVISOR_SHA,
            "SCO301 supervisor source pin changed")
    gate=heal.verify_cuda_gate(args.admitted_receipt,args.admitted_receipt_sha256,"cuda:0",
                               expected_issue_id="SCO-301")
    initial=v1.validate_initial_checkpoint(args.model_dir)
    v2._validate_model_specials(args.model_dir)
    data,rows=v1.validate_train_inputs(args.train_manifest,args.train_root,
                                      args.train_manifest_sha256,args.tokenizer_json)
    train,dev=partition(rows,args.inner_split)
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(args.tokenizer_json))
    train_blocks,dev_blocks,mixture_receipt=mix.load_compiled_arm(
        args.schedule_root,args.arm,args.schedule_receipt_sha256)
    require(mixture_receipt["sequence_length"]==args.sequence_length,
            "compiled schedule has a different 16K context length")
    require(args.max_steps==len(train_blocks),
            "optimizer steps must equal the compiled one-pass schedule length")
    require(all(b["bucket"]!="persona" for b in train_blocks+dev_blocks),
            "persona never belongs in vocabulary healing")
    def get_stats(blocks):
        return {"blocks_per_epoch":len(blocks),
                "input_tokens_per_epoch":sum(len(b["input_ids"]) for b in blocks),
                "target_tokens_per_epoch":sum(b["target_tokens"] for b in blocks),
                "eos_target_tokens_per_epoch":sum(b["eos_target_tokens"] for b in blocks),
                "target_positions_by_bucket":{k:sum(b["target_tokens"] for b in blocks if b["bucket"]==k)
                                             for k in mix.BUCKETS}}
    train_stats,dev_stats=get_stats(train_blocks),get_stats(dev_blocks)
    require(train_stats["target_tokens_per_epoch"]==mixture_receipt["budget"],
            "compiled supervised target budget differs from training quota")
    require(train_blocks and dev_blocks and train_stats["eos_target_tokens_per_epoch"]>0,
            "no training/dev blocks or EOS targets")
    gate=heal.verify_cuda_gate(args.admitted_receipt,args.admitted_receipt_sha256,"cuda:0",
                               expected_issue_id="SCO-301")
    import torch
    from transformers import Adafactor, AutoModelForCausalLM
    from safetensors.torch import save_file
    require(torch.cuda.device_count()==1 and torch.cuda.get_device_name(0).find("4090")>=0,
            "admitted single GPU must be RTX 4090")
    torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    model=AutoModelForCausalLM.from_pretrained(str(args.model_dir),local_files_only=True,
                                torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,device_map="cuda:0")
    require(model.__class__.__name__=="Lfm2MoeForCausalLM","incorrect model architecture")
    weight,n=v1.enable_only_tied_vocab_parameter(model)
    require(n==33554432 and model.get_output_embeddings().weight is weight,
            "input/output tied vocabulary identity changed")
    # Actual FP32 *parameter*, not BF16 weight + quantized updates.
    weight.data=weight.data.to(torch.float32)
    require(weight.dtype==torch.float32 and model.get_output_embeddings().weight is weight,
            "FP32 master/table tie broken")
    initial_weight=weight.detach().clone()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.config.use_cache=False;model.eval()
    optimizer=Adafactor([weight],lr=args.learning_rate,scale_parameter=False,
                        relative_step=False,warmup_init=False,weight_decay=0)
    ids=list(range(len(train_blocks)));rng=random.Random(args.seed);rng.shuffle(ids)
    args.output.mkdir(mode=0o700)
    progress=args.output/"progress.jsonl"
    best_loss=float("inf");best_at=None;patience=0;steps=0;examples=0;lr_scale=1.0
    end_reason="clock";history=[];started=time.monotonic()
    # Validate only actual held-out train-role inner development: no Stage A/Stage B.
    def evaluate():
        weighted=0.;count=0; eos=0
        with torch.no_grad():
            for block in dev_blocks:
                t=torch.tensor([block["input_ids"]],device="cuda:0",dtype=torch.long)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    out=model(input_ids=t,labels=t,use_cache=False)
                require(bool(torch.isfinite(out.loss)),"nonfinite dev loss")
                weighted += float(out.loss.float().item()) * block["target_tokens"]
                count += block["target_tokens"];eos+=block["eos_target_tokens"]
        require(count>0,"zero dev targets")
        return weighted/count,count,eos
    def save_checkpoint(step,dev_loss,reason):
        # Freeze a safe create-only progress checkpoint, with explicit lineage.
        dst=args.output/f"checkpoint-{step:06d}"
        dst.mkdir()
        file=dst/"tied_vocab_embedding.safetensors"
        save_file({"tied_vocab_embedding.weight":weight.detach().to("cpu").contiguous()},
                  str(file),metadata={"label":LABEL,"schema":"sco301-v3-fp32"})
        atom_json(dst/"receipt.json",{"step":step,"dev_loss":dev_loss,"reason":reason,
            "overlay_sha256":digest(file),"split_sha256":SPLIT_SHA,
            "curriculum_arm":args.arm,
            "compiled_schedule_receipt_sha256":args.schedule_receipt_sha256,
            "source_model_sha256":initial["manifest_sha256"],"optimizer":"FP32 Adafactor",
            "admitted_receipt_sha256":gate["admitted_receipt_sha256"],
            "clock":utc().isoformat(),"training_data":"200 inner optimization, 22 inner dev, UNCLEAN"})
    with progress.open("x",encoding="utf-8",buffering=1) as log:
        dev_loss,dc,de=evaluate()
        save_checkpoint(0,dev_loss,"step-zero")
        best_loss=dev_loss;best_at=0
        log.write(json.dumps({"kind":"initial","dev_loss":dev_loss,"dev_targets":dc,"dev_eos":de,
                              "clock":utc().isoformat(),"train":train_stats,"dev":dev_stats})+"\n")
        while steps<args.max_steps:
            if utc()>=until:
                end_reason="past_requested_11am";break
            if steps and steps%len(ids)==0:rng.shuffle(ids)
            block=train_blocks[ids[steps%len(ids)]]
            t=torch.tensor([block["input_ids"]],device="cuda:0",dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=model(input_ids=t,labels=t,use_cache=False).loss
            require(bool(torch.isfinite(loss)),f"nonfinite loss step {steps}")
            loss.backward()
            require(weight.grad is not None and bool(torch.isfinite(weight.grad).all()),"bad master gradient")
            gradnorm=float(torch.nn.utils.clip_grad_norm_([weight],args.grad_clip))
            # Harm-reducing step-size decay across hours; never reinitialize weights.
            decay=max(.10,.5*(1+math.cos(math.pi*min(1,steps/75000))))
            optimizer.param_groups[0]["lr"]=args.learning_rate*decay*lr_scale
            optimizer.step()
            v2.project_row_trust_region(weight,initial_weight,args.row_relative_cap)
            steps+=1;examples+=block["target_tokens"]
            if steps%100==0:
                log.write(json.dumps({"kind":"train","step":steps,"loss":float(loss.detach().float()),
                    "gradient_l2":gradnorm,"target_exposures":examples,"lr":optimizer.param_groups[0]["lr"],
                    "clock":utc().isoformat()},sort_keys=True)+"\n")
            if steps%args.eval_every==0:
                dev_loss,dc,de=evaluate()
                is_best=dev_loss<best_loss-0.0001
                if is_best:
                    best_loss=dev_loss;best_at=steps;patience=0
                    save_checkpoint(steps,dev_loss,"best_inner_dev")
                else:
                    patience+=1
                if steps in (1000,3000,10000,30000) and not is_best:
                    save_checkpoint(steps,dev_loss,"milestone_not_promoted")
                history.append({"step":steps,"dev_loss":dev_loss,"best":is_best})
                log.write(json.dumps({"kind":"dev","step":steps,"dev_loss":dev_loss,
                    "best_dev_loss":best_loss,"best_step":best_at,"patience":patience,
                    "clock":utc().isoformat()},sort_keys=True)+"\n")
                if patience>=5:
                    # No blind runaway training on a repeatedly overfitting tiny corpus:
                    # restore best and halve LR, keeping time available for fresh exploration.
                    best_file=args.output/f"checkpoint-{best_at:06d}"/"tied_vocab_embedding.safetensors"
                    from safetensors.torch import load_file
                    with torch.no_grad():
                        weight.copy_(load_file(str(best_file),device="cpu")["tied_vocab_embedding.weight"].to(weight.device))
                    lr_scale*=.5
                    patience=0
                    log.write(json.dumps({"kind":"restore_best","step":steps,
                        "restored_step":best_at,"clock":utc().isoformat()})+"\n")
        else:end_reason="max_steps"
    final_dev,_,_=evaluate()
    if not (args.output/f"checkpoint-{steps:06d}").exists():
        save_checkpoint(steps,final_dev,"clock_exit_"+end_reason)
    atom_json(args.output/"FINAL.json",{"schema":"sco301-v4-fp32-matched-curriculum","label":LABEL,
        "steps":steps,"final_dev_loss":final_dev,"best_dev_loss":best_loss,"best_step":best_at,
        "curriculum_arm":args.arm,"compiled_schedule_receipt_sha256":args.schedule_receipt_sha256,
        "compiled_train_schedule_sha256":mixture_receipt["status_by_arm"][args.arm]["schedule_sha256"],
        "compiled_dev_schedule_sha256":mixture_receipt["inner_dev_schedule_sha256"],
        "realized_bucket_target_positions":train_stats["target_positions_by_bucket"],
        "end_reason":end_reason,"ended_utc":utc().isoformat(),"until_utc":until.isoformat(),
        "elapsed_seconds":time.monotonic()-started,"target_exposures":examples,
        "gpu_peak_reserved_bytes":torch.cuda.max_memory_reserved(0),
        "initial_checkpoint_sha256":initial["manifest_sha256"],"inner_split_sha256":SPLIT_SHA,
        "admission_sha256":gate["admitted_receipt_sha256"],"history":history,
        "training_scope":"FP32 tied vocab, frozen trunk; no outer selection or locked roles",
        "quality_claim":"Unclean inner-development only; not promoted without independent score"})
    print(json.dumps({"steps":steps,"end_reason":end_reason,"best_step":best_at,
        "best_dev_loss":best_loss,"final_dev_loss":final_dev},sort_keys=True),flush=True)
    return 0
def validate_schedule_only(argv=None):
    """CPU-only v4 consumer check, bypassing ALL CUDA and model-loading paths."""
    p=argparse.ArgumentParser(description="SCO-301 v4 mixture schedule preflight (CPU)")
    p.add_argument("--validate-schedule-only",action="store_true",required=True)
    p.add_argument("--schedule-root",type=Path,required=True)
    p.add_argument("--schedule-receipt-sha256",required=True)
    p.add_argument("--arm",required=True,choices=tuple(mix.ARMS))
    p.add_argument("--tokenizer-json",type=Path,required=True)
    p.add_argument("--sequence-length",type=int,required=True)
    p.add_argument("--max-steps",type=int,required=True)
    a=p.parse_args(argv)
    require(v1.sha256_file(a.tokenizer_json)==mix.TOKENIZER_SHA,
            "pinned 16K tokenizer changed")
    train,dev,receipt=mix.load_compiled_arm(
        a.schedule_root,a.arm,a.schedule_receipt_sha256)
    require(a.sequence_length==receipt["sequence_length"] and
            a.max_steps==len(train) and len(dev)>0,
            "v4 training steps/context/dev mismatched compiled schedule")
    require(sum(b["target_tokens"] for b in train)==receipt["budget"],
            "v4 compiled target count mismatch")
    print(json.dumps({"schema":"sco301-v4-CPU-preflight","arm":a.arm,
       "target_positions":receipt["budget"],"training_blocks":len(train),
       "development_blocks":len(dev),
       "training_eos":sum(b["eos_target_tokens"] for b in train),
       "development_eos":sum(b["eos_target_tokens"] for b in dev),
       "schedule_receipt_sha256":a.schedule_receipt_sha256,
       "gpu_access":False,"model_loaded":False},sort_keys=True))
    return 0

if __name__=="__main__":
    if "--validate-schedule-only" in sys.argv:
        raise SystemExit(validate_schedule_only(sys.argv[1:]))
    try:raise SystemExit(main())
    except Exception as e:
        print(f"V3 ERROR {type(e).__name__}: {e}",file=sys.stderr,flush=True);raise

#!/usr/bin/env python3
"""SCO-396 matched GPU2 native-Windows CE-only versus REAL byte-KD canary.

Both arms:
  * model from identical saved INITIAL weights, fresh AdamW optimizer,
  * same 4 source-pinned eligible TRAIN examples and source-family INNER_DEV,
  * same seed, order, 16K student tokenizer and total raw UTF-8 bytes,
  * same MoE/Engram/INT4-QAT model, model forward and complete 258-event
    student projection/KD loss computation (CE control coefficient zero),
  * same number of training steps and exact assistant-only CE/EOS0 masks.

KD arm applies positive gradient from FOUR real teacher 98,304-class next-
native-token original-model distributions at independently verified exact
visible UTF-8 assistant-prefix positions and the original source roles.
Source teacher uses dedicated native BOS/EOT controls while the historical
student encodes their literal visible bytes: native control-ID semantic
equivalence and exact multi-native-token continuation remain unqualified.
No teacher tokenizer/head/projection or added weights run on the N64.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import time

import gpu_projection as admission
import gpu2_mellum_ce_canary as ce

MATCHED_REAL_TEACHER_SOURCE_SCHEMA="sco396-real-mellum-source-aligned-258-sft-train-only-v1"
TRAIN_TEACHER_SELECTION_SHA="7ca6dba9d2ebfc5a38d860bf06cc3ba23b43487efce06061f050f4a94b8d6de1"
SELECTED_STUDENT_SHA=ce.TOKENIZER_SHA
STUDENT_FIRSTBYTE_MAP_SHA="ecf65ca251191d1f1278f79f0bdca5a7bff224f8017d69df6be311b1b7b4e0c4"
KD_MODULE_SHA="37eefc1da65fc14900475faf2b83565696a73045bd41c2fd384cee403912c4eb"
SEQ=192
VOCAB=16384
EOS=0
PAD=1
TRAIN_STEPS=4
KD_WEIGHT=0.25
MAX_WALL_S=240
SOURCE_GROUPS=("smol-magpie-ultra-short","smol-contraints")
INNER_DEV_GROUP="openhermes-50k"

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):digest.update(b)
    return digest.hexdigest()

def save_once(path,value):
    with path.open("x",encoding="utf-8") as f:
        json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")

def choose_source_rows(source_path,expected_sha,student_file,student_map_path,source_summary):
    summary=json.loads(source_summary.read_text(encoding="utf-8"))
    if (summary.get("schema")!="sco396-real-mellum-original-TRAIN-4x98k-complete-head-v1" or
        summary.get("private_train_teacher_events_SHA256")!=expected_sha or
        summary.get("source_selected_train_count")!=4 or
        summary.get("source_distinct_inner_dev_count")!=4 or
        not summary.get("all_source_heads_full_98304_without_topK") or
        not summary.get("exact_rendered_prefix_visible_UTF8_bytes_match_student_encoder") or
        not summary.get("gpu_all_layers_offloaded") or
        summary.get("cpu_model_weight_buffer_mib",1)>0.1):
        raise RuntimeError("Native teacher original source summary proof or full GPU residency missing")
    if sha(source_path)!=expected_sha:
        raise RuntimeError("Actual scored original TRAIN teacher rows have changed")
    if sha(student_file)!=SELECTED_STUDENT_SHA or sha(student_map_path)!=STUDENT_FIRSTBYTE_MAP_SHA:
        raise RuntimeError("Original student 16K/firstbyte map source SHA drift")
    doc=json.loads(source_path.read_text(encoding="utf-8"))
    if doc.get("schema")!=MATCHED_REAL_TEACHER_SOURCE_SCHEMA:
        raise ValueError("Unqualified original teacher TRAIN scorer input")
    tr=doc.get("train")
    dev=doc.get("inner_dev")
    if (not isinstance(tr,list) or len(tr)!=4 or
        not isinstance(dev,list) or len(dev)!=4 or
        doc.get("original_selection_file_sha256")!=TRAIN_TEACHER_SELECTION_SHA or
        doc.get("source_teacher_tokenizer_sha256")!="58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a" or
        doc.get("original_selected_student_tokenizer_sha256")!=SELECTED_STUDENT_SHA):
        raise ValueError("Original TRAIN role, teacher/student source provenance not valid")
    if {x["source"] for x in tr}!=set(SOURCE_GROUPS) or {x["source"] for x in dev}!={INNER_DEV_GROUP}:
        raise ValueError("Original TRAIN and INNER_DEV source-family separation changed")
    if len({x["digest"] for x in tr+dev})!=8:
        raise ValueError("Duplicate TRAIN/DEV source answer digest")
    from tokenizers import Tokenizer
    student=Tokenizer.from_file(str(student_file))
    if student.get_vocab_size(with_added_tokens=True)!=VOCAB:
        raise RuntimeError("Student vocab width differs from original 16,384")
    rawmap=student_map_path.read_bytes()
    native=struct.unpack("<16384H",rawmap)
    if len(native)!=VOCAB or native[0]!=256 or native[1]!=257 or set(native[2:])!=set(range(256)):
        raise RuntimeError("Wrong Mellum student native firstbyte event map")
    def dataset_row(src,role):
        prompt=src["teacher_official_prompt"]
        answer=src["answer"]
        aligned=src["alignment"]
        if src.get("role")!=role or src["source"] not in (SOURCE_GROUPS if role=="TRAIN" else (INNER_DEV_GROUP,)):
            raise ValueError("Unqualified original source role label")
        if hashlib.sha256((src["user"]+"\0"+answer).encode("utf-8")).hexdigest()!=src["digest"]:
            raise ValueError("Source original answer/user digest drift")
        if (not isinstance(prompt,str) or
            not prompt.startswith("<|im_start|>user\n") or
            not prompt.endswith("<|im_start|>assistant\n") or
            not aligned.get("exact_teacher_student_visible_prefix_bytes") or
            not aligned.get("teacher_model_role_control_tokens_parse_as_special") or
            not aligned.get("student_role_delimiters_encoded_as_ordinary_bytes") or
            aligned.get("student_dedicated_role_control_semantics_qualified") or
            aligned.get("visible_assistant_answer_prefix_scored_raw_bytes")!=0 or
            aligned.get("teacher_native_role_start27_count",0)<2 or
            aligned.get("teacher_native_role_end28_count",0)<1 or
            hashlib.sha256(prompt.encode("utf-8")).hexdigest()!=aligned["teacher_prompt_raw_byte_sha256"]):
            raise ValueError("Original Mellum teacher/student official prompt visible byte/role proof failed")
        if (not answer or not answer.isascii() or answer in prompt or
            src["answer_utf8_bytes"]!=len(answer.encode("utf-8"))):
            raise ValueError("TRAIN answer changed or leaked into teacher prefix")
        pids=student.encode(prompt,add_special_tokens=False).ids
        aids=student.encode(answer,add_special_tokens=False).ids
        if (not pids or not aids or
            any(not 2<=t<VOCAB for t in pids+aids) or
            student.decode(pids+aids,skip_special_tokens=False)!=prompt+answer or
            hashlib.sha256(student.decode(pids,skip_special_tokens=False).encode("utf-8")).hexdigest()!=
                 aligned["student_decoded_prompt_raw_byte_sha256"]):
            raise ValueError("Student byte-prefix reconstruction or 16K native ID geometry invalid")
        toks=pids+aids+[EOS]
        if len(toks)-1>SEQ:
            raise ValueError(f"Source pinned TRAIN/DEV no longer fits seq={SEQ}")
        first=len(pids)-1
        x=toks[:-1]+[PAD]*(SEQ-(len(toks)-1))
        y=[-100]*SEQ
        y[first:first+len(aids)+1]=aids+[EOS]
        if (sum(v!=-100 for v in y)!=len(aids)+1 or
            y[first]!=aids[0] or y[first+len(aids)]!=EOS or
            any(v==PAD for v in y if v!=-100)):
            raise RuntimeError("Student teacher-forcing assistant/EOS labels incorrect")
        if aligned["student_first_answer_byte"]!=answer.encode("utf-8")[0]:
            raise RuntimeError("First raw answer byte changed after teacher alignment")
        result={
            "sample_id":src["sample_id"],"source":src["source"],
            "role":role,"digest":src["digest"],"x":x,"y":y,
            "kd_target_position":first if role=="TRAIN" else None,
            "visible_prompt_sha256":aligned["teacher_prompt_raw_byte_sha256"],
            "assistant_original_bytes":len(answer.encode("utf-8")),
            "prompt_original_bytes":len(prompt.encode("utf-8")),
            "assistant_supervised_tokens":len(aids)+1,
            "teacher_role_special_student_role_byte_encoding":True,
            "native_student_role_semantics_not_equal_to_teacher":True,
        }
        if role=="TRAIN":
            q=src.get("teacher_258_normalized")
            if (not isinstance(q,list) or len(q)!=258 or
                any(not isinstance(v,(float,int)) or not math.isfinite(v) or v<0 for v in q) or
                abs(math.fsum(q)-1)>2e-6 or
                q[aligned["student_first_answer_byte"]]<=0):
                raise ValueError("Actual source-aligned teacher nextbyte/EOT probabilities invalid")
            if not (0<q[256]+q[257]<0.05):
                raise ValueError("Source teacher EOT and other control mass not eligible for ordinary-byte KD")
            result["teacher258"]=q
            result["source_original_98304_native_head_sha256"]=src["source_original_native_head_SHA256"]
            result["teacher_event258_SHA256"]=hashlib.sha256(struct.pack("<258f",*q)).hexdigest()
        return result
    result_train=[dataset_row(r,"TRAIN") for r in tr]
    result_dev=[dataset_row(r,"INNER_DEV") for r in dev]
    proof={
        "real_teacher_source_roles":{
            "train":{x["source"]:sum(y["source"]==x["source"] for y in result_train)
                    for x in result_train},
            "inner_dev":{INNER_DEV_GROUP:len(result_dev)}
        },
        "train_original_answer_bytes":sum(x["assistant_original_bytes"] for x in result_train),
        "train_total_prefix_utf8_bytes":sum(x["prompt_original_bytes"] for x in result_train),
        "dev_original_answer_bytes":sum(x["assistant_original_bytes"] for x in result_dev),
        "train_digest_set_SHA256":hashlib.sha256("\n".join(
            sorted(x["digest"] for x in result_train)).encode()).hexdigest(),
        "dev_digest_set_SHA256":hashlib.sha256("\n".join(
            sorted(x["digest"] for x in result_dev)).encode()).hexdigest(),
        "role_metadata_and_visible_bytes_match_teacher":True,
        "native_role_ID_semantics_not_proven_equivalent":True,
        "teacher_fullsource_nextbyte_event_rows":len(result_train),
        "source_original_im_start_ID":27,
        "source_original_im_end_EOT_ID":28,
        "source_original_endoftext_ID":0,
        "train_source_type":"previous private original TRAIN, not diagnostic/lockbox/C1",
        "semantic_decontamination_unqualified":True,
        "student_EOS0_separately_CE_supervised":True,
        "student_kd_positions":sum(x["kd_target_position"] is not None for x in result_train),
    }
    return result_train,result_dev,list(native),proof

def eval_ce(torch,model,items,device):
    import torch.nn.functional as F
    model.eval()
    total=0.
    count=0
    with torch.no_grad():
        for item in items:
            x=torch.tensor([item["x"]],dtype=torch.long,device=device)
            y=torch.tensor([item["y"]],dtype=torch.long,device=device)
            with model_bf16_autocast(device):
                logits,_=model(x)
            val=F.cross_entropy(logits.float().reshape(-1,VOCAB),
                    y.reshape(-1),ignore_index=-100,reduction="sum")
            if not torch.isfinite(val):
                raise RuntimeError("Nonfinite fixed source-family CE evaluation")
            total+=float(val.detach().cpu())
            count+=int((y!=-100).sum().item())
    model.train()
    return {"nats_per_supervised_student_token":round(total/count,7),
            "student_tokens":count,"example_count":len(items)}

def check_grad_groups(model):
    """Fail closed on missing/zero gradients in any active model component."""
    import torch
    counts={}
    for name,p in model.named_parameters():
        g=p.grad
        if g is None:
            continue
        if not bool(torch.isfinite(g).all().item()):
            raise RuntimeError("Nonfinite model parameter gradient: "+name)
        if not bool((g.abs()>0).any().item()):
            continue
        family=("engram" if "engram" in name else
                "experts" if "experts" in name else
                "router" if "routers" in name else
                "head" if "head" in name or "embedding" in name else
                "other")
        counts[family]=counts.get(family,0)+1
    if any(not counts.get(k) for k in ("engram","experts","router","head","other")):
        raise RuntimeError("CE or KD candidate lacks an active gradient component: "+str(counts))
    return counts

model_bf16_autocast=None

def run(args):
    if os.name!="nt":raise RuntimeError("Native Windows only")
    if args.out.exists():raise FileExistsError("Write-once matched CE/KD result directory exists")
    if args.steps!=TRAIN_STEPS:raise ValueError("Exactly four matched original source TRAIN steps")
    tr,dev,mp,roles=choose_source_rows(args.scored,args.scored_sha,args.student,args.map,args.scored_summary)
    if sha(args.loss_module)!=KD_MODULE_SHA:
        raise RuntimeError("Existing Tensor64 differentiable byte-KD source SHA drift")
    if not all(x["kd_target_position"] is not None for x in tr):
        raise ValueError("No eligible real source-aligned teacher KD positions")
    if args.preflight_only:
        print("SOURCE_ALIGNED_REAL_KD_TRAIN_PREFLIGHT_PASS",json.dumps({
            "source_rows":len(tr),"dev_rows":len(dev),
            "raw_train_answer_bytes":roles["train_original_answer_bytes"],
            "teacher_rows_eligible":roles["teacher_fullsource_nextbyte_event_rows"],
            "student_native_vocab":VOCAB,
            "teacher_kd_weight_requested":KD_WEIGHT,
            "native_role_ID_semantics_not_equivalent":True,
            "GPU2_training_not_started":True,
        },sort_keys=True),flush=True)
        return
    modules=ce.verify_model_snapshot()
    admission.GPU_INDEX=2
    admission.GPU_UUID=admission.GPU_UUIDS[2]
    ollama=ce.verify_idle_ollama()
    pre=admission.gpu_preflight()
    pre["idle_ollama_classification"]=ollama
    holder=f"t64-sco396-gpu2-matched-real-byteKD-{os.getpid()}"
    admission.atomic_lease("free",holder,"matched real source-aligned CE vs byte KD",
                           "SCO-396 gpu2 MoE32 Engram QAT two fixed arms")
    started=time.monotonic()
    failed=None
    receipt=None
    try:
        if not any(x.startswith(f"2\t{holder}\t") for x in
                   admission.LEASE.read_text(encoding="utf-8-sig").splitlines()):
            raise RuntimeError("Canonical GPU2 CAS holder readback failed")
        ce.ensure_ollama_still_idle(ollama)
        state=admission.gpu_state()
        busy,_=admission.other_compute_users()
        if state["uuid"]!=admission.GPU_UUID or busy or state["memory_used_mib"]>256:
            raise RuntimeError("GPU2 live device or process owner changed before compute")
        os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"]=admission.GPU_UUID
        import torch
        import torch.nn.functional as F
        sys.path.insert(0,str(ce.SNAPSHOT_ROOT))
        from experiments.t64_quality.t64cs_hybrid import (
            T64CSConfig,T64CSHybrid,bf16_autocast)
        import importlib.util
        module_spec=importlib.util.spec_from_file_location("t64_original_bytekd_module",str(args.loss_module))
        kdmod=importlib.util.module_from_spec(module_spec)
        sys.modules[module_spec.name]=kdmod
        module_spec.loader.exec_module(kdmod)
        if Path(sys.modules[T64CSHybrid.__module__].__file__).resolve().is_relative_to(ce.SNAPSHOT_ROOT) is False:
            raise RuntimeError("Shared nonpinned T64CS model module loaded")
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError("CUDA_GPU2 isolated device unavailable")
        devcuda=torch.device("cuda:0")
        torch.cuda.set_per_process_memory_fraction(.43,device=0)
        torch.set_num_threads(2)
        torch.manual_seed(20261103)
        random.seed(20261103)
        cfg=T64CSConfig(
           vocab_size=16384,d_model=512,
           n_heads=8,n_kv_heads=2,head_dim=64,
           max_seq_len=256,n_physical_layers=4,loops=4,
           shared_ffn_hidden=512,num_experts=32,
           expert_ffn_hidden=384,top_k=2,capacity_factor=1.5,
           use_moe=True,use_engram=True,
           engram_slots=131071,engram_dim=256,
           head_rank=128,head_tied_input=True,
           moe_route_source="current",
           moe_telemetry=False,
        )
        param_count=None
        order=sorted(range(len(tr)),key=lambda i:tr[i]["digest"])
        random.Random(20261103).shuffle(order)
        order_ids=[tr[i]["sample_id"] for i in order]
        order_hash=hashlib.sha256("\n".join(order_ids).encode()).hexdigest()
        args.out.mkdir(parents=True,mode=0o700)
        model0=T64CSHybrid(cfg).to(devcuda)
        model0.enable_qat(True)
        model0.collect_stats=False
        param_count=sum(p.numel() for p in model0.parameters())
        initial_path=args.out/"IDENTICAL_INITIAL_MODEL_PRIVATE.pt"
        torch.save({"state":model0.state_dict(),"config":asdict(cfg)},initial_path)
        initial_sha=sha(initial_path)
        del model0
        torch.cuda.empty_cache()
        # Both independent arms load the exact immutable initial weights file.
        src=torch.load(initial_path,map_location="cpu",weights_only=False)
        if src["config"]!=asdict(cfg):
            raise RuntimeError("Pinned initial config changed")
        global model_bf16_autocast
        model_bf16_autocast=bf16_autocast
        mapping=torch.tensor(mp,dtype=torch.long,device=devcuda)
        reports={}
        for arm,weight in (("ce_only",0.),("ce_plus_real_KD",KD_WEIGHT)):
            if time.monotonic()-started>MAX_WALL_S:
                raise TimeoutError("Matched experiment exceeded bound")
            model=T64CSHybrid(cfg).to(devcuda)
            model.load_state_dict(src["state"],strict=True)
            model.enable_qat(True)
            model.collect_stats=False
            model.train()
            for name,p in model.state_dict().items():
                if not torch.equal(p.detach().cpu(),src["state"][name]):
                    raise RuntimeError(f"Arms not identical at initial weight: {name}")
            optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01)
            before_dev=eval_ce(torch,model,dev,devcuda)
            before_train=eval_ce(torch,model,tr,devcuda)
            arm_start=time.monotonic()
            steps=[]
            for k,i in enumerate(order):
                item=tr[i]
                x=torch.tensor([item["x"]],dtype=torch.long,device=devcuda)
                y=torch.tensor([item["y"]],dtype=torch.long,device=devcuda)
                q=torch.tensor([item["teacher258"]],dtype=torch.float32,device=devcuda)
                pos=item["kd_target_position"]
                if not 0<=pos<SEQ or int(y[0,pos])<2:
                    raise RuntimeError("KD target incorrectly aligned to user/EOS/PAD")
                optimizer.zero_grad(set_to_none=True)
                with bf16_autocast(devcuda):
                    logits,aux=model(x)
                if logits.shape!=(1,SEQ,VOCAB):
                    raise RuntimeError("Wrong 16K original student output head")
                ce_loss=F.cross_entropy(logits.float().reshape(-1,VOCAB),
                                  y.reshape(-1),ignore_index=-100)
                if not torch.isfinite(ce_loss):
                    raise RuntimeError("CE source loss not finite")
                # Both arms ALWAYS execute same full 258-event teacher-driven
                # loss graph to match intended compute, even when coeff=0.
                kdloss,info=kdmod.ordinary_byte_kd(
                    logits[:,pos,:],q,torch.tensor([True],dtype=torch.bool,device=devcuda),
                    mapping,max_teacher_special_mass=.05)
                if info.admitted!=1 or not torch.isfinite(kdloss):
                    raise RuntimeError("Real source qualified KD dose missing")
                total=(1.-weight)*ce_loss+weight*kdloss
                total.backward()
                grad_groups=check_grad_groups(model)
                if any(not grad_groups.get(z) for z in ("engram","experts","router","head","other")):
                    raise RuntimeError("Candidate geometry active gradient group absent")
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if not torch.isfinite(norm):
                    raise RuntimeError("Invalid full matched grad norm")
                optimizer.step()
                ce.ensure_ollama_still_idle(ollama)
                gstate=admission.gpu_state()
                if gstate["uuid"]!=admission.GPU_UUID:
                    raise RuntimeError("GPU2 identity changed while leased")
                steps.append({
                    "step":k+1,"source_row_id":item["sample_id"],
                    "assistant_supervised_tokens":int((y!=-100).sum().item()),
                    "native_student_EOS0_targets":int((y==0).sum().item()),
                    "assistant_original_bytes":item["assistant_original_bytes"],
                    "kd_eligible_real_source_positions":1,
                    "actual_kd_gradient_weight":weight,
                    "real_source_byte_kd_nats":round(float(kdloss.detach()),6),
                    "student_ce_nats":round(float(ce_loss.detach()),6),
                    "combined_loss_nats":round(float(total.detach()),6),
                    "teacher_special_mass_rejected":info.rejected_special_mass,
                    "nonzero_gradient_groups":grad_groups,
                    "step_GPU2_VRAM_mib":gstate["memory_used_mib"],
                    "QAT_INT4_enabled_from_start":bool(model.qat_enabled),
                })
                print("MATCHED_SOURCE_CE_KD_STEP",json.dumps({
                    "arm":arm,"step":k+1,
                    "ce":steps[-1]["student_ce_nats"],
                    "real_kd":steps[-1]["real_source_byte_kd_nats"],
                    "applied_kd_weight":weight,
                    "gpu_mib":gstate["memory_used_mib"],
                    "admitted_kd_positions":info.admitted if weight>0 else 0,
                },sort_keys=True),flush=True)
                if time.monotonic()-started>MAX_WALL_S:
                    raise TimeoutError("Matched GPU2 CE/KD bound exceeded")
            after_dev=eval_ce(torch,model,dev,devcuda)
            after_train=eval_ce(torch,model,tr,devcuda)
            ckpt=args.out/(arm.upper()+"_PRIVATE_STUDENT.pt")
            torch.save({"state":model.state_dict(),"config":asdict(cfg),
                        "arm":arm,"kd_weight":weight,
                        "original_teacher_train_input_sha256":sha(args.scored),
                        "student_tokenizer_SHA256":SELECTED_STUDENT_SHA,
                        "identical_initial_weight_checkpoint_SHA256":initial_sha,
                        "source_order":order_ids,
                        "optimizer_updates":len(steps)},ckpt)
            csha=sha(ckpt)
            reports[arm]={
                "arm":arm,"kd_weight":weight,
                "positive_real_teacher_KD_updates":len(steps) if weight>0 else 0,
                "teacher_KD_was_shadow_computed_equal_work":len(steps) if weight==0 else 0,
                "same_initial_reference_SHA256":initial_sha,
                "same_source_row_order_SHA256":order_hash,
                "source_raw_bytes_per_arm":roles["train_original_answer_bytes"],
                "source_prompt_raw_bytes_per_arm":roles["train_total_prefix_utf8_bytes"],
                "identical_source_dialogues_and_original_CE_mask":True,
                "all_real_teacher_rows_complete_98304_before_KD":True,
                "matched_forward_loss_projection_backward_optimizer_counts":True,
                "before_dev":before_dev,"after_dev":after_dev,
                "before_train_probe":before_train,"after_train_probe":after_train,
                "training_step_receipts":steps,
                "private_model_checkpoint_SHA256":csha,
                "checkpoint_bytes":ckpt.stat().st_size,
                "elapsed_s":round(time.monotonic()-arm_start,2),
            }
            del model,optimizer
            torch.cuda.empty_cache()
        if (reports["ce_only"]["before_dev"]!=reports["ce_plus_real_KD"]["before_dev"] or
            reports["ce_only"]["before_train_probe"]!=reports["ce_plus_real_KD"]["before_train_probe"]):
            raise RuntimeError("Pretrained-model initial CE metrics mismatch across matched arms")
        if reports["ce_only"]["same_initial_reference_SHA256"]!=reports["ce_plus_real_KD"]["same_initial_reference_SHA256"]:
            raise RuntimeError("Arms not based on identical source checkpoint")
        receipt={
          "schema":"sco396-matched-CE-vs-source-aligned-real-Mellum-258-byte-KD-v1",
          "host":"WRX80 native Windows GPU2",
          "model_class":"T64CSHybrid",
          "original_teacher":"Mellum2 Instruct Q8_0 full native 98304-way",
          "teacher_real_selected_train_row_count":len(tr),
          "teacher_source_training_events_SHA256":sha(args.scored),
          "source_row_proof":roles,
          "selected_native_student_tokenizer_SHA256":SELECTED_STUDENT_SHA,
          "Mellum_student_16K_to_258byte_event_map_SHA256":STUDENT_FIRSTBYTE_MAP_SHA,
          "original_Tensor64_byte_kd_loss_module_SHA256":KD_MODULE_SHA,
          "pinned_model_code_shas":modules,
          "geometry":asdict(cfg),
          "parameters":param_count,
          "QAT_enabled_during_all_training_and_eval":True,
          "model_initial_weights_original_checkpoint_SHA256":initial_sha,
          "num_train_steps_each_arm":TRAIN_STEPS,
          "same_order_and_teacher_rows":order_hash,
          "same_forward_258event_kd_projection_per_step_even_when_weight0":True,
          "same_input_bytes_batch_moe_engram_qat_and_attention_shape_both_arms":True,
          "same_intended_compute_graphs_but_not_claiming_exact_GPU_FLOPs":True,
          "same_random_seed_source_order_and_optimizer":True,
          "teacher_original_fullhead_scores_source_aligned_exact_visible_prefix":True,
          "teacher_native_role_ids_vs_student_plain_byte_role_equivalence":False,
          "qualified_for_exploratory_next_byte_KD":True,
          "qualified_for_exact_student_token_general_case_BPM":False,
          "source_semantic_disjointness_and_lockbox_proven":False,
          "independent_Q8_vs_BF16_teacher_fidelity_proven":False,
          "physical_N64_compatibility_proven":False,
          "weights_fitting_64MiB_flat_ROM":False,
          "arms":reports,
          "GPU2_peak_reserved_MiB":round(torch.cuda.max_memory_reserved()/1048576,2),
          "GPU2_peak_allocated_MiB":round(torch.cuda.max_memory_allocated()/1048576,2),
          "original_GPU0_DeepSeek_untouched":True,
          "no_teacher_tokenizer_or_translation_added_to_N64":True,
          "originals_private_untouched_through_2026_11_30":True,
          "finished_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
          "wall_s":round(time.monotonic()-started,2),
        }
    except BaseException as e:
        failed={"type":type(e).__name__,"message":str(e)[:1100],
                "wall_s":round(time.monotonic()-started,2)}
    finally:
        admission.atomic_lease(holder,"free","SCO-396 matched CE real byteKD finished","")
    lease_ok=any(x.startswith("2\tfree\t") for x in
                 admission.LEASE.read_text(encoding="utf-8-sig").splitlines())
    if not lease_ok:
        raise RuntimeError("Canonical GPU2 CAS lease cleanup failed")
    if failed:
        args.out.mkdir(parents=True,exist_ok=True)
        save_once(args.out/"MATCHED_SOURCE_CE_KD_FAILURE.json",{
            "failure":failed,"lease_released":lease_ok,
            "no_accepted_KD_conclusion":True,
            "original_partial_files_retained":True,
        })
        raise RuntimeError("Matched source CE/real KD failed: "+str(failed))
    receipt["GPU2_CAS_lease_released"]=lease_ok
    save_once(args.out/"MATCHED_REAL_CE_KD_RESULT.json",receipt)
    print("SCO396_MATCHED_CE_VS_REAL_KD_COMPLETED",json.dumps({
        "per_arm_steps":TRAIN_STEPS,"train_raw_bytes":roles["train_original_answer_bytes"],
        "ce_dev_after":reports["ce_only"]["after_dev"]["nats_per_supervised_student_token"],
        "kd_dev_after":reports["ce_plus_real_KD"]["after_dev"]["nats_per_supervised_student_token"],
        "ce_dev_before":reports["ce_only"]["before_dev"]["nats_per_supervised_student_token"],
        "real_positive_kd_dose":reports["ce_plus_real_KD"]["positive_real_teacher_KD_updates"],
        "matched_initial_SHA256":initial_sha,
        "result_SHA256":sha(args.out/"MATCHED_REAL_CE_KD_RESULT.json"),
        "GPU2_lease_released":lease_ok,
    },sort_keys=True),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scored",type=Path,required=True)
    p.add_argument("--scored-sha",required=True)
    p.add_argument("--scored-summary",type=Path,required=True)
    p.add_argument("--student",type=Path,required=True)
    p.add_argument("--map",type=Path,required=True)
    p.add_argument("--loss-module",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=TRAIN_STEPS)
    p.add_argument("--preflight-only",action="store_true")
    run(p.parse_args())

if __name__=="__main__":main()

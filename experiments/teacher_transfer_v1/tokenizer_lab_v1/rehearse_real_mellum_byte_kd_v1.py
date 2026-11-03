#!/usr/bin/env python3
"""CPU-only numerical rehearsal of REAL Mellum 258 event row vs student logits.

Tests existing Tensor64 differentiable ordinary-byte KD loss. This task does
NOT score source-aligned SFT TRAIN prefixes, train a student, or produce an
admitted KD dose. Uses one real teacher *diagnostic* prompt solely to verify
the off-console numeric interface; the raw teacher/student arrays stay F:.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import struct

import torch
from posttrained_byte_kd_torch_v1 import ordinary_byte_kd

TEACHER_EVENTS_SHA="7e10c132011e9662cff3c6396c5ae011f9544f3da722207e54d41e35f663cf6c"
STUDENT_MAP_SHA="ecf65ca251191d1f1278f79f0bdca5a7bff224f8017d69df6be311b1b7b4e0c4"
LOSS_MODULE_SHA="37eefc1da65fc14900475faf2b83565696a73045bd41c2fd384cee403912c4eb"
STUDENT_VOCAB=16384

def sha(path):
    d=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):d.update(chunk)
    return d.hexdigest()

def run(args):
    if args.out.exists():raise FileExistsError("Create-only interface rehearsal receipt")
    if sha(args.teacher_events)!=TEACHER_EVENTS_SHA or sha(args.student_map)!=STUDENT_MAP_SHA:
        raise RuntimeError("Teacher event or selected student map SHA changed")
    import posttrained_byte_kd_torch_v1 as loss_module
    if sha(Path(loss_module.__file__))!=LOSS_MODULE_SHA:
        raise RuntimeError("Original differentiable KD loss code SHA changed")
    teacher_doc=json.loads(args.teacher_events.read_text(encoding="utf-8"))
    if teacher_doc.get("schema")!="t64-native-mellum-real-258-event-training-only-v1":
        raise ValueError("Actual native first-byte/EOT teacher receipt malformed")
    probs=teacher_doc.get("raw_first_byte_and_EOT258_mass")
    if not isinstance(probs,list) or len(probs)!=258:
        raise ValueError("Incorrect real source head event shape")
    total=math.fsum(probs)
    if not all(isinstance(p,(int,float)) and math.isfinite(p) and p>=0 for p in probs):
        raise ValueError("Real teacher row not finite/nonnegative")
    if not 1-1e-4<=total<=1+1e-4:
        raise ValueError("Real 258-event probabilities not within original loss tolerance")
    array=args.student_map.read_bytes()
    if len(array)!=32768:raise ValueError("Student mapping is not exactly 16K uint16 LE")
    native=struct.unpack("<"+str(STUDENT_VOCAB)+"H",array)
    if native[0]!=256 or native[1]!=257 or set(native[2:])!=set(range(256)):
        raise ValueError("Original Mellum native student first-byte/EOS/PAD map invalid")
    # One synthetic student logit row: deliberately NOT source-aligned.
    # The actual 258 teacher probabilities are sourced from one real model
    # forward under a diagnostic prompt, not a source-approved SFT row.
    torch.manual_seed(20261103)
    torch.set_num_threads(2)
    logits=(torch.randn((1,STUDENT_VOCAB),dtype=torch.float32)*0.5).requires_grad_()
    q=torch.tensor([probs],dtype=torch.float32)
    idx=torch.tensor([True],dtype=torch.bool)
    mp=torch.tensor(native,dtype=torch.long)
    loss,metrics=ordinary_byte_kd(
        logits,q,idx,mp,max_teacher_special_mass=0.05)
    if not torch.isfinite(loss):raise RuntimeError("Real teacher byte KD shape produced NaN")
    loss.backward()
    grad=logits.grad
    if grad is None or not bool(torch.isfinite(grad).all().item()) or not bool((grad.abs()>0).any().item()):
        raise RuntimeError("Real 258 teacher event did not backpropagate")
    if metrics.admitted!=1 or metrics.rejected_special_mass!=0:
        raise RuntimeError("Unexpected source-EOT filtering in numerical interface rehearsal")
    # Explicit zero hidden/translate model parameters. None are updated/saved.
    report={
        "schema":"sco396-real-mellum-258-event-student-KD-loss-numerical-rehearsal-v1",
        "teacher_source_fullhead_role":"one real Mellum Q8 official diagnostic prompt, NOT qualified TRAIN example",
        "teacher_real_258_event_original_sha256":TEACHER_EVENTS_SHA,
        "student_selected_16K_firstbyte_map_sha256":STUDENT_MAP_SHA,
        "original_tensor64_KD_loss_module_sha256":LOSS_MODULE_SHA,
        "teacher_mass_before_ordinary_byte_conditioning":total,
        "teacher_source_EOL_event_mass":probs[256],
        "teacher_source_other_controls":probs[257],
        "student_native_special_ID0_and_ID1":[int(native[0]),int(native[1])],
        "original_student_width":STUDENT_VOCAB,
        "actual_cpu_gradient_rehearsal_passed":True,
        "loss_nats":float(loss.detach()),
        "gradient_abs_sum":float(grad.abs().sum()),
        "gradient_nonzero_student_ids":int((grad!=0).sum()),
        "ordinary_teacher_events_conditionalized_on_full_head_not_truncated":True,
        "actual_student_weights_updated":False,
        "real_model_checkpoint_loaded":False,
        "GPU_used":False,
        "source_byte_prefix_role_alignment_proven":False,
        "training_KD_dose_admitted":0,
        "teacher_258_event_row_IS_NOT_an_eligible_train_label":True,
        "native_EOS_EOT_not_merged_with_source_control":True,
        "N64_runtime_extra_mapping_weights":0,
        "originals_unchanged":True,
        "utc":dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    args.out.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,sort_keys=True,indent=2)
        f.write("\n")
    print("MELLUM_REAL_258_STUDENT_KD_NUMERIC_ONLY_OK",json.dumps({
       "loss":report["loss_nats"],
       "gradient_abs_sum":report["gradient_abs_sum"],
       "gradient_nonzero_ids":report["gradient_nonzero_student_ids"],
       "training_kd_dose_admitted":0,
       "out_sha256":sha(args.out)},sort_keys=True))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--teacher-events",type=Path,required=True)
    p.add_argument("--student-map",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())

if __name__=="__main__":main()

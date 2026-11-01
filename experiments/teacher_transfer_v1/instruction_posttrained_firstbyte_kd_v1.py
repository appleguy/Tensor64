#!/usr/bin/env python3
"""Post-trained native teacher -> unchanged Ultra16K first-emitted-byte KD.

Categorical event space: 256 literal ByteLevel bytes + chat-EOT + unresolved.
Unlike overlapping prefix cylinders, first emitted bytes partition source
output IDs. Full teacher softmax BEFORE aggregation; never source topK.
At exact, approved student-visible byte-prefix boundaries only. Source specials,
output holes and native model EOS != chat EOT stay in explicit residual.

CPU numerical reference, NOT a teacher model scorer and NOT a trained result.
Student-side torch helper can use the same indices for differentiable scatter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import instruction_posttrained_tokenizer_audit_v1 as identity

BYTE_EVENT_COUNT = 256
CHAT_EOT = 256
UNRESOLVED = 257
TOTAL_EVENTS = 258
SCHEMA = "tensor64-posttrained-instruction-native-firstbyte-events-v1"


def event_ids(tok: dict[str,Any], width: int, eos_id: int,
              *, student: bool=False) -> tuple[np.ndarray,dict[str,int]]:
    """Partition every output ID, including all specials/holes."""
    if tok.get("model",{}).get("type") != "BPE":
        raise ValueError("requires verified native ByteLevel BPE")
    decoder = identity.byte.bytelevel_decoder()
    ids = np.full(width, UNRESOLVED, dtype=np.uint16)
    special = {int(x["id"]): x["content"] for x in tok["added_tokens"]}
    seen: set[int] = set()
    ordinary = 0
    for piece, i in tok["model"]["vocab"].items():
        if type(i) is not int or not (0 <= i < width) or i in seen:
            raise ValueError("duplicate/out-of-range vocab id")
        seen.add(i)
        if i in special:
            continue
        try:
            raw = bytes(decoder[c] for c in piece)
        except KeyError as exc:
            raise ValueError("non-ByteLevel piece") from exc
        if not raw:
            raise ValueError("zero-byte piece")
        ids[i] = raw[0]
        ordinary += 1
    if eos_id not in special or special[eos_id] not in ("<|im_end|>","<|endoftext|>"):
        raise ValueError("expected chat-EOT special missing")
    ids[eos_id] = CHAT_EOT
    if student and (eos_id != 0 or ids[1] != UNRESOLVED):
        raise ValueError("Ultra EOS/PAD contract failed")
    if not student and special[eos_id] != "<|im_end|>":
        raise ValueError("teacher message-EOT differs")
    if np.count_nonzero(ids == CHAT_EOT) != 1:
        raise ValueError("invalid source EOS identity")
    return ids, {
        "ordinary_source_ids": ordinary,
        "unresolved_ids": int(np.count_nonzero(ids == UNRESOLVED)),
        "eot_ids": int(np.count_nonzero(ids == CHAT_EOT)),
        "other_specials": len(special) - 1,
        "model_output_holes": width - len(seen | set(special))
    }


def probs_full_native(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Stable FP64 full-logit softmax then categorical regroup; accepts B x V."""
    l = np.asarray(logits,dtype=np.float64)
    if l.ndim != 2 or l.shape[1] != len(labels) or not np.all(np.isfinite(l)):
        raise ValueError("full finite source/native logits shape required")
    maximum = np.max(l,axis=1,keepdims=True)
    e = np.exp(l-maximum)
    p = e / np.sum(e,axis=1,keepdims=True,dtype=np.float64)
    grouped = np.empty((l.shape[0],TOTAL_EVENTS),dtype=np.float64)
    for row in range(l.shape[0]):
        grouped[row,:] = np.bincount(labels,weights=p[row],
                                    minlength=TOTAL_EVENTS)
    if not np.allclose(grouped.sum(axis=1),1.,rtol=0,atol=1.e-12):
        raise AssertionError("full native probability conservation violated")
    return grouped


def teacher_target(teacher_events: np.ndarray,
                   *, maximum_unresolved_mass:float = 0.005
                   ) -> tuple[np.ndarray,np.ndarray]:
    """Only accept measured low-residual rows; do not silently drop mass."""
    q = np.asarray(teacher_events,dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != TOTAL_EVENTS:
        raise ValueError("bad event output shape")
    if not (0 <= maximum_unresolved_mass < 1):
        raise ValueError("invalid unresolved threshold")
    if not np.all(np.isfinite(q)) or np.min(q)<0 or not np.allclose(q.sum(1),1.,atol=1.e-10):
        raise ValueError("invalid event probabilities")
    valid = q[:,UNRESOLVED] <= maximum_unresolved_mass
    # Conditional E[byte/EOT | usable output] only for qualifying rows.
    # Do not assign any KL to a rejected position.
    target = np.zeros((len(q),CHAT_EOT+1),dtype=np.float64)
    if np.any(valid):
        target[valid] = q[valid,:CHAT_EOT+1]/(1-q[valid,UNRESOLVED,None])
    return target,valid


def cpu_firstbyte_ce(teacher_events: np.ndarray, student_logits: np.ndarray,
                     student_labels: np.ndarray,
                     *, maximum_unresolved_mass:float=0.005,
                     aligned_mask:np.ndarray|None=None
                     ) -> dict[str,Any]:
    """First-byte auxiliary CE at canonical shared-prefix positions."""
    q,valid = teacher_target(teacher_events,
                             maximum_unresolved_mass=maximum_unresolved_mass)
    if aligned_mask is not None:
        aligned = np.asarray(aligned_mask,dtype=bool)
        if aligned.shape != valid.shape:
            raise ValueError("canonical byte-prefix alignment mask shape")
        valid &= aligned
    p = probs_full_native(student_logits,student_labels)
    if not np.any(valid):
        return {"loss_nats":None,"eligible_positions":0,
                "invalid_or_unaligned":len(valid),"coverage_fraction":0.0}
    pos = p[valid,:CHAT_EOT+1]
    # Toy vocabularies may have empty byte classes: zero target mass is fine,
    # positive target mass on an unreachable student event must fail closed.
    qvalid = q[valid]
    needed = qvalid > 0
    if np.any((pos <= 0) & needed):
        raise ValueError("positive teacher target on unreachable/underflow event")
    per_row = -(qvalid * np.log(np.where(needed,pos,1.))).sum(axis=1)
    return {
        "loss_nats":float(per_row.mean()),
        "eligible_positions":int(valid.sum()),
        "invalid_or_unaligned":int(len(valid)-valid.sum()),
        "coverage_fraction":float(valid.mean()),
        "teacher_unresolved_mass_avg_eligible":float(np.mean(teacher_events[valid,UNRESOLVED])),
        "student_invalid_pad_mass_avg_eligible":float(np.mean(p[valid,UNRESOLVED])),
    }


def pinned_tables(root:Path,student_path:Path):
    if identity.digest(student_path) != identity.STUDENT_SHA:
        raise ValueError("Ultra production tokenizer SHA mismatch")
    target = json.loads(student_path.read_text(encoding="utf-8"))
    stu,ss = event_ids(target,identity.STUDENT_WIDTH,0,student=True)
    results = {}
    for slug,pin in identity.PINS.items():
        src_path = root/slug/"tokenizer.json"
        if identity.digest(src_path) != pin["sha"] or identity.digest(
                root/slug/"chat_template.jinja") != pin["template_sha"]:
            raise ValueError("official post-trained tokenizers/templates must match")
        src = json.loads(src_path.read_text(encoding="utf-8"))
        label,counts = event_ids(src,pin["output_width"],pin["eos_id"])
        results[slug] = {"labels":label,"counts":counts}
    return stu,ss,results


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--student",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists() or a.out.is_symlink():
        raise FileExistsError("output must be create-only")
    student, student_counts, models = pinned_tables(a.root,a.student)
    a.out.mkdir(parents=True,exist_ok=False)
    artifacts={"schema":SCHEMA,"evidence":"HOST_CPU_TOKENIZER_STATIC_AND_SYNTHETIC",
               "student_sha256":identity.STUDENT_SHA,
               "student":student_counts,"teacher_sources":{},
               "model_inference_executed":False,"student_training_executed":False}
    raw = a.out/"ultra16k-byte-events.u16"
    raw.write_bytes(student.astype("<u2").tobytes())
    artifacts["student_map_sha256"]=identity.digest(raw)
    for slug,pin in identity.PINS.items():
        labels=models[slug]["labels"]
        src_out=a.out/(slug+"-byte-events.u16")
        src_out.write_bytes(labels.astype("<u2").tobytes())
        # Deterministic synthetic, never a model-quality claim.
        src_logits=np.fromiter((math.sin(i*0.013)*0.9 for i in range(len(labels))),
                dtype=np.float64,count=len(labels))[None,:]
        src_logits[0,labels == UNRESOLVED] = -30.0
        teacher_events=probs_full_native(src_logits,labels)
        student_logits=np.fromiter((math.cos(i*0.02)*0.7 for i in range(len(student))),
                dtype=np.float64,count=len(student))[None,:]
        stats=cpu_firstbyte_ce(teacher_events,student_logits,student)
        artifacts["teacher_sources"][slug]={
            "checkpoint":pin["repo"],"revision":pin["rev"],
            "tokenizer_sha256":pin["sha"],"chat_template_sha256":pin["template_sha"],
            "source_chat_eot_id":pin["eos_id"],"source_config_eos_id":pin["model_eos_id"],
            "source_map_sha256":identity.digest(src_out),"source_counts":models[slug]["counts"],
            "synthetic_teacher_unresolved_mass":float(teacher_events[0,UNRESOLVED]),
            "synthetic_student_firstbyte_ce":stats,
        }
    path=a.out/"AUDIT.json"
    path.write_text(json.dumps(artifacts,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"audit":str(path),"sha256":identity.digest(path),
         "student_map":artifacts["student_map_sha256"],
         "models":{k:{"sha256":v["source_map_sha256"],
                      "source_counts":v["source_counts"],
                      "synthetic":v["synthetic_student_firstbyte_ce"]}
                  for k,v in artifacts["teacher_sources"].items()}},indent=2))


if __name__=="__main__":
    main()

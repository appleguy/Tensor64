#!/usr/bin/env python3
"""Torch student-side *conditional ordinary next-byte* KD objective.

Real native teachers must first be scored on exact, C1 lineage-bound shared
UTF-8 answer prefixes. This train-only loss cannot turn unscored inputs into
actual teacher targets. It deliberately excludes teacher/chat EOT and student
EOS (which differ in physical serialization) from the shared event space.

Shape: student_logits [B,T,16384] or [N,16384]; teacher_events
[B,T,258] or [N,258], exact same positions; qualified [B,T] or [N].
This is a training-only auxiliary objective with no extra N64 inference head.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

VOCAB=16384
N_EVENTS=258
BYTE_CLASSES=256
NATIVE_EOT=256
UNMATCHED=257
ULTRA_MAP_SHA="ac89f932da0f452c5a5f177a7eb73f42c6d2d00e7cc7440c00fa64ebb40281ef"


@dataclass(frozen=True)
class ByteKDReceipt:
    admitted: int
    rejected_special_mass: int
    not_source_aligned: int
    total_positions: int
    mean_teacher_special_mass: float
    min_student_ordinary_mass: float


def load_pinned_student_map(filename:Path,device:torch.device|str="cpu")->torch.Tensor:
    if hashlib.sha256(filename.read_bytes()).hexdigest()!=ULTRA_MAP_SHA:
        raise ValueError("Ultra native first-byte event map SHA changed")
    data=filename.read_bytes()
    if len(data)!=2*VOCAB:
        raise ValueError("wrong mapped vocab width")
    # Byte-order is explicitly LE and never silently read with host endianness.
    import struct
    mapping=struct.unpack("<"+"H"*VOCAB,data)
    if mapping[0]!=NATIVE_EOT or mapping[1]!=UNMATCHED or max(mapping)>=N_EVENTS:
        raise ValueError("Ultra native EOS/PAD/event map contract changed")
    return torch.tensor(mapping,dtype=torch.long,device=device)


def student_event_probs(logits:torch.Tensor,mapping:torch.Tensor)->torch.Tensor:
    if logits.ndim not in (2,3) or logits.shape[-1]!=VOCAB:
        raise ValueError("expected actual student 16K output logits")
    if mapping.dtype!=torch.long or mapping.shape!=(VOCAB,) or mapping.device!=logits.device:
        raise ValueError("student event mapping shape/device/dtype invalid")
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite student logits")
    # Promotes bf16/fp16 to fp32 before full softmax and scatter. This is
    # differentiable and must not use native-source topK first.
    flat=logits.float().reshape(-1,VOCAB)
    p=F.softmax(flat,dim=-1)
    groups=torch.zeros((len(flat),N_EVENTS),dtype=p.dtype,device=p.device)
    groups.scatter_add_(1,mapping.expand(len(flat),-1),p)
    if not torch.allclose(groups.sum(-1),torch.ones(len(flat),device=p.device),
                          atol=2e-5,rtol=0):
        raise AssertionError("full student projected probability not conserved")
    return groups.reshape(*logits.shape[:-1],N_EVENTS)


def ordinary_byte_kd(
    student_logits:torch.Tensor,
    teacher_event_probs:torch.Tensor,
    is_eligible_common_prefix:torch.Tensor,
    student_map:torch.Tensor,
    *,
    max_teacher_special_mass:float=0.05
)->tuple[torch.Tensor,ByteKDReceipt]:
    """Exact *conditional* ordinary next-byte CE at source-verified positions.

    Teacher EOT and all unmatched source specials must be EXCLUDED, because
    Ultra's EOS follows an independently-supervised newline. If teacher
    termination/special mass is > threshold, drop the row entirely.
    The conditional distributions are defined over 256 literal next bytes,
    renormalized separately on continuation for each native tokenizer.
    """
    if student_logits.shape[:-1]!=teacher_event_probs.shape[:-1] or (
        teacher_event_probs.shape[-1]!=N_EVENTS or
        is_eligible_common_prefix.shape!=student_logits.shape[:-1]):
        raise ValueError("teacher/student/eligibility geometry mismatch")
    if teacher_event_probs.device!=student_logits.device or (
       is_eligible_common_prefix.device!=student_logits.device):
        raise ValueError("student and teacher shard device mismatch")
    if is_eligible_common_prefix.dtype!=torch.bool:
        raise ValueError("verified common-prefix mask must be boolean")
    if not 0<=max_teacher_special_mass<1:
        raise ValueError("invalid source special mass threshold")
    if not torch.isfinite(teacher_event_probs).all() or (
       teacher_event_probs.min().item()<-1e-7):
        raise ValueError("teacher event probabilities invalid")
    q=teacher_event_probs.float().reshape(-1,N_EVENTS)
    eligible=is_eligible_common_prefix.reshape(-1)
    # Unscored user/role/EOS positions are sparse: their target payload may
    # be an all-zero placeholder. Validate normalization only where a real
    # aligned teacher row is asserted, never promote placeholders to a dose.
    if not bool(eligible.any()) or not torch.allclose(
        q[eligible].sum(dim=-1),
        torch.ones(int(eligible.sum().item()),device=q.device),
        atol=1e-4,rtol=0):
        raise ValueError("eligible teacher full native logits not normalized")
    other_mass=q[:,NATIVE_EOT]+q[:,UNMATCHED]
    accepted=eligible & (other_mass<=max_teacher_special_mass)
    n=int(accepted.sum().item())
    if not n:
        raise ValueError("zero actual eligible KD targets; don't claim a KD dose")
    # Project only independently admitted KD positions. The dense CE loss is
    # unchanged; rejected/user/EOS positions must not allocate a 16K-way
    # student softmax merely to be discarded. Boolean indexing preserves
    # autograd back to the original student logits and zeroes rejected rows.
    admitted_logits=student_logits.reshape(-1,VOCAB)[accepted]
    student_p=student_event_probs(admitted_logits,student_map)
    pq=student_p[:,:BYTE_CLASSES]
    qq=q[accepted,:BYTE_CLASSES]
    spmass=pq.sum(-1,keepdim=True)
    tqmass=qq.sum(-1,keepdim=True)
    if (spmass<=1e-20).any() or (tqmass<=0).any():
        raise ValueError("zero ordinary-byte probability at selected row")
    p_cond=pq/spmass
    q_cond=qq/tqmass
    if not torch.allclose(q_cond.sum(-1),torch.ones(n,device=q.device),
                          atol=1e-5,rtol=0):
        raise ValueError("post-condition teacher mass not conserved")
    # Teacher probs are nontrainable; float32 student log applies exact
    # probability to each byte class. Zero target times log zero must be zero.
    safe_log=torch.log(p_cond.clamp_min(torch.finfo(torch.float32).tiny))
    loss=-(q_cond.detach()*safe_log).sum(-1).mean()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite conditional next-byte KD")
    receipt=ByteKDReceipt(
        admitted=n,
        rejected_special_mass=int((eligible & ~accepted).sum().item()),
        not_source_aligned=int((~eligible).sum().item()),
        total_positions=len(eligible),
        mean_teacher_special_mass=float(other_mass[accepted].mean().detach().cpu()),
        min_student_ordinary_mass=float(spmass.min().detach().cpu()),
    )
    return loss,receipt


def combined_assistant_ce_byte_kd(
    student_logits:torch.Tensor,
    assistant_only_nexttoken_labels:torch.Tensor,
    teacher_event_probs:torch.Tensor,
    verified_kd_positions:torch.Tensor,
    mapping:torch.Tensor,
    *,
    kd_weight:float=0.25,
    max_teacher_special_mass:float=0.05,
) -> tuple[torch.Tensor,dict[str,Any]]:
    """Matched CE control + optional byte auxiliary; no promotion decisions."""
    if not 0<=kd_weight<=1:
        raise ValueError("KD weight must be in [0,1]")
    if assistant_only_nexttoken_labels.shape!=student_logits.shape[:-1]:
        raise ValueError("CE label/output dimensions mismatch")
    active_ce=assistant_only_nexttoken_labels!=-100
    if not bool(active_ce.any()):
        raise ValueError("no assistant-only supervised CE positions")
    if bool((verified_kd_positions & ~active_ce).any()):
        raise ValueError("KD attempted on user, padding, or other unsupervised label")
    if bool((verified_kd_positions & (assistant_only_nexttoken_labels==0)).any()):
        raise ValueError("native student EOS cannot be a byte-aligned KD position")
    ce=F.cross_entropy(student_logits.float().reshape(-1,VOCAB),
                       assistant_only_nexttoken_labels.reshape(-1),
                       ignore_index=-100)
    if kd_weight:
        kd,r=ordinary_byte_kd(student_logits,teacher_event_probs,
                              verified_kd_positions,mapping,
                              max_teacher_special_mass=max_teacher_special_mass)
        loss=(1-kd_weight)*ce+kd_weight*kd
        return loss,{"assistant_ce_nats":float(ce.detach()),
                     "byte_kd_nats":float(kd.detach()),
                     "nonzero_kd_dose":r.admitted,
                     "teacher_special_mass_rejected":r.rejected_special_mass,
                     "unaligned_or_nonassistant":r.not_source_aligned,
                     "kd_weight":kd_weight}
    # With KD=0, teacher targets cannot silently affect control.
    return ce,{"assistant_ce_nats":float(ce.detach()),
               "byte_kd_nats":None,"nonzero_kd_dose":0,"kd_weight":0.0}

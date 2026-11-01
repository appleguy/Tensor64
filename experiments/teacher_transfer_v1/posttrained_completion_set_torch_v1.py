#!/usr/bin/env python3
"""Gold teacher-token remainder -> student event-set *auxiliary* loss.

CONCEPT/RESEARCH ONLY: This is NOT the teacher marginal probability q or
the complete ESCD algorithm. Uses exact non-overlapping student token ID sets
at source-verified C1 *unaligned* answer positions and asks for probability
mass over compatible one-step completions. It does not assign equal mass to
each token. A strict one-step-completion subset is separately tracked from
the broad progress-or-completion set.
Never silently mix with source-aligned teacher 258-way logits.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

VOCAB=16384
SCHEMA="t64-c1-native-token-gold-byte-compatibility-set-v1"
GOLD_COMPLETION="complete_one_step"
GOLD_PROGRESS="partial_progress"


@dataclass(frozen=True)
class EventSetReceipt:
    attempted: int
    selected: int
    excluded_partial: int
    minimum_set_size: int
    maximum_set_size: int
    average_set_size: float
    event_mode: str
    is_true_teacher_probability: bool=False


def validate_rows(rows:list[dict], *, teacher_id:str|None=None)->None:
    used=set()
    for row in rows:
        id_=row.get("student_absolute_global_position")
        if not isinstance(id_,int) or id_<0 or id_ in used:
            raise ValueError("duplicate/invalid global student index")
        used.add(id_)
        if teacher_id is not None and row.get("teacher")!=teacher_id:
            raise ValueError("wrong nominated posttrained teacher tokenizer identity")
        if row.get("accepted_for_student_training") is not False or (
            row.get("source_role")!="train" or row.get("is_exact_cross_tokenizer_KL") is not False):
            raise ValueError("must preserve source role, training hold and scientific limit")
        full=row.get("completion_ids")
        progress=row.get("progress_only_ids")
        if not isinstance(full,list) or not isinstance(progress,list):
            raise ValueError("missing byte-compatible exact/progress set")
        if len(full)!=len(set(full)) or len(progress)!=len(set(progress)) or (
            set(full)&set(progress)):
            raise ValueError("byte event sets duplicate or overlap")
        if any(type(i)!=int or i<2 or i>=VOCAB for i in full+progress):
            raise ValueError("completion event set includes EOS/PAD or invalid token")
        if not (full or progress) or len(full)+len(progress)!=row.get("compatible_union_size"):
            raise ValueError("source compatible union not complete")
        gold=row.get("student_ordinary_gold_id")
        if gold not in full+progress:
            raise ValueError("source gold student token not in event set")
        expected=GOLD_COMPLETION if gold in full else GOLD_PROGRESS
        if row.get("observed_gold_kind")!=expected:
            raise ValueError("teacher-gold completion/progress branch falsely labeled")


def read_hashbound_completion_set(directory:Path,expected_model:str)->list[dict]:
    receipt_path=directory/"MANIFEST.json"
    m=json.loads(receipt_path.read_text())
    if m.get("schema")!=SCHEMA or m.get("teacher_conditional_distribution_measured") is not False or (
        m.get("full_teacher_logit_scored") is not False or
        m.get("student_training_approved") is not False or
        m.get("source_teacher_revision")!=expected_model):
        raise ValueError("not an unscored pinned event-set experiment")
    raw=(directory/"COMPATIBLE_SETS.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=m["rows_sha256"]:
        raise ValueError("source event set content hash changed")
    rows=[json.loads(s) for s in raw.splitlines() if s.strip()]
    if len(rows)!=m["rows_count"]:
        raise ValueError("source row count not equal to manifest")
    validate_rows(rows,teacher_id=rows[0]["teacher"])
    return rows


def student_event_set_loss(student_logits:torch.Tensor,
                           rows:list[dict],
                           local_positions:list[int],
                           *, mode:str="strict") -> tuple[torch.Tensor,EventSetReceipt]:
    """Log sum of student next-token probabilities over allowed event set.

    Strict mode: only one-step *complete* branch with observed gold in the
    completion subset, not partial teacher-token progress. Compatible mode:
    union of progress+complete, weaker analytic challenger.
    """
    if mode not in ("strict","compatible"):
        raise ValueError("unknown event-set supervision mode")
    if student_logits.ndim!=2 or student_logits.shape[-1]!=VOCAB or (
        len(local_positions)!=len(rows)):
        raise ValueError("student logits / event set dimensions differ")
    if student_logits.device.type not in ("cpu","cuda","mps") or (
        not torch.isfinite(student_logits).all()):
        raise ValueError("invalid student target logits")
    if len(set(local_positions))!=len(local_positions):
        raise ValueError("student logits positions reused")
    if any(not isinstance(x,int) or x<0 or x>=student_logits.shape[0]
           for x in local_positions):
        raise ValueError("student logits out of bounds")
    validate_rows(rows)
    events=[]
    sizes=[]
    excluded=0
    for row,pos in zip(rows,local_positions):
        if mode=="strict":
            if row["observed_gold_kind"]!=GOLD_COMPLETION:
                excluded+=1
                continue
            ids=row["completion_ids"]
        else:
            ids=sorted(row["completion_ids"]+row["progress_only_ids"])
        if not ids:
            raise ValueError("empty supervision event set")
        events.append((pos,ids))
        sizes.append(len(ids))
    if not events:
        raise ValueError("no qualified completion-set supervision")
    logp=F.log_softmax(student_logits.float(),dim=-1)
    losses=[]
    for pos,ids in events:
        lse=torch.logsumexp(logp[pos,torch.tensor(ids,device=logp.device)],dim=0)
        losses.append(-lse)
    loss=torch.stack(losses).mean()
    if not torch.isfinite(loss):raise ValueError("event set loss nonfinite")
    return loss,EventSetReceipt(
        attempted=len(rows),selected=len(events),excluded_partial=excluded,
        minimum_set_size=min(sizes),maximum_set_size=max(sizes),
        average_set_size=sum(sizes)/len(sizes),event_mode=mode)


def verified_ce_plus_completion(
    logits:torch.Tensor,
    assistant_next_token_labels:torch.Tensor,
    rows:list[dict],
    selected_local_positions:list[int],
    *, mode:str="strict",weight:float=0.1):
    if logits.ndim!=2 or logits.shape[-1]!=VOCAB or (
        assistant_next_token_labels.shape!=(len(logits),)):
        raise ValueError("invalid CE geometry")
    if not 0<=weight<=1:raise ValueError("invalid auxiliary weight")
    if not torch.any(assistant_next_token_labels!=-100):
        raise ValueError("no assistant supervised CE labels")
    if len(rows)!=len(selected_local_positions):
        raise ValueError("source event set list mismatch")
    for row,pos in zip(rows,selected_local_positions):
        if (pos<0 or pos>=len(assistant_next_token_labels) or
           int(assistant_next_token_labels[pos])!=row["student_ordinary_gold_id"] or
           int(assistant_next_token_labels[pos]) in (-100,0,1)):
            raise ValueError("completion event attempted on unsupervised/EOS/misidentified gold")
    ce=F.cross_entropy(logits.float(),assistant_next_token_labels,ignore_index=-100)
    if weight==0:
        return ce,{"ce":float(ce.detach()),"aux":None,"dose":0,"weight":0}
    aux,receipt=student_event_set_loss(logits,rows,selected_local_positions,mode=mode)
    return (1-weight)*ce+weight*aux,{
        "ce":float(ce.detach()),"aux":float(aux.detach()),
        "dose":receipt.selected,"excluded_partial":receipt.excluded_partial,
        "event_mode":mode,"weight":weight,
    }

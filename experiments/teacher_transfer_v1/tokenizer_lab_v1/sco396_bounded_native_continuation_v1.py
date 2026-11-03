#!/usr/bin/env python3
"""Bounded/exact original source-model native-token continuation composition.

Training-side only. Given complete native next-token probability heads at
EXACT native source token paths, compute rigorous lower/upper bounds on
P(next decoded raw bytes begin with target_bytes).

A source token may overshoot the wanted byte prefix (success), exactly
complete it (success) or supply only a strict prefix (recurse with model at
source-native token IDs, NOT by text re-tokenization). Unexplored continuing
branches and unclassified source controls contribute to UPPER, not lower.
Every sampled source head must be the COMPLETE native output distribution.
NO top-K renormalization and NO on-device teacher/student probability map.

Finite-precision logged probabilities are normalized only after the entire
native width is independently proven and any observed mass delta recorded.
The exact statement is conditional on the bytepiece decoder contract and
the provider's ability to condition on exact source native token IDs.
"""
from __future__ import annotations
from dataclasses import dataclass
import heapq
import math
from collections.abc import Callable,Sequence
from typing import Any

@dataclass(frozen=True)
class ContinuationLimits:
    max_head_calls:int=8
    max_token_depth:int=4
    max_target_bytes:int=8
    max_source_width:int=300000

def score_complete_head(items:Sequence[Any],width:int):
    """Validate a complete original head. items are (native_id, logprob)."""
    if width<2 or width>300000 or len(items)!=width:
        raise ValueError("No exact native head from partial/top-K probabilities")
    seen=bytearray(width)
    p=[0.0]*width
    for item in items:
        i,lp=item
        if type(i) is not int or not 0<=i<width or seen[i]:
            raise ValueError("Duplicate or invalid original source token ID")
        v=float(lp)
        if math.isnan(v) or v>1e-5:
            raise ValueError("Non-numeric or positive original native log probability")
        seen[i]=1
        p[i]=math.exp(v) if v>-745 else 0.
    if not all(seen):
        raise ValueError("Missing original native class ID")
    mass=math.fsum(p)
    if not 0.9998<=mass<=1.0002:
        raise ValueError("Full native posterior unnormalized mass not within serialized precision tolerance")
    q=[x/mass for x in p]
    if abs(math.fsum(q)-1)>1e-8:
        raise ValueError("Source full-head numerical normalization failed")
    return q,{"original_native_classes":width,
              "serialized_unrenormalized_mass":mass,
              "absolute_serialization_mass_error":abs(mass-1),
              "finite_native_prob_classes":sum(x>0 for x in p),
              "complete_original_output_classes":True}

def compose_byte_prefix(
    target:bytes,
    pieces:Sequence[bytes|None],
    head_for_path:Callable[[tuple[int,...]],Sequence[float]],
    limits:ContinuationLimits=ContinuationLimits(),
    *,
    eot_ids:frozenset[int]=frozenset(),
    max_unknown_control_mass:float=1.0,
):
    """Bounded exact source-native continuation.

    head_for_path(history) returns an already verified complete posterior
    indexed by ORIGINAL source token ID conditioned on ORIGINAL input IDs
    followed by precisely this history, and nothing else.

    Return interval [lower, upper], monotone as more source conditional heads
    are evaluated. All emitted token-byte paths are disjoint; numerical
    normalization must be performed on full original heads before invocation.
    """
    if (not isinstance(target,bytes) or len(target)<2 or
        len(target)>limits.max_target_bytes):
        raise ValueError("Bounded native byte target must be 2..max ASCII bytes")
    if any(x<9 or x>126 or x in (11,12,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31) for x in target):
        raise ValueError("Owner-selected native output target must be ordinary allowed ASCII")
    if not 1<=limits.max_head_calls<=128 or not 1<=limits.max_token_depth<=32:
        raise ValueError("Bounded source-oracle budget invalid")
    n=len(pieces)
    if n<2 or n>limits.max_source_width:
        raise ValueError("Unknown native source width")
    if any(v is not None and (not isinstance(v,bytes) or len(v)==0) for v in pieces):
        raise ValueError("Ordinary source token must have nonempty raw bytepiece")
    if any(type(x) is not int or not 0<=x<n for x in eot_ids):
        raise ValueError("Incorrect original native source EOT IDs")
    frontier=[(-1.,(),target,0)] # priority by path mass; depth starts at root.
    head_calls=0
    succeeded=0.
    stopped_unknown=0.
    pending_unresolved=0.
    normalizations=[]
    path_hash_data=[]
    enumerated_source_edges=0
    exact_success_terminals=0
    stopped_eot=0.
    stopped_other=0.
    while frontier:
        priority,history,rem,depth=heapq.heappop(frontier)
        prefix_mass=-priority
        if depth>=limits.max_token_depth or head_calls>=limits.max_head_calls:
            pending_unresolved+=prefix_mass
            continue
        raw=head_for_path(history)
        if len(raw)!=n:
            raise ValueError("A conditional source native head is truncated")
        if any(not isinstance(p,(float,int)) or math.isnan(p) or p<0 for p in raw):
            raise ValueError("Invalid conditional original token probability")
        source_mass=math.fsum(raw)
        if not 0.9998<=source_mass<=1.0002:
            raise ValueError("A source head was top-K truncated or had bad total mass")
        normalizations.append(source_mass)
        head_calls+=1
        # Normalize only after COMPLETE source width and mass known.
        for i,raw_p in enumerate(raw):
            if raw_p<=0:continue
            p=prefix_mass*raw_p/source_mass
            if p<=0:continue
            piece=pieces[i]
            if piece is None:
                if i in eot_ids:
                    stopped_eot+=p
                else:
                    # Unknown source control may or may not produce visible bytes
                    # under source-specific model protocol. Its mass is not silently lost.
                    stopped_unknown+=p
                continue
            if piece.startswith(rem):
                succeeded+=p
                exact_success_terminals+=1
            elif rem.startswith(piece) and len(piece)<len(rem):
                heapq.heappush(frontier,(-p,history+(i,),rem[len(piece):],depth+1))
                enumerated_source_edges+=1
            else:
                stopped_other+=p
        path_hash_data.append({
            "native_original_token_history":list(history),
            "history_depth":depth,
            "unconditional_path_probability":prefix_mass,
            "raw_target_suffix_bytes":len(rem),
            "fullhead_source_mass":source_mass,
        })
    if stopped_unknown>max_unknown_control_mass+1e-12:
        raise RuntimeError("Unknown original source-control upper-bound mass exceeds threshold")
    upper=succeeded+pending_unresolved+stopped_unknown
    if succeeded<-1e-9 or upper>1+1e-7 or upper+1e-10<succeeded:
        raise RuntimeError("Bounded source continuation mass partition invalid")
    return {
        "schema":"sco396-original-source-native-token-conditional-byte-prefix-bounds-v1",
        "target_prefix_bytes":len(target),
        "native_source_width":n,
        "source_model_full_head_evaluations":head_calls,
        "source_max_head_budget":limits.max_head_calls,
        "source_max_native_token_depth":limits.max_token_depth,
        "source_continuation_edges_enumerated":enumerated_source_edges,
        "source_byteprefix_success_paths":exact_success_terminals,
        "probability_lower_bound":succeeded,
        "probability_upper_bound":upper,
        "bound_width":upper-succeeded,
        "unresolved_budget_or_depth_mass":pending_unresolved,
        "unclassified_original_source_control_mass":stopped_unknown,
        "confirmed_source_EOT_termination_mass":stopped_eot,
        "confirmed_mismatching_source_bytepiece_mass":stopped_other,
        "all_native_heads_full_width_validated":True,
        "source_complete_head_mass_values":normalizations,
        "source_token_paths_evaluated":path_hash_data,
        "bounds_equal_implies_exact_for_qualified_bytepiece_model":(upper-succeeded)<1e-12,
        "multi_source_native_token_continuation":head_calls>1,
        "student_head_logits_changed":False,
        "added_N64_runtime_teacher_translation_weights":0,
        "source_control_protocol_not_automatically_equivalent_to_student":True,
    }

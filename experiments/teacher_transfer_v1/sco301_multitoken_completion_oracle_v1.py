#!/usr/bin/env python3
"""Bounded, conditional teacher-token completion for a requested student byte prefix.

Computes P_T(the next emitted bytes start with STUDENT_PREFIX), summing paths
across multiple teacher-token predictions. Uses a callable that returns a
NORMALIZED full teacher next-token distribution conditioned on the ACTUAL
teacher token-ID history, never merges different histories just by text.

For any bounded computation returns a certified [lower, upper] probability
interval: failed paths are excluded, proven matching paths added, and skipped
or unknown paths retained as conservative unresolved mass.

This is a *byte prefix cylinder event* P(next bytes begin with x), NOT
P(next student token ID=x); different student-token prefix events overlap.
Thus independent event scores must NOT be used as a normalized full-vocab KD
target. Source is a research oracle, not a GPU sampler or tokenizer mutation.

Literature: Wang et al. 2026, arxiv:2607.22334; this extension is distinct
from the paper's own mass-preserving first-hop/chain-factorized target.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence
import math


@dataclass(frozen=True)
class TeacherBranch:
    token_id: int
    probability: float
    emitted_bytes: bytes | None
    terminal: bool = False
    # emitted_bytes=None means unknown native special/orphan output; its mass
    # is unresolved rather than treated as a linguistic byte continuation.


@dataclass(frozen=True)
class PrefixInterval:
    requested_bytes: bytes
    lower: float
    upper: float
    proven_success: float
    proven_failure: float
    unresolved: float
    teacher_queries: int
    reached_max_depth: bool
    hit_query_budget: bool
    pruned_branch_mass: float
    exact: bool


def _checked_distribution(branches: Iterable[TeacherBranch]) -> list[TeacherBranch]:
    result=list(branches)
    if not result: raise ValueError("teacher distribution is empty")
    if len({b.token_id for b in result}) != len(result):
        raise ValueError("duplicate teacher output ID in a distribution")
    for b in result:
        if type(b.token_id) is not int or b.token_id<0:
            raise ValueError("invalid teacher token ID")
        if not math.isfinite(b.probability) or b.probability<0:
            raise ValueError("teacher probability is negative/nonfinite")
        if not b.terminal and b.emitted_bytes is not None and not b.emitted_bytes:
            raise ValueError("zero-byte nonterminal teacher token could create cycles")
        if b.terminal and b.emitted_bytes not in (b"",None):
            raise ValueError("terminal teacher token cannot also emit text bytes")
    total=math.fsum(b.probability for b in result)
    if abs(total-1)>1e-8:
        raise ValueError(f"teacher distribution does not sum to one ({total})")
    return sorted((b for b in result if b.probability>0),key=lambda b:(-b.probability,b.token_id))


def complete_byte_prefix(
        student_prefix:bytes,
        teacher_next:Callable[[tuple[int,...]],Iterable[TeacherBranch]],
        *,
        prefix_history:tuple[int,...]=(),
        max_teacher_hops:int=6,
        max_teacher_queries:int=1000,
        top_branches:int|None=None,
        beam_floor:float=0.0) -> PrefixInterval:
    """Evaluate an exact/partial byte prefix event under a teacher oracle.

    A teacher token whose emitted bytes *begin* with the remaining requested
    bytes succeeds (the teacher may emit additional suffix bytes). A shorter
    matching token must be followed by another teacher distribution, which is
    different for every actual token history. All unmatched branches fail.
    Branches pruned by top-k, beam floor, query budget, or depth become
    UNRESOLVED, giving a mathematically valid [lower,upper] interval.
    """
    if not isinstance(student_prefix,bytes) or not student_prefix:
        raise ValueError("requested student emitted-byte prefix must be nonempty")
    if max_teacher_hops<1 or max_teacher_queries<1:
        raise ValueError("budgets must be positive")
    if top_branches is not None and top_branches<1:
        raise ValueError("top_branches must be >=1")
    if not math.isfinite(beam_floor) or not 0<=beam_floor<1:
        raise ValueError("invalid beam_floor")
    if any(type(x)is not int or x<0 for x in prefix_history):
        raise ValueError("teacher history contains invalid IDs")
    outcomes={"success":0.0,"failure":0.0,"unresolved":0.0,
              "depth":False,"query":False,"pruned":0.0}
    queries=0

    def visit(history:tuple[int,...],remaining:bytes,path_mass:float,hops:int)->None:
        nonlocal queries
        if hops>=max_teacher_hops:
            outcomes["unresolved"]+=path_mass;outcomes["depth"]=True
            return
        if queries>=max_teacher_queries:
            outcomes["unresolved"]+=path_mass;outcomes["query"]=True
            return
        queries+=1
        branches=_checked_distribution(teacher_next(history))
        for index,branch in enumerate(branches):
            mass=path_mass*branch.probability
            if top_branches is not None and index>=top_branches:
                outcomes["unresolved"]+=mass;outcomes["pruned"]+=mass
            elif mass<beam_floor:
                outcomes["unresolved"]+=mass;outcomes["pruned"]+=mass
            elif branch.terminal:
                outcomes["failure"]+=mass
            elif branch.emitted_bytes is None:
                outcomes["unresolved"]+=mass
            elif branch.emitted_bytes.startswith(remaining):
                outcomes["success"]+=mass
            elif remaining.startswith(branch.emitted_bytes):
                visit(history+(branch.token_id,),remaining[len(branch.emitted_bytes):],mass,hops+1)
            else:
                outcomes["failure"]+=mass

    visit(prefix_history,student_prefix,1.0,0)
    lower=outcomes["success"]
    unresolved=outcomes["unresolved"]
    upper=lower+unresolved
    total=lower+unresolved+outcomes["failure"]
    if abs(total-1)>1e-7 or not -1e-9<=lower<=upper<=1+1e-9:
        raise AssertionError(f"bounded prefix path mass not conserved ({total}, {lower}, {upper})")
    return PrefixInterval(student_prefix,max(0.0,lower),min(1.0,upper),
        lower,outcomes["failure"],unresolved,queries,bool(outcomes["depth"]),
        bool(outcomes["query"]),outcomes["pruned"],unresolved<=1e-9)


def naive_one_hop_prefix_mass(student_prefix:bytes,
                              teacher_first:Iterable[TeacherBranch]) -> float:
    """Mass of teacher tokens that alone begin with student bytes."""
    if not student_prefix:raise ValueError("empty requested prefix")
    return math.fsum(b.probability for b in _checked_distribution(teacher_first)
        if not b.terminal and b.emitted_bytes is not None
        and b.emitted_bytes.startswith(student_prefix))


def prefix_cylinders_not_normalized(teacher_next:Callable[[tuple[int,...]],Iterable[TeacherBranch]]):
    """Witness that P(bytes startswith 'a') + P(bytes startswith 'ab') > 1."""
    x=complete_byte_prefix(b"a",teacher_next)
    y=complete_byte_prefix(b"ab",teacher_next)
    return x,y,x.lower+y.lower

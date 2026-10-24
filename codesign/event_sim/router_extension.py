"""A2 source-derived router placement with no P3/P3p calibration traces.

ROM P2G routes in one FP32 CPU block after g0 r0 l0 shared FFN.
ROM P3/P3p starts a deferred job there, performs one 128-element chunk
per PI fence poll while PI is pending, gates next-token layers on completed
40-chunk routes, and forces remaining chunks at token_end.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from statistics import median
from .resim import ResimError

CHUNK=128
VEC=512
EXPERTS=10
LAYERS=10
CHUNKS_PER_LAYER=EXPERTS*(VEC//CHUNK)  # 40
CHUNKS_PER_JOB=LAYERS*CHUNKS_PER_LAYER  # 400


def router_calibration(p1, p2):
    """P2G router block minus P1G same-anchor gap, per timed token.

    The program-order keys must be identical, not inferred. The single
    added workload appears in the gap before the first post-shared-FFN
    GEMV of each token; source's g0 r0 l0 router call is the anchor.
    """
    a=p1.program;b=p2.program
    if len(a)!=len(b) or any((x.kind,x.arg,x.detail)!=(y.kind,y.arg,y.detail)
             for x,y in zip(a,b)):
        raise ResimError("P1G/P2G program order mismatch")
    tokens=[i for i,x in enumerate(a) if x.kind=="TOKEN_BEG"]
    if len(tokens)!=4:
        raise ResimError("router block requires exactly 4 tokens")
    anchors=[]
    differences=[]
    for token,start in enumerate(tokens):
        end=tokens[token+1] if token+1<4 else len(a)
        candidate=[(b[i].delay-a[i].delay,i) for i in range(start,end)
                  if a[i].kind=="STAGE_BEG" and a[i].arg==3 and a[i].detail=="gemv"]
        delta,at=max(candidate)
        # Not a calibrated fudge: fail closed if there is not one sharply
        # identifiable extra router CPU block after first shared FFN.
        if delta<400_000 or sum(x[0]>400_000 for x in candidate)!=1:
            raise ResimError("router anchor ambiguous")
        anchors.append(at)
        differences.append(delta)
    ticks=round(median(differences))
    return {"anchor_indices":anchors,"per_token_extra_ticks":differences,
            "router_ticks_median":ticks,
            "chunk_ticks":ticks//CHUNKS_PER_JOB,
            "chunk_remainder_ticks":ticks%CHUNKS_PER_JOB,
            "chunk_count":CHUNKS_PER_JOB,
            "chunk_rule":"400 equal-sized FP32 dot-product chunks; distribute measured P2G-P1G CPU-block ticks uniformly with integer remainder (includes non-dot setup, not individually observable)",
            "per_layer_chunks":CHUNKS_PER_LAYER}

class RouterPlacement:
    def __init__(self,cal,placement,forced_at="token_end"):
        """forced_at: where the ROM's router_finish() forced block sits in the token.
        "token_end" (default) = after the head, at the TOKEN_END trace event; reproduces every freeze made before 2026-10-23.
        "pass_end" = ROM order: stream_token_end() runs router_finish() right after the last layer pass, BEFORE the final
        norm/head; the CPU is inside the chunk loop (not polling), so the next token's first load issues only after the whole
        block returns (measured: a2f_r1 p5_steady PASS_END -52.3 ms, PI_ISSUE -38.6 ms, 13.7 ms apart)."""
        if placement not in ("block","defer"):
            raise ValueError("unsupported A2 router placement")
        if forced_at not in ("token_end","pass_end"):
            raise ValueError("unsupported forced_at")
        self.cal=cal
        self.placement=placement
        self.forced_at=forced_at
        self.model=None
        self.started={}
        self.done=defaultdict(int)
        self.routes_ready=set([0]) # warmup token 0 route ready at prefill
        self.wait_chunks=defaultdict(int)
        self.forced_chunks=defaultdict(int)
        self.issue_after_chunk=defaultdict(int)
        self.chunk_spans=[]
        self.forced_spans=[]
        self.block_spans=[]
        self.current_router_token=None
        self.pending_token=None
        self.anchors={i:t for t,i in enumerate(cal["anchor_indices"])}
    def attach(self,model):
        self.model=model
    def may_issue(self,model,k):
        token=(k-1240)//10
        if token==0:return True
        if self.placement=="block":return token in self.routes_ready
        return self.done[token]>=(((k-1240)%10)+1)*CHUNKS_PER_LAYER
    def _next_chunk_time(self,index):
        n=self.cal["chunk_count"]
        return self.cal["chunk_ticks"]+(index<self.cal["chunk_remainder_ticks"])
    def _chunk(self,model,where):
        token=self.pending_token
        if token is None:return
        index=self.done[token]
        if index>=CHUNKS_PER_JOB:
            self.pending_token=None;return
        start=model.env.now
        duration=self._next_chunk_time(index)
        yield from model._work("router_"+where,duration)
        stop=model.env.now
        self.done[token]+=1
        self.chunk_spans.append((token,index,where,start,stop))
        if where=="fence_wait":self.wait_chunks[token]+=1
        else:
            self.forced_chunks[token]+=1
            self.forced_spans.append((start,stop,token,index))
        if self.done[token]%CHUNKS_PER_LAYER==0 and not (self.forced_at=="pass_end" and where=="token_end_forced"):
            model._try_issue() # ROM's gate becomes issuable after layer final (not while router_finish() hogs the CPU)
        if self.done[token]>=CHUNKS_PER_JOB:
            self.routes_ready.add(token)
            self.pending_token=None
    def before_instruction(self,model,ins):
        # The anchor instruction's calibrated P1G base CPU gap already ran.
        # The extra router starts at the source's g0 r0 l0 seam.
        if ins.ordinal not in self.anchors:
            return
        token=self.anchors[ins.ordinal]
        if self.pending_token is not None:raise ResimError("previous router not finished before next begin")
        next_token=token+1
        self.started[next_token]=model.env.now
        if self.placement=="block":
            before=model.env.now
            yield from model._work("router_p2g_fp32_block",self.cal["router_ticks_median"])
            self.block_spans.append((token,before,model.env.now))
            self.done[next_token]=CHUNKS_PER_JOB
            self.routes_ready.add(next_token)
            model._try_issue()
        else:
            self.pending_token=next_token
            # Source router_begin quantizes input once (512 operations).
            # Calibration supplies only a single whole-block duration. Exact
            # split is not observable, so the uniform work split is an explicit
            # modeling assumption and includes setup proportionally.
    def during_fence(self,model,event):
        # CPU spins until PI is finalized; one router chunk per while loop
        # while the pending load is incomplete. Completion ISR can preempt
        # CPU router work; the next poll sees the completed PI.
        while self.placement=="defer" and self.pending_token is not None and not event.triggered:
            yield from self._chunk(model,"fence_wait")
    def before_token_end(self,model,token):
        if self.forced_at=="pass_end":return # already finished at the last PASS_END
        yield from self._finish(model)
    def at_last_pass_end(self,model,token):
        if self.forced_at!="pass_end":return
        yield from self._finish(model)
        model._try_issue() # PI issue happens once the CPU leaves router_finish()
    def _finish(self,model):
        if self.placement!="defer" or self.pending_token is None:return
        # Exact ROM router_finish(): loop until all 400 chunks done.
        while self.pending_token is not None:
            yield from self._chunk(model,"token_end_forced")
    def facts(self,model):
        starts=model.token_starts
        return {
          "placement":self.placement,
          "forced_at":self.forced_at,
          "chunks_per_token":CHUNKS_PER_JOB,
          "chunks_per_layer":CHUNKS_PER_LAYER,
          "jobs_started":len(self.started),
          "per_token_chunks":[{"started_by_token":n-1,
            "next_route_token":n,"wait_chunks":self.wait_chunks[n],
            "forced_chunks":self.forced_chunks[n],
            "completed_chunks":self.done[n],
            "start_from_token_ms":(self.started[n]-starts[n-1])/46875
              if n-1<len(starts) else None}
            for n in sorted(self.started)],
          "router_block_spans_ticks":self.block_spans,
          "router_fence_wait_ticks":sum(b-a for _,_,w,a,b in self.chunk_spans if w=="fence_wait"),
          "router_forced_ticks":sum(b-a for _,_,w,a,b in self.chunk_spans if w=="token_end_forced"),
          "route_issue_gate":"next_token load group*2+layer cannot issue before its 40 chunk layer route finalizes",
        }

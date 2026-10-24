"""Counterfactual dependency-driven execution; no observed issue timestamps.

Only CPU program *order* and independent median operation durations are
extracted from calibration. Every PI start, RSP end, CPU wait, SD start and
token boundary comes from this SimPy state machine's dependencies.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from statistics import median

import simpy

from .calibration import Calibration, THRESHOLD, permitted_rows
from .engine import COMPLETE, ISR, CPU, ISSUE, OrderedTick, ModelError
from .trace import TICKS_HZ


class ResimError(RuntimeError):
    pass


# Opt-in ROM call-order options (hook-order audit 20261023-232037-07ad, checked
# against x5v6_main.c by hand 2026-10-24). Default off: every freeze made before
# 2026-10-24 replays unchanged. See docs/research_notes/2026-10-24_tick_hook_order_audit_v1.md.
ROM_ORDER_ITEMS=("M1","M2","M3","M4","M5","M6","M7","M8")


@dataclass
class Prediction:
    case: str
    policy: str
    token_starts: list[int]
    token_ends: list[int]
    steady_ticks: float
    operation_spans: list[tuple[str, int, int, str]]
    counters: dict[str,int]
    timeline: list[tuple[int,str]]
    unaccounted_cpu_ticks: int
    def ms(self): return self.steady_ticks*1000/TICKS_HZ


def initial_pi_residual():
    """Boundary state only: baseline has pre-window k=1242 PI in progress.

    This is the offset of its first observed completion from TOKEN_BEG;
    it is NOT a PI issue timestamp and cannot be used later for scheduling.
    """
    _, groups=permitted_rows("p5_steady")
    vals=[]
    for rows in groups:
        t0=next(r["tick"] for r in rows if r["kind"]=="TOKEN_BEG")
        done=next(r["tick"] for r in rows if r["kind"]=="PI_COMPLETE" and r["arg"]==1242)
        vals.append(done-t0)
    return round(median(vals))


class TokenSim:
    def __init__(self, c:Calibration,policy="hold", *, stage_check=True, extension=None, groups=5, loops=2, legacy_sd_boundary=False, overlap_specs=None, rom_order=()):
        if policy not in ("none","hold","sched"):
            raise ResimError("unsupported policy")
        if c.case=="p5_steady" and policy!="none":
            raise ResimError("non-SD program cannot execute SD")
        if c.case=="p5_sd8_hold_steady" and policy=="none":
            raise ResimError("SD program requires a service policy")
        self.c=c; self.policy=policy; self.stage_check=stage_check; self.extension=extension
        self.legacy_sd_boundary=legacy_sd_boundary
        rom=ROM_ORDER_ITEMS if rom_order=="all" else tuple(rom_order)
        if any(x not in ROM_ORDER_ITEMS for x in rom):
            raise ResimError(f"unknown rom_order item in {rom}")
        self.rom_order=frozenset(rom)
        self.next_pass=None   # pass index whose chain_pass_start() runs next (M1)
        self.m1_released=None
        self.overlap_specs=overlap_specs or {}
        self.groups=groups; self.loops=loops; self.loads=2*groups
        self.first_load=124*self.loads; self.passes_per_token=self.loads*loops
        self.env=simpy.Environment()
        self.cpu=self.env.process(self._cpu())
        self.rsp=simpy.Resource(self.env,capacity=1)
        self.completions={}
        self.pi_active=None
        self.pi_next=self.first_load+2
        self.pi_last=self.first_load+4*self.loads
        self.occupants={self.first_load%3:self.first_load,(self.first_load+1)%3:self.first_load+1}
        self.loaded={self.first_load,self.first_load+1}  # preload from untimed warm-up
        self.ready=set()       # EV_SLOT READY follows CPU cache invalidation
        self.held=False
        self.sd_pending=False
        self.sd_busy=False
        self.sd_count=0
        self.token_starts=[]
        self.token_ends=[]
        self.current_token=-1
        self.current_fence=None
        self.pass_started=None
        self.spans=[]
        self.events=[]
        self.count=Counter()
        self.rsp_done={}
        self.waits=defaultdict(int)
        self.unaccounted_cpu=0
        self.token_work=defaultdict(int)
        self.stage_stack=[]
        self.irq_total=0
        self.pi_completion_ticks={}
        self.rsp_callback_ticks=defaultdict(list)
        self.sd_service_records=[]
        if self.extension is not None:
            self.extension.attach(self)

    def _log(self,thing):self.events.append((self.env.now,thing))

    def _irq(self,exc):
        if not isinstance(exc.cause, tuple) or exc.cause[0]!="pi":
            raise ResimError(f"unexpected interrupt {exc.cause}")
        dur=exc.cause[1]
        start=self.env.now
        self.count["pi_isr"]+=1
        yield OrderedTick(self.env,dur,COMPLETE)
        self.irq_total+=dur
        self.spans.append(("isr",start,self.env.now,"weight_pi"))

    def _work(self,kind,duration):
        remaining=duration
        while remaining:
            start=self.env.now
            try:
                yield OrderedTick(self.env,remaining,CPU)
                self.spans.append(("cpu",start,self.env.now,kind))
                self.unaccounted_cpu+=remaining
                self.token_work[self.current_token]+=remaining
                remaining=0
            except simpy.Interrupt as exc:
                elapsed=self.env.now-start
                remaining-=elapsed
                self.unaccounted_cpu+=elapsed
                self.token_work[self.current_token]+=elapsed
                if elapsed:self.spans.append(("cpu",start,self.env.now,kind))
                yield from self._irq(exc)

    def _wait(self,event,name):
        start=self.env.now
        if name=="pi_fence" and self.extension is not None:
            yield from self.extension.during_fence(self,event)
        while True:
            try:
                yield event
                break
            except simpy.Interrupt as exc:
                yield from self._irq(exc)
        self.waits[name]+=self.env.now-start
        self.spans.append((name,start,self.env.now,"blocked"))

    def _eligible(self,k):
        owner=self.occupants.get(k%3)
        ring_free=owner is None or owner==k
        return ring_free and (self.extension is None or self.extension.may_issue(self,k))

    def _try_issue(self):
        if self.held or self.sd_busy or self.pi_active is not None:
            return
        k=self.pi_next
        if k>=self.pi_last or not self._eligible(k):
            return
        if k in self.occupants.values() or k in self.loaded:
            raise ResimError("duplicate load issue")
        self.pi_next+=1
        self.pi_active=k
        self.occupants[k%3]=k
        duration=self.c.pi_ticks.get(k%self.loads)
        if duration is None:raise ResimError(f"PI calibration missing for load {k%10}")
        self.env.process(self._pi(k,duration))
        self._log(f"pi:issue:{k}")

    def _pi(self,k,duration):
        start=self.env.now
        yield OrderedTick(self.env,duration,COMPLETE)
        self.spans.append(("pi",start,self.env.now,str(k)))
        if self.pi_active!=k:raise ResimError("PI completion misordered")
        self.pi_active=None
        self.loaded.add(k)
        self.pi_completion_ticks[k]=self.env.now
        ev=self.completions.get(k)
        if ev is not None and not ev.triggered:ev.succeed()
        self._log(f"pi:complete:{k}")
        if self.cpu.is_alive:self.cpu.interrupt(("pi",self.c.isr_ticks))
        # Interrupt routine takes time to admit next transfer.
        if self.c.isr_ticks:
            yield OrderedTick(self.env,self.c.isr_ticks,ISR)
        self._try_issue()

    def _initial_baseline_pi(self):
        k=self.first_load+2
        self.pi_next=k+1
        self.pi_active=k
        self.occupants[k%3]=k
        if not self.c.initial_pi_residual_ticks:
            raise ResimError("missing calibrated warmup PI completion residual")
        self.env.process(self._pi(k,self.c.initial_pi_residual_ticks))

    def _submit_rsp(self,arg):
        if arg in self.rsp_done and not self.rsp_done[arg].triggered:
            raise ResimError("duplicate RSP arg")
        if arg not in self.c.rsp_ticks:
            raise ResimError(f"uncalibrated RSP command arg {arg}")
        event=self.env.event()
        self.rsp_done[arg]=event
        self.env.process(self._rsp(arg,event))

    def _rsp(self,arg,done):
        submitted=self.env.now
        with self.rsp.request() as req:
            yield req
            start=self.env.now
            self.waits["rsp_queue"]+=start-submitted
            yield OrderedTick(self.env,self.c.rsp_ticks[arg],COMPLETE)
            self.spans.append(("rsp",start,self.env.now,str(arg)))
            done.succeed()

    def _ovl_issue(self,ident,overhead):
        # RSP FIFO is the shared self.rsp resource; these 8/14 commands
        # preserve hardware queue order, not concurrent RSP engines.
        yield from self._work("ovl_submit_cpu",overhead)
        self._submit_rsp(ident)

    def _ovl_wait(self,ident):
        ev=self.rsp_done.get(ident)
        if ev is None:raise ResimError(f"OVL RSP not issued: {ident}")
        yield from self._wait(ev,"rsp_wait")

    def _ovl_run(self,key):
        spec=self.overlap_specs[key]
        if spec.cpu_pre:
            yield from self._work("ovl_cpu_setup",spec.cpu_pre)
        if spec.kind=="attention":
            keys=spec.ids[:8]
            vals=spec.ids[8:]
            # w7_attn_pipeline: K0 K1 then each head wait K(h),
            # compute softmax, issue V(h), queue K(h+2), wait V(h-1).
            for ident in keys[:2]:
                yield from self._ovl_issue(ident,spec.issue_overhead)
            for h in range(8):
                yield from self._ovl_wait(keys[h])
                yield from self._work("ovl_softmax_cpu",spec.cpu_chunks[h])
                yield from self._ovl_issue(vals[h],spec.issue_overhead)
                if h+2<8:
                    yield from self._ovl_issue(keys[h+2],spec.issue_overhead)
                if h>=1:yield from self._ovl_wait(vals[h-1])
            yield from self._ovl_wait(vals[-1])
        elif spec.kind=="ffn":
            # x5o_ffn: all 14 RSP gate/up command writes first, then
            # independently wait for each up(c) syncpoint while CPU
            # processes epi/SwiGLU(c) concurrently with later chunks.
            for ident in spec.ids:
                yield from self._ovl_issue(ident,spec.issue_overhead)
            for i in range(7):
                yield from self._ovl_wait(spec.ids[2*i+1])
                yield from self._work("ovl_ffn_cpu",spec.cpu_chunks[i])
        else:raise ResimError("unknown opt-in overlap operation")
        if spec.cpu_finish:
            yield from self._work("ovl_cpu_finish",spec.cpu_finish)
        # M5: x5o_ffn() ends with the scheduled-SD idle-gap hook (x5v6_overlap.h:139).
        if ("M5" in self.rom_order and spec.kind=="ffn" and self.policy=="sched"
                and self.sd_pending and self.held and self.pi_active is None):
            yield from self._service("overlap_ffn_gap")

    def _release_previous(self,pidx):
        if pidx==0:return
        prev=pidx-1
        if (prev//2)%self.loops!=self.loops-1:return
        # A load is retired only on the last loop of its group.
        old=self.first_load+self.loads*self.current_token+(prev//(2*self.loops))*2+(prev%2)
        slot=old%3
        if self.occupants.get(slot)!=old:
            raise ResimError(f"ring slot ownership mismatch at pass {pidx}: {old}")
        self.occupants.pop(slot)
        self._log(f"slot:retired:{old}")
        self._try_issue()

    def _release_last(self):
        # End of token retires last pass (#19): group4/layer1
        k=self.first_load+self.loads*self.current_token+self.loads-1
        if self.occupants.get(k%3)==k:self.occupants.pop(k%3)
        self._try_issue()

    def _service(self,reason,force=False):
        if not self.sd_pending:
            return
        if self.pi_active is not None:
            if not force:return
            k=self.pi_active
            ev=self.completions.setdefault(k,self.env.event())
            yield from self._wait(ev,"sd_pi_wait")
        if self.pi_active is not None:
            raise ResimError("SD starts with weight PI active")
        if self.sd_busy:raise ResimError("nested SD service")
        self.held=True
        self.sd_busy=True
        start=self.env.now
        self._log(f"sd:begin:{reason}:tok{self.current_token}")
        self.sd_service_records.append({
            "token":self.current_token,"reason":reason,
            "job_reason_code":3 if reason=="token_start_idle" else 2 if reason=="hold_deadline" else 1,
            "start_tick":self.env.now,
            "had_pi_active_on_entry":False,
        })
        # This is a synchronous libcart service. The CPU cannot progress and
        # the cart is mutually excluded from weight PI, so PI issue slips.
        yield from self._work_service(self.c.sd_ticks)
        self.spans.append(("sd",start,self.env.now,reason))
        self.sd_count+=1
        self.sd_busy=False;self.sd_pending=False;self.held=False
        self._log(f"sd:end:{reason}:tok{self.current_token}")
        self._try_issue()

    def _work_service(self,duration):
        # In physical calibration, SD_JOB_BEG/END spans include ISR overhead.
        # Do not also schedule those uninstrumented short AUX ISRs.
        yield OrderedTick(self.env,duration,CPU)
        self.count["sd_cart_busy_ticks"]+=duration

    def _cpu(self):
        try:
            for ins in self.c.program:
                if ins.delay:
                    yield from self._work(f"{ins.category}:{ins.kind}",ins.delay)
                    self.count[ins.category+"_ticks"]+=ins.delay
                if self.extension is not None:
                    yield from self.extension.before_instruction(self,ins)
                k,arg=ins.kind,ins.arg
                if k in ("OVL_ATTENTION","OVL_FFN"):
                    yield from self._ovl_run(arg)
                elif k=="TOKEN_BEG":
                    self.current_token=arg
                    self.next_pass=None; self.m1_released=None
                    self.token_starts.append(self.env.now)
                    self._log(f"token:begin:{arg}")
                    if self.policy!="none":
                        self.sd_pending=True
                        self.held=True
                        # ROM sd_token_start polls PI *before* executing the
                        # first pass. When previous token's held final DMA has
                        # already completed, it services SD immediately
                        # (reason 3), then permits next-token PI issue.
                        if not self.legacy_sd_boundary and self.pi_active is None:
                            yield from self._service("token_start_idle")
                    elif arg==0:
                        self._initial_baseline_pi()
                elif k=="SD_JOB_BEG":
                    if self.sd_pending:
                        yield from self._service("hold_deadline" if self.policy=="hold" and self.current_token else "pass1_deadline" if self.current_token else "token_start_idle",True)
                elif k=="STAGE_BEG":
                    # M4: x5v6_stage_can_service() has no timed-token-index test.
                    if (self.stage_check and self.policy=="sched" and (self.current_token>0 or "M4" in self.rom_order)
                            and self.sd_pending and self.pi_active is None):
                        yield from self._service("stage_checkpoint")
                elif k=="RSP_SUBMIT":
                    self._submit_rsp(arg)
                elif k=="RSP_WAIT_END":
                    ev=self.rsp_done.get(arg)
                    if ev is None:raise ResimError(f"missing RSP submission for {arg}")
                    yield from self._wait(ev,"rsp_wait")
                    self.rsp_callback_ticks[self.current_token].append((self.env.now,arg))
                    # M3: only rsp_gemv (kinds 0 and 3) calls sd_service(); rsp_key/rsp_val (kinds 1, 2) do not.
                    if (self.policy=="sched" and self.sd_pending and self.pi_active is None
                            and ("M3" not in self.rom_order or arg>>12 in (0,3))):
                        yield from self._service("rsp_gap")
                elif k=="FENCE_BEG":
                    # M1: chain_pass_start() retires the previous pass and polls (may issue a load) BEFORE EV_FENCE_BEG.
                    if "M1" in self.rom_order and self.next_pass is not None and self.m1_released!=self.next_pass:
                        self._release_previous(self.next_pass)
                        self.m1_released=self.next_pass
                    # M2: sd_service(false) sits inside `while (chain.finalized <= k)`: no body when already loaded.
                    if (self.policy=="sched" and self.sd_pending and self.pi_active is None
                            and ("M2" not in self.rom_order or arg not in self.loaded)):
                        yield from self._service("fence_poll")
                    self.current_fence=arg
                elif k=="FENCE_END":
                    target=arg
                    if self.current_fence!=target:raise ResimError("fence ID changed")
                    # ROM semantics: FENCE waits for LOADED (finalized);
                    # CACHE_END(4) *then* creates READY. Waiting on READY
                    # here would deadlock against the actual source.
                    if target not in self.loaded:
                        ev=self.completions.setdefault(target,self.env.event())
                        yield from self._wait(ev,"pi_fence")
                    # Active polling has a positive fixed CPU instruction cost,
                    # calibrated from fast completed fences, NEVER wall fence.
                    yield from self._work("fence_poll_overhead",self.c.fence_overhead)
                    self.count["fence_poll_overhead_ticks"]+=self.c.fence_overhead
                elif k=="PASS_BEG":
                    if self.m1_released!=arg:   # M1 may already have released it at FENCE_BEG
                        self._release_previous(arg)
                    if (arg//2)%self.loops==0:
                        active=self.first_load+self.loads*self.current_token+(arg//(2*self.loops))*2+(arg%2)
                        if active not in self.ready:
                            raise ResimError(f"pass {arg} consumed unREADY load {active}")
                    self.pass_started=arg
                elif k=="PASS_END":
                    self.next_pass=arg+1
                    # stream_token_end() executes after the last layer pass,
                    # before final norm/head and TOKEN_END trace. It asserts
                    # chain.sd_hold before retiring the last ring layer. This
                    # prevents an early-completed fast PI from starting the
                    # following token's preload before sd_token_start().
                    last=arg==self.passes_per_token-1
                    boundary=last and not self.legacy_sd_boundary and self.policy!="none"
                    if boundary and "M6" not in self.rom_order:
                        self.held=True   # legacy: hold asserted BEFORE router_finish()
                    if self.extension is not None and last and hasattr(self.extension,"at_last_pass_end"):
                        yield from self.extension.at_last_pass_end(self,self.current_token)
                    if last:
                        # ROM: router_finish(); if(sd_pending) sd_service(true); sd_hold=1; chain_token_end().
                        if "M7" in self.rom_order and self.sd_pending:
                            yield from self._service("token_end_forced",True)
                        if boundary and ("M6" in self.rom_order or "M7" in self.rom_order):
                            self.held=True
                        if "M8" in self.rom_order:
                            self._release_last()   # ring_token_end() is before the head, not after TOKEN_END
                elif k=="TOKEN_END":
                    if self.extension is not None:
                        yield from self.extension.before_token_end(self,arg)
                    if self.sd_pending:raise ResimError(f"token {arg} SD not serviced")
                    if "M8" not in self.rom_order:self._release_last()
                    self.token_ends.append(self.env.now)
                    self._log(f"token:end:{arg}")
                elif k=="CACHE_END" and arg==4:
                    if self.current_fence not in self.loaded:
                        raise ResimError("cache finalize before PI LOADED")
                    self.ready.add(self.current_fence)
                    self.count["cache_fence_ready"]+=1
            self.count["cpu_finished"]=1
        except simpy.Interrupt as exc:
            # Interrupt after final clock tick is possible at token end.
            yield from self._irq(exc)
            raise

    def run(self):
        self.env.run()
        if len(self.token_starts)!=4 or len(self.token_ends)!=4:
            raise ResimError("expected four full tokens")
        starts=self.token_starts
        period=(starts[3]-starts[1])/2
        self.count.update({"isr_total_ticks":self.irq_total,
                           "sd_jobs":self.sd_count,
                           "pi_started":self.pi_next-(self.first_load+2),
                           "rsp_submits":sum(s[0]=="rsp" for s in self.spans),
                           "pi_fence_wait_ticks":self.waits["pi_fence"],
                           "rsp_wait_ticks":self.waits["rsp_wait"]})
        return Prediction(self.c.case,self.policy,starts,self.token_ends,
                          period,self.spans,dict(self.count),self.events,
                          self.unaccounted_cpu)

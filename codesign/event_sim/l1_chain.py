"""Opt-in two-bank, guarded R1 decode at E3fix 5/3/15/0.

The expert service interpolates timings from actual paired 2B projections.
Every intermediate activation and mixture was computed on device. F128
preparation, adapter, other decoder stages, and their contention are still
modeled. A V6 mismatch remains open. This is not a qualified decoder.
"""
from functools import partial
import json
from math import ceil
from pathlib import Path

from trainer_core.l1.stream_guard import GuardPlan
from . import l1_tick as T
from .l1_stream import BufferPlan, Streaming
from .l1_rsp import transfer

CAL = json.loads(Path(__file__).with_name("l1_chain_20261212.json").read_bytes())
if CAL["hz"] != T.COUNT_HZ or CAL["profile"] != T.DEFAULT or CAL["phase"] != "000f0305":
    raise ValueError("invalid PI calibration")

PROJECTIONS = ((0,"gate"), (0,"up"), (1,"gate"), (1,"up"), (0,"down"), (1,"down"))


def cuts(width, split):
    if width not in (56,96) or split and width!=96:
        raise ValueError("unsupported bank geometry")
    for m,(expert,kind) in enumerate(PROJECTIONS):
        sizes = ((7,7,2) if width==56 else (12,3,1) if split and m==5 else (12,4))
        start = 0
        for n,k in enumerate(sizes):
            yield m,expert,kind,n,start,k
            start += k


class Guarded(Streaming):
    supports_prefix = False
    service_source = "V9-pair"
    poll_after_first_pack = False

    def __init__(self, config, *, split, arithmetic, qkv, standalone=False, refinements="front"):
        if (config.profile!=T.DEFAULT or config.pi_factor!=1 or config.integrity or
                config.dispatch_ticks!=300 or config.sp_mb!=290 or
                (config.positions!=128 and not self.supports_prefix)):
            raise ValueError("need the calibrated E3fix profile and nominal CPU, SP and PI")
        super().__init__(config, buffers=BufferPlan(), events=(), math=qkv)
        if refinements not in ("front", "under_up") or standalone and refinements != "front":
            raise ValueError("unknown refinement schedule")
        self.refinements = refinements
        self.plan = GuardPlan(config.panel_tiles,split)
        self.pieces = tuple(cuts(config.panel_tiles,split))
        if arithmetic not in CAL["cells"]:
            raise ValueError("unknown arithmetic")
        self.arithmetic = arithmetic
        self.cell = CAL["cells"][arithmetic]
        a = self.mem
        if a["model_rom"]!=64561168 or a["program_reserve"]!=2**21:
            raise ValueError("unrecognized native payload")
        start = (a["rdram_high"]+15)//16*16
        end = start+self.plan.length
        a["spans"]["expert_guard"] = (start,end)
        a["guard_cart_start"] = a["model_rom"]
        a["model_rom"] += self.plan.length
        a["cold_payload"] += self.plan.length
        a["rom_margin"] -= self.plan.length
        a["after_program"] -= self.plan.length
        a.update(rdram_high=end,rdram_margin=7597480-end)
        if min(a["after_program"],a["rdram_margin"])<0:
            raise ValueError("guard references do not fit")
        self.counts['guard_cold_bytes'] = self.plan.length
        if standalone:
            self.static = self.last_pi = self.last_sp = None

    def _pair(self, tag, operands, route, adapted):
        """Same order, wait and release boundaries as the two-bank guest."""
        cell = self.cell
        def request(j,after=None):
            m,e,k,n,start,r = self.pieces[j]
            name = f"{tag}.e{e}.{k}.{n}"
            when=route if after is None else self.add(name+".poll",0,(),[route,after],"fence")
            return name,self.fetch(name,r*8256,when)
        name,source = request(0)
        previous = self.last_sp
        for j,(m,e,kind,n,base,r) in enumerate(self.pieces):
            # The next PI launch is permitted when this payload arrived and
            # the older of two banks was consumed. That issue precedes RSP.
            # In V10 the initial advance is immediately after the first
            # PI start. It cannot see completion yet. The next poll is
            # after the complete preparation and the first input pack.
            deferred = j==0 and self.poll_after_first_pack
            nxt = request(j+1) if j+1<len(self.pieces) and not deferred else None
            if (m,n) == (1,0) and self.refinements == "under_up":
                # End the gate before reusing DMEM, including the live v30
                # prefix. Only the first up projection requires u2 here.
                # z, u1, both gate vectors and two up vectors use scratch.
                self.last_sp = previous
                self.pending.append(previous)
                self.outputs.append(previous)
                begin = self.add(tag+".resume",0,(),[previous,operands,name+".pi_issue"],"fence")
                operands = self.refine(tag+".micro1",begin)
                previous = self.last_sp
            if n==0:
                key = "normal_pack" if m < 4 else "down_pack"
                dep = self.cpu(name+".pack",cell[key],[previous,operands,route,name+".pi_issue"],key)
            else:
                dep = previous
            if deferred:
                nxt=request(j+1,after=dep)
            issue = nxt[0]+".pi_issue" if nxt else None
            # Median setup, check and control residual includes CPU PI issue.
            # Charge the separate 300 ticks once, not on top of that residual.
            overhead = cell["control"]-self.c.dispatch_ticks
            start = self.cpu(name+".submit",overhead,[dep,source,issue],"pair_setup")
            size,dmas = transfer(r)
            stream = self.add(name+".stream",ceil(size*46.875/self.c.sp_mb+12*dmas),
                              "sp_dma",[start],"sp_stream",bytes=size,commands=dmas)
            run = self.add(name+".active",cell["launch"]+cell["stripe"]*r,("cpu","rsp"),
                           [start],"gemv",tiles=r*8,arithmetic=self.arithmetic,
                           source=self.service_source,cpu_consumer_included=True)
            stop = base+r
            if stop not in self.plan.stops(kind):
                raise ValueError("missing reference")
            previous = self.add(name+".done",0,(),[run,stream],"fence",guard_stop=stop)
            self.counts["projection_mac"] += r*8*2048
            self.counts["gemv_sp_bytes"] += size
            self.counts["gemv_dmas"] += dmas
            self.counts["pair_commands"] += 1
            self.counts["pair_sp_bytes"] += size
            self.counts["pair_dmas"] += dmas
            if nxt:
                name,source = nxt
        self.last_sp = previous
        self.pending.append(previous)
        self.outputs.append(previous)
        self.counts["expert_pairs"] += 1
        mix = self.cpu(tag+".mix",cell["mix"],[previous,route],"mixture")
        if adapted:
            return self.vector(tag+".adapter_add","residual_add",512,mix,adapted)
        return mix

    def experts(self, tag, norm, route, width, adapted):
        # Both gates consume u1 and both up projections consume u2.
        # R1.build fronts the first transfer once routing has selected it.
        if width!=512:
            raise ValueError("requires 512-wide experts")
        first = self.add(tag+".first",0,(),[norm,tag+".e0.gate.0.pi_issue"],"fence")
        z = self.refine(tag+".micro0",first)
        if self.refinements == "front":
            z = self.refine(tag+".micro1",z)
        ready = self.add(tag+".prepared",0,(),[z,self.last_sp,*self.outputs[-2:]],"fence")
        return self._pair(tag,ready,route,adapted)


def defaults(width=96, rate=200, contention=False):
    return T.Config(shape="deep512",adapters="both",panel_tiles=width,gemv_mmac=rate,contention=contention)


def pair(config=None, *, split=False, arithmetic="exact"):
    """Reproduce only the measured transaction. Assumes resident IMEM."""
    c = config or defaults()
    graph = Guarded(c, split=split, arithmetic=arithmetic, qkv="exact", standalone=True)
    graph._pair("p0.A",None,None,None)
    # The probe already includes local overlap. Do not apply an extra charge.
    return T.schedule_frontier(graph.tasks,T.RESOURCES),graph


def simulate(config=None, *, split=False, arithmetic="exact", qkv="exact", refinements="front"):
    c = config or defaults()
    result,schedule,graph = T.simulate(c,decoder=partial(
        Guarded,split=split,arithmetic=arithmetic,qkv=qkv,refinements=refinements))
    result["chain"] = dict(split=split,experts=arithmetic,qkv=qkv,refinements=refinements,
                           live_calibration=CAL["sources"][1],
                           extra_contention_stress=c.contention)
    removed = result["removal_delta_ms"]
    removed["cpu_only"] = removed.pop("cpu")
    removed["gemv_transaction"] = removed.pop("gemv")
    return result,schedule,graph

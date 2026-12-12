"""V10 schedule. Live exact F128 refinements followed by guarded two-expert W4.

Calibration is restricted to two 96-tile banks and E3fix 5/3/15/0. Each
refinement interval includes the CPU and its RSP commands. The interval is
an exclusive reservation, not measured instruction utilization. SP counts
come from the command geometry. Their within-interval timing is estimated.
The rest of the token inherits the R1 simulation, including unfitted work.
"""
from functools import partial
from pathlib import Path
from math import ceil
import json

from . import l1_chain as C
from .calibrate_l1_refine import ORDERS, ROM, REFINE

T=C.T
CAL=json.loads(Path(__file__).with_name("l1_refine_20261212.json").read_bytes())
if (CAL["hz"]!=T.COUNT_HZ or CAL["profile"]!=T.DEFAULT or CAL["phase"]!="000f0305"
        or CAL["source"]["rom"]!=ROM or CAL["source"]["refinement"]!=REFINE
        or CAL["split_from"]!=C.CAL["sources"][1]["sha256"]):
    raise ValueError("stale F128 calibration")


def resident_work():
    # gate/up have 4 stripes x 8 groups each, down has 16 x 2.
    # The down path also loads the full 0x620 activation and 32 B arguments.
    commands=((4,8),(4,8),(16,2))
    groups=sum(r*g for r,g in commands)
    stripes=sum(r for r,g in commands)
    return (groups*2048, groups*1032 + 128*stripes + (1568+32)*len(commands),
            groups + stripes + 2*len(commands))


class Live(C.Guarded):
    service_source="V10-pair"
    poll_after_first_pack=True

    def __init__(self, config, *, split, arithmetic, qkv, order, standalone=False):
        if (config.panel_tiles!=96 or order not in ORDERS or
                (order=="recorded" and not standalone)):
            raise ValueError("live token needs measured F128 and two 96-tile banks")
        super().__init__(config,split=split,arithmetic=arithmetic,qkv=qkv,
                         standalone=standalone, refinements="front")
        self.refinements=order
        self.cell=CAL["cells"][arithmetic][order]

    def refine(self,tag,z):
        if self.refinement!=128 or not tag.endswith((".micro0",".micro1")):
            raise ValueError("no physical cost for this refinement")
        key="u1" if tag.endswith(".micro0") else "u2"
        mac,size,count=resident_work()
        # Preserve first-issue ordering in R1.build. All three commands
        # are internal to the measured service and need no second setup.
        start=self.add(tag+".gate.0.submit",0,(),[z,self.last_sp],"fence")
        busy=self.add(tag+".live",self.cell[key],("cpu","rsp"),[start],"gemv",
                      source="V10-"+key,arithmetic="exact",cpu_consumer_included=True)
        transfer=self.add(tag+".stream",ceil(size*46.875/self.c.sp_mb+12*count),
                          "sp_dma",[start],"sp_stream",bytes=size,commands=count)
        done=self.add(tag+".done",0,(),[busy,transfer],"fence")
        self.last_sp=done
        self.pending.append(done)
        self.outputs.append(done)
        self.counts["projection_mac"]+=mac
        self.counts["gemv_sp_bytes"]+=size
        self.counts["gemv_dmas"]+=count
        self.counts["refine_sp_bytes"]+=size
        self.counts["refine_dmas"]+=count
        self.counts["refine_commands"]+=3
        return done


def pair(*,split=False,arithmetic="exact",order="under_up"):
    """Isolate one observed pair with ready inputs, as in the console probe."""
    g=Live(C.defaults(),split=split,arithmetic=arithmetic,qkv="exact",order=order,standalone=True)
    if order=="recorded":
        g._pair("p0.A",None,None,None)
    else:
        g.experts("p0.A",None,None,512,None)
    return T.schedule_frontier(g.tasks,T.RESOURCES),g


def simulate(config=None, *, split=False, arithmetic="exact", qkv="exact", order="under_up"):
    cfg=config or C.defaults()
    rep,sched,g=T.simulate(cfg,decoder=partial(Live,split=split,arithmetic=arithmetic,qkv=qkv,order=order))
    rep["chain"]=dict(split=split,experts=arithmetic,qkv=qkv,refinements=order,
                      live_calibration=CAL["source"],extra_contention_stress=cfg.contention)
    removed=rep["removal_delta_ms"]
    removed["cpu_only"]=removed.pop("cpu")
    removed["gemv_transaction"]=removed.pop("gemv")
    return rep,sched,g

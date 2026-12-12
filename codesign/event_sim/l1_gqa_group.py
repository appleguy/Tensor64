"""End-to-end R1 simulation with measured four-head attention reservations.

The RSP reservation is an upper bound on ownership, not active cycles.
Treat the service under a single 66048-byte PI burst as a sensitivity case.
No artificial PI bytes or additional contention tax are added for it.
"""
from functools import partial
import json
from math import ceil
from pathlib import Path

from . import l1_gqa as G
from .calibrate_l1_gqa_group import DIGEST, PATHS, ROM

T = G.T
CAL = json.loads(Path(__file__).with_name("l1_gqa_group_20261212.json").read_bytes())
if (CAL["digest"], CAL["phase"], CAL["rom"], CAL["hz"]) != (DIGEST, G.PHASE, ROM, T.COUNT_HZ):
    raise ValueError("calibration identity")


class Group(G.Measured):
    def __init__(self, config, *, path, burst, **kwargs):
        if path not in PATHS or type(burst) is not bool or (burst and config.contention):
            raise ValueError("invalid group price or repeated PI stress")
        super().__init__(config, **kwargs)
        self._gqa_path = path
        self._gqa_price = CAL["cases"][path + ("_burst" if burst else "")]
        self.append_price = CAL["uncached"]

    def read_history(self, tag, slot, append):
        self.page(tag+".kv", "attention", append)
        size = 4*(9504+9248)
        # Eight descriptors. Two may share one 64-byte command DMA.
        dmas = 4*(18+10) + self._gqa_price["launches"]
        # This is the service budget, not measured placement of individual bursts.
        proxy = ceil(size * 46.875/self.c.sp_mb + 12*dmas)
        if proxy > self._gqa_price["service"]:
            raise ValueError("SP exceeds group")
        deps = [append, self.last_sp]
        name = tag+".group"
        span = self.add(name+".service", self._gqa_price["service"], ("cpu", "rsp"), deps,
                        "attention", slot=slot, kv_heads=4, queries=8, path=self._gqa_path)
        stream = self.add(name+".stream", proxy, "sp_dma", deps, "sp_stream",
                          bytes=size, commands=dmas)
        self.last_sp = self.add(name+".done", 0, (), [span,stream], "fence")
        self.pending.append(self.last_sp)
        self.counts["attention_sp_bytes"] += size
        self.counts["attention_dmas"] += dmas
        self.counts["kv_pairs"] += 4
        self.counts["attention_launches"] += self._gqa_price["launches"]
        return self.last_sp


def simulate(config=None, *, path="double", burst=False, order="under_up"):
    c = config or G.R.C.defaults()
    factory = partial(Group, split=True, arithmetic="exact", qkv="exact",
                      order=order, path=path, burst=burst)
    rep, sched, graph = T.simulate(c, decoder=factory)
    spans = {s.name:s for s in sched.spans}
    groups = [x for x in spans.values() if x.name.endswith(".group.service")]
    if len(groups) != 21 or graph.counts["kv_appends"] != 18:
        raise ValueError("R1 group count")
    for x in groups:
        transfer = spans[x.name[:-7]+"stream"]
        if transfer.start != x.start or transfer.end > x.end:
            raise ValueError("uncovered SP group")
    rep["chain"] = dict(split=True, experts="exact", qkv="exact", refinements=order,
                        live_calibration=G.R.CAL["source"], extra_contention_stress=c.contention)
    rep["attention"] = dict(path=path, burst=burst, source=CAL["source"], digest=CAL["digest"],
                            group_ms=sum(x.end-x.start for x in groups)/T.MS,
                            note="Whole CPU/RSP group reserved. SP timing within group estimated.")
    costs = rep["removal_delta_ms"]
    costs["cpu_only"] = costs.pop("cpu")
    costs["gemv_transaction"] = costs.pop("gemv")
    return rep, sched, graph

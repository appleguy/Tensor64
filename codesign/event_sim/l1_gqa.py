"""Measured C128 pair service on the R1 graph, with serialized CPU ownership.

The durations cover whole calls. Each occupies the CPU while it polls.
SP time inside a call is a bandwidth proxy. No additional submit or
startup is charged. The rest of the decode remains a simulation.
"""
from functools import partial
import json
from math import ceil
from pathlib import Path

from . import l1_refine as R
from .calibrate_l1_gqa import DIGEST, PHASE, ROM

T = R.T
CAL = json.loads(Path(__file__).with_name("l1_gqa_20261212.json").read_bytes())
if (CAL["digest"], CAL["phase"], CAL["rom"], CAL["hz"]) != (DIGEST, PHASE, ROM, T.COUNT_HZ):
    raise ValueError("paired GQA calibration")


class Measured(R.Live):
    def __init__(self, config, *, read="blocked", write="uncached", **kwargs):
        if read not in CAL["reads"] or write not in CAL["writes"]:
            raise ValueError("unknown GQA path")
        if (read == "strided") != (write in ("cde", "contiguous")):
            raise ValueError("V append and consumption layouts disagree")
        if (config.cpu_factor != 1 or not config.smooth or
                (config.positions != 128 and not self.supports_prefix)):
            raise ValueError("GQA requires C128 and unscaled paired calibration")
        self.append_price = CAL["writes"][write]
        self.read = read
        self.write = write
        super().__init__(config, **kwargs)

    def append_history(self, tag, slot, q, k, v):
        # Keep old rotate and quantize prices. Replace the final store term only.
        quant = self.cpu(tag+".rotate_kv", 768*25 + 1024*48, [q, k, v], "rope_kv")
        end = self.add(tag+".append", sum(self.append_price.values()), "cpu",
                       [quant], "kv_append", slot=slot, positions=self.c.positions, layout=self.write)
        # K touches 32 lines per head. V uses eight partial lines (cached),
        # four whole lines (linear), or eight uncached SDs. Scales share one line.
        v_range = 128 if self.write == "cached" else 64
        self.counts["kv_write_range"] += 4*(512+v_range+16)
        self.counts["kv_write_payload"] += 4*(64+64+4)
        self.counts["kv_appends"] += 1
        return end

    def _call(self, name, dep, phase, head, slot):
        # 32-byte DMEM argument block and one command DMA included.
        size, commands = (9504, 19) if phase == "qk" else (9248, 11)
        duration = ceil(CAL["reads"][self.read][phase])
        cost = ceil(size * 46.875/self.c.sp_mb + 12 * commands)
        if cost > duration:
            raise ValueError("invalid SP price")
        args = dict(kv_head=head, slot=slot, queries=2, phase=phase, layout=self.read)
        # CPU and RSP reservation is an envelope, not measured issue duty.
        # Keep the SP budget inside that envelope to conserve byte traffic.
        span = self.add(name+".rsp", duration, ("cpu", "rsp"), [dep, self.last_sp],
                        "attention", **args)
        stream = self.add(name+".stream", cost, "sp_dma", [dep, self.last_sp],
                          "sp_stream", bytes=size, commands=commands)
        self.last_sp = self.add(name+".done", 0, (), [span, stream], "fence")
        self.pending.append(self.last_sp)
        self.counts["attention_sp_bytes"] += size
        self.counts["attention_dmas"] += commands
        return self.last_sp

    def read_history(self, tag, slot, append):
        self.page(tag+".kv", "attention", append)
        tail = append
        price = CAL["reads"][self.read]
        for h in range(4):
            key = self._call(f"{tag}.kdot{2*h}", tail, "qk", h, slot)
            name = f"{tag}.att{2*h}"
            soft = self.cpu(name+".soft", price["bridge"], [key], "softmax_bridge")
            val = self._call(name+".vdot", soft, "av", h, slot)
            tail = self.cpu(name+".merge", price["finish"], [val], "value_bridge")
            self.counts["kv_pairs"] += 1
        return tail


def simulate(config=None, *, read="blocked", write="uncached", order="under_up"):
    cfg = config or R.C.defaults()
    factory = partial(Measured, split=True, arithmetic="exact", qkv="exact",
                      order=order, read=read, write=write)
    rep, sched, graph = T.simulate(cfg, decoder=factory)
    rep["chain"] = dict(split=True, experts="exact", qkv="exact", refinements=order,
                        live_calibration=R.CAL["source"], extra_contention_stress=cfg.contention)
    rep["attention"] = dict(read=read, write=write, scope="serialized GQAX pairs",
                            source=CAL["source"], sha256=CAL["digest"], logs=CAL["logs"])
    costs = rep["removal_delta_ms"]
    costs["cpu_only"] = costs.pop("cpu")
    costs["gemv_transaction"] = costs.pop("gemv")
    return rep, sched, graph

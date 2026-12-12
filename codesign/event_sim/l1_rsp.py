"""Opt-in R1 decode with measured, pinned 512-column QKV transactions.

Only the QKV panel service is based on a console run of this kernel. Everything
else remains a projection. See l1-rsp-20261212.md for bandwidth and CPU bounds.
"""
from functools import partial
import json
from math import ceil
from pathlib import Path

from . import l1_tick as T
from .l1_r1 import R1, Policy, TILE

CAL = json.loads(Path(__file__).with_name("l1_qkv_20261212.json").read_bytes())
if CAL["clock"] != T.COUNT_HZ or CAL["mode"] != 1:
    raise ValueError("expected resident, no-PI panel in native CPU Count ticks")


def transfer(stripes, launches=1):
    """Each RSP launch uploads ACT and the argument block in addition to its stripes."""
    if type(stripes) is not int or type(launches) is not int or not 1 <= launches <= stripes:
        raise ValueError("empty command")
    return (stripes*(8*TILE+128)+launches*(1568+32), stripes*9+2*launches)


class PhysicalPanels(R1):
    def __init__(self, config, *, path="fused", math="exact", extra_prep=False, **kw):
        super().__init__(config, **kw)
        if path not in ("reuse","fused") or math not in ("exact","fold16"):
            raise ValueError("no panel calibration for that mode")
        if self.c.cpu_factor != 1 or type(extra_prep) is not bool:
            raise ValueError("measured panel uses a fixed CPU clock")
        self.path, self.math, self.extra_prep = path, math, extra_prep

    def matrix_transfer(self, g, r):
        if g == 8:
            self.counts["other_512_launches"] += 1
            return transfer(r)
        return super().matrix_transfer(g,r)

    def qkv(self, tag, norm, stream, partial):
        if stream or partial or (tag=="stem0" and self.displaced):
            self.counts["fallback_qkv"] += 1
            return super().qkv(tag,norm,stream,partial)
        self.page(tag+".qkv", "gemv", norm)
        panel = CAL["cells"][self.math][self.path]
        name = tag+".qkv"
        launches = 3 if self.path=="reuse" else 1
        size,dmas = transfer(32,launches)
        # Retain norm_quant exactly once, or bracket any unmodeled repacking.
        prepared = self.cpu(name+".extra", panel["pack"], [norm], "qkv_repack") if self.extra_prep else norm
        # One resident transaction: setup, 1 or 3 command uploads, execution,
        # polling and the CPU consumer trailing the last stripe. The master
        # can't dispatch other work meanwhile. Service includes ordinary DMA.
        start = self.add(name+".begin", 0, ("cpu","rsp","sp_dma"),
                         [prepared, self.last_sp, *self.outputs[-2:]], "fence")
        stream = self.add(name+".stream", ceil(size * 46.875 / self.c.sp_mb + 12*dmas),
                          "sp_dma", [start], "sp_stream", bytes=size, commands=dmas)
        done = self.add(name+".rsp", panel["service"], ("cpu","rsp"), [start], "gemv",
                        tiles=256, launches=launches, arithmetic=self.math, mode=self.path,
                        source="resident-2B-QKV", cpu_consumer_included=True)
        self.last_sp = self.add(name+".out", 0, (), [done,stream], "fence")
        self.pending.append(self.last_sp)
        self.outputs.append(self.last_sp)
        self.counts["projection_mac"] += 524288
        self.counts["gemv_sp_bytes"] += size
        self.counts["gemv_dmas"] += dmas
        self.counts["resident_qkv"] += 1
        self.counts["qkv_launches"] += launches
        self.counts["qkv_sp_bytes"] += size
        self.counts["qkv_dmas"] += dmas
        return (self.last_sp,)*3


def simulate(config=None, *, refinement=128, policy=Policy(), path="fused",
             math="exact", extra_prep=False):
    """Preserve the historic R1 run as a distinct baseline."""
    config = config or T.Config(shape="deep512", adapters="both")
    factory = partial(PhysicalPanels, refinement=refinement, policy=policy, path=path,
                      math=math, extra_prep=extra_prep)
    info,sched,graph = T.simulate(config, decoder=factory)
    info["panels"] = dict(path=path, qkv_math=math, extra_prep=extra_prep,
                          rom=CAL["probe_rom"], receipt_sha256=CAL["source_sha256"],
                          reservation="CPU and RSP including poll and setup",
                          service=CAL["cells"][math][path]["service"])
    # Coupled transactions make the old independent engine labels ambiguous.
    info["removal_delta_ms"]["cpu_only"] = info["removal_delta_ms"].pop("cpu")
    info["removal_delta_ms"]["gemv_transaction"] = info["removal_delta_ms"].pop("gemv")
    return info,sched,graph

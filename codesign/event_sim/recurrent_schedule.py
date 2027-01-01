"""Build the exact CEIL projection dependency graph on a 187.5 MHz lattice.

2 ticks per CPU cycle, 3 per RSP cycle, 4 per nominal CP0 Count tick.
PHYS mechanism receipts set transfer priors, not candidate validation. Units,
sensitivity bounds and compatible geometry are explicit. Nothing launches a ROM.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import argparse
import csv
import json
from math import ceil
from pathlib import Path

from codesign import pwd0
from codesign.pipeline.recurrent_hot_loop import price
from .operation_model import Op, simulate

HZ = 187_500_000
D, STRIPE, LANES, KPER = 512, 64, 8, 128
PI_BPS = 14_760_000 if pwd0.replaying("pwd5") else pwd0.rate()
U08_SP_OCCUPANCY = "codesign/tick_e2e/g3_sp_dma_occupancy_calibration.json"
MODES = ("resident", "stream", "cpu_serial", "sp_serial")


@dataclass(frozen=True)
class Priors:
    # SP 1 KiB read PHYS lower/upper Count stamps (81,169), midpoint not a fit.
    read_1024: int = 125
    # 24 B CPU arg upload and 128 B stripe output are not measured at exact
    # shape/placement. Use small-transfer priors guided by the SP occupancy
    # receipt (strided 64–128 B and contiguous 512 B writes).
    args_24: int = 32
    write_128: int = 55
    # Count priors, NOT inferred from EMU; sweep these independently of SP.
    cpu_setup: int = 180
    cpu_launch: int = 32
    cpu_inval: int = 80
    cpu_refill: int = 90
    cpu_act: int = 490
    cpu_wb: int = 310
    cpu_top_per_stripe: int = 400
    # RSP issue-cycle source-bound hot block + exposed scalar controller.
    rsp_scale_pct: int = 100
    block_scalar_cycles: int = 13
    dma_issue_cycles: int = 10
    rsp_launch_cycles: int = 16
    rsp_publish_cycles: int = 10
    rsp_halt_cycles: int = 4


LOW = Priors(read_1024=81, args_24=12, write_128=25, cpu_setup=80, cpu_launch=16,
             cpu_inval=40, cpu_refill=40, cpu_act=250, cpu_wb=130,
             cpu_top_per_stripe=200)
HIGH = Priors(read_1024=169, args_24=68, write_128=98, cpu_setup=400, cpu_launch=64,
              cpu_inval=180, cpu_refill=160, cpu_act=900, cpu_wb=600,
              cpu_top_per_stripe=800, rsp_scale_pct=125)


def build(mode="stream", *, loops=8, head_rows=128, p=Priors()):
    if mode not in MODES or type(loops) is not int or not 3 <= loops <= 8:
        raise ValueError("invalid mode or loop count")
    if type(head_rows) is not int or not STRIPE <= head_rows <= 8192 or head_rows % STRIPE:
        raise ValueError("head must have 64–8192 rows in 64-row stripes")
    strip = price()["profiles"]["conservative_v1"]["cycles"]
    ops, payload = [], {}
    def add(name, ticks, unit, *deps, mem=None, bytes_=0):
        ops.append(Op(name, ticks, unit, tuple(deps), mem))
        if bytes_:
            payload[name] = bytes_
        return name
    def count(name, ticks, unit, *deps, **kwargs):
        return add(name, ticks*4, unit, *deps, **kwargs)
    def rsp(name, cycles, *deps):
        return add(name, cycles*3, "rsp", *deps)
    def sp(name, ticks, n, *deps):
        return count(name, ticks, "sp_dma", *deps, mem="sp_dma", bytes_=n)

    begin = add("token.start", 0, "fence")
    pi = None
    if mode == "stream":
        issued = count("pi.issue", 28, "cpu", begin)
        pi = add("pi.head", ceil(head_rows*D*HZ/PI_BPS), "pi", issued, mem="pi", bytes_=head_rows*D)
        begin = issued  # CPU source orders PI start before RSP setup
    tail = begin
    for sweep in range(loops + 1):
        is_head = sweep == loops
        base = "head" if is_head else f"s{sweep:02d}"
        if is_head and mode == "cpu_serial":
            issued = count("pi.issue", 28, "cpu", tail)
            pi = add("pi.head", ceil(head_rows*D*HZ/PI_BPS), "pi", issued, mem="pi", bytes_=head_rows*D)
            tail = pi
        incoming = [tail]
        if is_head and pi and pi != tail:
            incoming.append(pi)
        setup = count(f"{base}.cpu.params", p.cpu_setup, "cpu", *incoming)
        args = sp(f"{base}.args", p.args_24, 24, setup)
        launch = count(f"{base}.cpu.launch", p.cpu_launch, "cpu", args)
        prologue = rsp(f"{base}.rsp.prologue", p.rsp_launch_cycles, launch)
        act = sp(f"{base}.act", p.read_1024, 1024, prologue)
        prev_rsp = act
        cpu_done = launch
        pubs = []
        for stripe in range((head_rows if is_head else D)//STRIPE):
            name = f"{base}.r{stripe:03d}"
            issue = rsp(f"{name}.i00", p.dma_issue_cycles, prev_rsp)
            have = sp(f"{name}.w00", p.read_1024, 1024, issue)
            prev_rsp = issue
            for block in range(STRIPE//LANES * (D//KPER)):
                ready = add(f"{name}.ready{block:02d}", 0, "fence", have, prev_rsp)
                compute_ready = ready
                if block < 31:
                    issued = rsp(f"{name}.i{block+1:02d}", p.dma_issue_cycles, ready)
                    have = sp(f"{name}.w{block+1:02d}", p.read_1024, 1024, issued)
                    compute_ready = have if mode == "sp_serial" else issued
                prev_rsp = rsp(f"{name}.mac{block:02d}",
                               ceil(strip * p.rsp_scale_pct / 100) + p.block_scalar_cycles,
                               compute_ready)
            drain = rsp(f"{name}.out.issue", p.dma_issue_cycles, prev_rsp)
            landed = sp(f"{name}.out", p.write_128, 128, drain)
            pub = rsp(f"{name}.publish", p.rsp_publish_cycles, landed)
            pubs.append((name,pub))
            prev_rsp = pub
            if not is_head and mode != "cpu_serial":
                inv = count(f"{name}.cpu.invalidate", p.cpu_inval, "cpu", pub, cpu_done)
                fill = count(f"{name}.cpu.fill", p.cpu_refill, "cpu", inv, mem="cpu_cached")
                cpu_done = count(f"{name}.cpu.act", p.cpu_act, "cpu", fill)
        halt = rsp(f"{base}.halt", p.rsp_halt_cycles, prev_rsp)
        if not is_head and mode == "cpu_serial":
            cpu_done = halt
            for name, pub in pubs:
                inv = count(f"{name}.cpu.invalidate", p.cpu_inval, "cpu", pub, cpu_done)
                fill = count(f"{name}.cpu.fill", p.cpu_refill, "cpu", inv, mem="cpu_cached")
                cpu_done = count(f"{name}.cpu.act", p.cpu_act, "cpu", fill)
        if is_head:
            tail = count("head.cpu.argmax", p.cpu_top_per_stripe*(head_rows//STRIPE),
                         "cpu", halt, mem="cpu_cached")
        else:
            tail = count(f"{base}.cpu.wb", p.cpu_wb, "cpu", halt, cpu_done, mem="cpu_cached")
    add("token.end", 0, "fence", tail)
    return ops, payload


def show(mode, *, loops=8, head_rows=128, p=Priors()):
    ops, payload = build(mode, loops=loops, head_rows=head_rows, p=p)
    nominal = Counter()
    ingress = Counter()
    for op in ops:
        nominal[op.engine] += op.ticks
        ingress[op.engine] += payload.get(op.name, 0)
    # build() emits the dependencies before their users. This path is the
    # precedence-only floor, without execution-engine or RDRAM contention.
    earliest = {}
    for op in ops:
        earliest[op.name] = max(op.ready, *(earliest[d] for d in op.deps), 0) + op.ticks
    ideal = simulate(ops, slowdown={})
    result = simulate(ops)
    endpoint = result.end
    spans = result.spans
    overlap = 0
    simultaneous = Counter()
    # Time when all four engines are active simultaneously. Exclude zero-tick
    # fences and do not count CPU idle polling as useful CPU compute.
    edges = []
    for op in ops:
        a = spans[op.name]
        if a.start < a.end:
            edges.extend(((a.start,op.engine,1),(a.end,op.engine,-1)))
    active, last = Counter(), 0
    for t, engine, delta in sorted(edges):
        if t > last and all(active[e] > 0 for e in ("cpu","rsp","sp_dma","pi")):
            overlap += t-last
        if t > last:
            for left,right in (("cpu","rsp"), ("cpu","sp_dma"), ("rsp","sp_dma"),
                               ("pi","sp_dma"), ("pi","rsp")):
                if active[left] > 0 and active[right] > 0:
                    simultaneous[f"{left}+{right}"] += t-last
        active[engine] += delta
        last = t
    service_floor = max(nominal.values())
    weights = (loops * D + head_rows) * D
    wall_ms = endpoint*1000/HZ
    return {
        "evidence": "SIM extrapolation; no physical candidate timing",
        "clock_hz": HZ, "mode": mode, "loops": loops, "head_rows": head_rows,
        "ops": len(ops), "ticks": endpoint, "ms": wall_ms,
        "int8_lane_macs": weights, "mmac_per_sec": weights / wall_ms / 1000,
        "vector_arithmetic_only_floor_ticks": weights//LANES*3,
        "resource_service_floor_ticks": service_floor,
        "dependency_floor_ticks": max(earliest.values()),
        "no_contention_graph_ticks": ideal.end,
        "binding_engine_by_service": max(nominal, key=nominal.get),
        "uncontended_service": dict(nominal),
        "actual_resource_busy": dict(result.busy),
        "engine_dma_bytes": dict(ingress),
        "rdram_busy_ticks": result.memory_busy,
        "rdram_overlap_ticks": {"+".join(classes): ticks for classes, ticks in result.memory_overlap.items()},
        "four_engine_overlap_ticks": overlap,
        "pair_overlap_ticks": dict(simultaneous),
    }, ops, payload, spans


def write_csv(path, ops, payload, spans):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("op", "engine", "shared_rdram_class", "nominal_ticks", "start_tick",
                         "end_tick", "bytes", "required_predecessors"))
        for op in sorted(ops, key=lambda op: (spans[op.name].start, op.name)):
            span = spans[op.name]
            writer.writerow((op.name, op.engine, op.memory, op.ticks,
                             span.start, span.end, payload.get(op.name, 0), " ".join(op.deps)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="resident")
    parser.add_argument("--loops", type=int, default=8)
    parser.add_argument("--head-rows", type=int, default=128)
    parser.add_argument("--pricing", choices=("low", "central", "high"), default="central")
    parser.add_argument("--csv", type=Path)
    a = parser.parse_args()
    p = {"low": LOW, "central": Priors(), "high": HIGH}[a.pricing]
    stats, ops, payload, spans = show(a.mode, loops=a.loops, head_rows=a.head_rows, p=p)
    stats["pricing"] = a.pricing
    if a.csv:
        write_csv(a.csv, ops, payload, spans)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

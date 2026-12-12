"""Opt-in full L1 decode-step Tick model. See l1_tick.md for limits and units."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path

from .l1_pi import COUNT_HZ, DEFAULT, PROFILES
from .resource_dag import Task, chrome_trace
from .resource_frontier import critical_chain, schedule_frontier
from codesign.tick_e2e.imem_paging import ImemPageModel

ROOT = Path(__file__).resolve().parents[2]
PRICES = ROOT / "codesign/tick_e2e"
MS = COUNT_HZ / 1000
SHAPES = {"base": (3, 4, 36, 512), "wide": (3, 4, 32, 576),
          "deep": (2, 5, 33, 448), "deep512": (2, 5, 29, 512)}
RESOURCES = dict(cpu=1, pi=1, rsp=1, sp_dma=1)
FILES = ("cpu_whole_numerics", "sampler", "softmax_weight")


@lru_cache(None)
def price(name):
    return json.loads((PRICES / f"{name}_calibration.json").read_bytes())


@lru_cache(None)
def page_ticks():
    return ImemPageModel().fit("halted").predict_ticks(3072)


def provenance():
    paths = [Path(__file__), Path(__file__).with_name("l1_pi.py"),
             Path(__file__).with_name("resource_dag.py"),
             Path(__file__).with_name("resource_frontier.py"),
             PRICES / "imem_paging.py", PRICES / "imem_page_probe_console_20261111.json",
             PRICES / "imem_dma_probe_console_20261111.json"]
    paths.extend(PRICES / f"{k}_calibration.json" for k in FILES)
    paths.extend(ROOT / "docs/research_notes" / f for f in (
        "2026-12-08_sc64_e3_boot_bisect_plan.md",
        "2026-11-10_pi_timing_v2_physical_results.md",
        "2026-11-17_cpu_data_path_probe.md"))
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths}


@dataclass(frozen=True)
class Config:
    shape: str = "base"
    profile: str = DEFAULT
    positions: int = 128
    panel_tiles: int = 72
    paired: bool = True
    early_route: bool = False
    interleave: bool = True
    adapters: str = "none"
    cold: bool = False
    sd_misses: int = 8
    smooth: bool = True
    gemv_mmac: float = 120.66
    router_mmac: float = 10.0
    cpu_factor: float = 1.0
    pi_factor: float = 1.0
    sp_mb: float = 290.0
    contention: bool = True
    q6_ticks: float = 12.0
    dispatch_ticks: int = 300
    integrity: bool = False

    def __post_init__(self):
        for key, value in vars(self).items():
            if isinstance(getattr(type(self), key), bool) and type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
        if self.adapters not in ("none", "last", "both", "fork"):
            raise ValueError("unsupported adapter sharing")
        if self.shape not in SHAPES or self.profile not in PROFILES:
            raise ValueError("unknown shape or PI profile")
        if self.panel_tiles not in (18, 24, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96) or type(self.panel_tiles) is not int:
            raise ValueError("unsupported panel size")
        if type(self.positions) is not int or not 1 <= self.positions <= 128:
            raise ValueError("one to 128 visible KV positions required")
        if type(self.sd_misses) is not int or not 0 <= self.sd_misses <= 8:
            raise ValueError("zero to eight missing Engram sectors")
        for x in (self.gemv_mmac, self.router_mmac, self.cpu_factor, self.pi_factor,
                  self.sp_mb, self.q6_ticks, self.dispatch_ticks):
            if type(x) not in (float, int) or not isfinite(x) or x <= 0:
                raise ValueError("service prices must be positive and finite")


def allocation(c, *, reserve=0):
    """Static high-water envelope in physical address order. All counts in bytes."""
    stems, letters, experts, width = SHAPES[c.shape]
    layers = stems + letters * 3 + 1
    metadata = (2 * layers + 2) * 2048 + 4096 + letters * experts * (514 + 12)
    # Rank 64. Fork shares the input matrix across the last two visits per letter.
    adapter = {"none": 0, "last": 2, "fork": 3, "both": 4}[c.adapters] * letters * 16
    coda = 384 + (576 if letters == 5 else 0)
    expert_tiles = width * 3 // 4
    rom = ((stems + 1) * 1248 + letters * 384 + 512 + 128 +
           letters * experts * expert_tiles + adapter) * 1032 + metadata
    spans = {}
    addr = 0

    def put(key, size, align=16):
        nonlocal addr
        addr = (addr + align - 1) // align * align
        spans[key] = (addr, addr + size)
        addr += size

    put("runtime_ui", 0xb0000)
    put("scratch", 0x30000)
    put("kv", layers * 67584, 2048)
    put("router_norms_taps", metadata)
    put("bank0", c.panel_tiles * 1032, 2048)
    put("head", 512 * 1032, 2048)
    put("engram", 128 * 1032)
    put("stems", (stems - 1) * 1248 * 1032)
    put("bank1", c.panel_tiles * 1032, 2048)
    put("core", letters * 384 * 1032)
    if type(reserve) is not int or reserve < 0:
        raise ValueError("extra RDRAM reservation must be non-negative bytes")
    spill = addr + (coda + adapter)*1032 + reserve > 7_597_480
    if spill:
        coda -= 256
    put("coda", coda * 1032)
    if adapter:
        put("adapters", adapter * 1032)
    if addr + reserve > 7_597_480 or rom > 2**26:
        raise ValueError("shape exceeds planning capacity")
    return dict(spans=spans, rdram_high=addr, rdram_margin=7_597_480 - addr,
                spill_coda_qo=spill, expert_bytes=letters*experts*expert_tiles*1032,
                model_rom=rom, rom_margin=2**26 - rom, layers=layers,
                cold_payload=sum(b-a for k, (a, b) in spans.items()
                                 if k not in {"runtime_ui", "scratch", "kv", "bank0", "bank1"}))


class Decode:
    """Lower causal work to Tick. Links encode data and bank ownership."""
    def __init__(self, c, *, reserve=0):
        self.c = c
        self.mem = allocation(c, reserve=reserve)
        self.tasks, self.labels, self.ring = [], {}, []
        self.counts = Counter()
        self.overlay = None
        self.pending = []
        self.outputs = []
        self.last_sp = self.last_pi = self.static = None

    def add(self, name, cost, resource, deps, kind, **info):
        resources = (resource,) if isinstance(resource, str) else resource
        cost = ceil(cost * (self.c.cpu_factor if resources == ("cpu",) else 1))
        parents = tuple(dict.fromkeys(p for p in deps if p is not None))
        self.tasks.append(Task(name, cost, resources, parents))
        self.labels[name] = dict(stage=kind, **info)
        return name

    def cpu(self, name, ticks, deps, kind):
        return self.add(name, ticks, "cpu", deps, kind)

    def vector(self, name, key, n, *deps):
        p = price("cpu_whole_numerics")["cases"][key]
        return self.cpu(name, max(1, p["intercept_ticks"] + n*p["ticks_per_element"]),
                        deps, key)

    def fetch(self, name, size, route):
        if size > self.c.panel_tiles * 1032:
            raise ValueError("panel overflows PI destination")
        i = len(self.ring)
        free = self.ring[i-2] if i >= 2 else None
        return self.issue_to(name, size, route, i % 2, free)

    def issue_to(self, name, size, route, bank, free, **details):
        """One serialized PI request. A distinct buffer can have its own release fence."""
        setup = self.cpu(name+".pi_issue", self.c.dispatch_ticks,
                         [free, self.last_pi, self.static, route], "pi_issue")
        ticks = PROFILES[self.c.profile].service(size) * self.c.pi_factor
        self.last_pi = self.add(name+".pi", ticks, "pi", [setup], "weights",
                                bytes=size, bank=bank, route=route, release=free, **details)
        self.counts["weight_pi"] += size
        self.counts["requests"] += 1
        return self.last_pi

    def page(self, name, mode, dep):
        if self.overlay != mode:
            issue = self.cpu(name+".load", self.c.dispatch_ticks, [dep, self.last_sp], "page_issue")
            self.last_sp = self.add(name+".page", page_ticks(), ("sp_dma", "rsp"), [issue],
                                    "imem", bytes=3072, overlay=mode)
            self.pending = [self.last_sp, self.last_sp]
            self.overlay = mode
            self.counts["imem_bytes"] += 3072

    def command(self, name, kind, dep, transfer, dmas, nominal, source=None, **meta):
        # One prologue DMA and a streamed remainder under compute. Nominal GEMV
        # already includes normal DMA, so take a max with service, never a sum.
        issue = self.cpu(name+".submit", self.c.dispatch_ticks,
                         [dep, source, self.pending[-2]], "submit")
        dt = ceil(transfer * 46.875/self.c.sp_mb + 12 * dmas)
        startup = min(dt-1, ceil(min(transfer, 1024) * 46.875/self.c.sp_mb + 12))
        start = self.add(name+".fill", startup, "sp_dma", [issue, self.last_sp],
                         "sp_fill", bytes=min(transfer, 1024))
        stream = self.add(name+".stream", dt-startup, "sp_dma", [start], "sp_stream",
                          bytes=transfer-min(transfer, 1024), commands=dmas)
        compute = self.add(name+".rsp", max(1, nominal-startup), "rsp", [start], kind, **meta)
        self.last_sp = self.add(name+".done", 0, (), [compute, stream], "fence")
        self.pending.append(self.last_sp)
        self.counts[kind+"_sp_bytes"] += transfer
        self.counts[kind+"_dmas"] += dmas
        return self.last_sp

    def matrix_transfer(self, g, r):
        tiles = g*r
        size = 1032*tiles + 128*r + 8*ceil(g/2) + 128*g*(1 if g<=8 else r)
        dmas = tiles + 2*r + 1 + (1 if g<=8 else tiles)
        return size, dmas

    def matrix(self, name, g, rows, dep, streamed=False, route=None):
        self.page(name, "gemv", dep)
        outputs = []
        n = 0
        while rows:
            r = min(rows, self.c.panel_tiles//g) if streamed else rows
            panel = f"{name}.{n}"
            tiles = g*r
            source = self.fetch(panel, 1032*tiles, route) if streamed else None
            size, dmas = self.matrix_transfer(g,r)
            nominal = tiles * 2048 * 46.875/self.c.gemv_mmac
            if self.c.integrity and streamed:
                nominal += 48*tiles  # hypothetical 64 RSP clocks/tile signature
            inputs = dep
            if len(self.outputs) >= 2:
                inputs = self.add(panel+".space", 0, (), [dep, self.outputs[-2]], "fence")
            done = self.command(panel, "gemv", inputs, size, dmas, nominal, source, tiles=tiles)
            self.counts["projection_mac"] += tiles*2048
            if streamed:
                self.ring.append(done)
            convert = 32*r*self.c.q6_ticks + 4*ceil(128*r/16)
            if self.c.integrity and streamed:
                convert += 8*tiles*1.39  # inferred scale check
            outputs.append(self.cpu(panel+".convert", convert, [done], "q6_cache"))
            self.outputs.append(outputs[-1])
            rows -= r
            n += 1
        return self.add(name+".out", 0, (), outputs, "fence")

    def qkv(self, tag, norm, stream, partial):
        q = self.matrix(tag+".q", 8, 16, norm, stream)
        k = self.matrix(tag+".k", 8, 8, norm, stream and not partial)
        v = self.matrix(tag+".v", 8, 8, norm, stream and not partial)
        return q, k, v

    def attention(self, tag, x, norm, slot, stream, partial, early_experts):
        c = self.c
        q, k, v = self.qkv(tag, norm, stream, partial)
        # Give ready Q/K submits priority over the speculative CPU work.
        route = self.route(tag, norm, early_experts) if early_experts else None
        append = self.append_history(tag, slot, q, k, v)
        merge = self.read_history(tag, slot, append)
        qin = self.vector(tag+".oq", "activation_quant", 512, merge)
        o = self.matrix(tag+".o", 8, 16, qin, stream)
        return self.vector(tag+".res1", "residual_add", 512, x, o), route

    def append_history(self, tag, slot, q, k, v):
        c = self.c
        # Q rotation and quantization, K rotation, FP16-rounded K/V scales,
        # strided K append, V append and writeback. Separate history per slot.
        append = self.cpu(tag+".append", 768*25 + 1024*48 + 4*40*4,
                          [q, k, v], "rope_kv")
        self.labels[append].update(slot=slot, positions=c.positions)
        self.counts["kv_write_range"] += 4*576
        return append

    def read_history(self, tag, slot, append):
        c = self.c
        self.page(tag+".kv", "attention", append)
        pair = 2 if c.paired else 1
        keys, values = [], []
        for h in range(0, 8, pair):
            # Current full-plane scan. Adjacent GQA consumers share one tile.
            keys.append(self.command(f"{tag}.kdot{h}", "attention", append,
                                     8192+640*pair, 18, 8192*pair*.475*.75,
                                     kv_head=h//2, queries=pair, slot=slot))
        p = price("softmax_weight")["cases"]["smooth_worst" if c.smooth else "peaky_random"]
        for i, key in enumerate(keys):
            name = f"{tag}.att{i*pair}"
            soft = self.cpu(name+".soft", pair*(p["intercept_ticks"] +
                            c.positions*p["ticks_per_key"] + 128*12), [key], "softmax_bridge")
            values.append(self.command(name+".vdot", "attention", soft, 8192+512*pair,
                                       10, 8192*pair*.719*.75, kv_head=i*pair//2,
                                       queries=pair, slot=slot))
        return self.cpu(tag+".merge", 512*18, values, "value_bridge")

    def ffn(self, tag, norm, width, stream, route=None, coda_pin=False):
        gate = self.matrix(tag+".gate", 8, width//32, norm, stream and not coda_pin, route)
        up = self.matrix(tag+".up", 8, width//32, norm, stream and not coda_pin, route)
        prod = self.vector(tag+".product", "swiglu", width, gate, up)
        return self.vector(tag+".aq", "activation_quant", width, prod)

    def experts(self, tag, norm, route, width, adapted):
        outputs = []
        def down(i, act):
            outputs.append(self.matrix(f"{tag}.e{i}.down", width//64, 16, act, True, route))

        first = self.ffn(tag+".e0", norm, width, True, route)
        if not self.c.interleave:
            down(0, first)
        other = self.ffn(tag+".e1", norm, width, True, route)
        if self.c.interleave:
            down(0, first)
        down(1, other)
        return self.cpu(tag+".mix", 512*(32 if adapted else 24),
                        [*outputs, adapted, route], "mixture")

    def route(self, tag, x, experts):
        return self.cpu(tag+".route", 512*experts*46.875/self.c.router_mmac + 80*experts,
                        [x], "router")

    def visit_plan(self, stems, letters):
        """Legacy shape studies. A concrete model supplies its own visit plan."""
        for i in range(stems):
            yield f"stem{i}", None, i == 0, False
        for p in range(3):
            adapted = self.c.adapters != "none" and (p == 2 or (p == 1 and self.c.adapters != "last"))
            for j in range(letters):
                yield f"p{p}.{chr(65+j)}", p, False, adapted
        yield "coda", None, False, False

    def build(self):
        c = self.c
        stems, letters, experts, width = SHAPES[c.shape]
        cold = None
        if c.cold:
            # One-time panel-independent payload. Split by 256 KiB for pricing.
            remaining = self.mem["cold_payload"]
            while remaining:
                take = min(remaining, 262144)
                cold = self.add(f"cold.{remaining}", PROFILES[c.profile].service(ceil(take/8)*8)
                                * c.pi_factor, "pi", [cold], "cold_load", bytes=take)
                remaining -= take
        x = self.cpu("embed", 512*32, [cold], "embedding")
        sd = self.cpu("engram.index", 1500, [x], "lookup")
        for i in range(c.sd_misses):
            # Conservative synchronous driver, excludes ROM transfers.
            sd = self.add(f"engram.sector{i}", 793*46.875, ("cpu", "pi"), [sd],
                          "sd", bytes=512)
        self.static = sd
        for slot, (tag, p, inject, adapted) in enumerate(self.visit_plan(stems, letters)):
            norm = self.vector(tag+".norm1", "norm_quant", 512, x)
            early = experts if p is not None and c.early_route else None
            spill = tag == "coda" and self.mem["spill_coda_qo"]
            res, route = self.attention(tag, x, norm, slot, slot == stems-1 or spill, spill, early)
            post = self.vector(tag+".norm2", "norm_quant", 512, res)
            if p is None:
                stream = slot == stems-1 or tag == "coda"
                act = self.ffn(tag, post, 1152, stream, coda_pin=(letters==5 and tag=="coda"))
                y = self.matrix(tag+".down", 18, 16, act, stream)
            else:
                route = route or self.route(tag, post, experts)
                adapter = None
                if adapted:
                    low = self.matrix(tag+".adapter_in", 8, 2, post)
                    aq = self.cpu(tag+".adapter_quant", 64*63, [low], "adapter_quant")
                    adapter = self.matrix(tag+".adapter_out", 1, 16, aq)
                y = self.experts(tag, post, route, width, adapter)
            x = self.vector(tag+".res2", "residual_add", 512, res, y)
            if inject:
                inp = self.cpu("engram.filter", 256*120, [x, sd], "filter_quant")
                k = self.matrix("engram.k", 4, 16, inp)
                v = self.matrix("engram.v", 4, 16, inp)
                x = self.cpu("engram.gate", 512*120, [x, k, v], "engram_gate")
        norm = self.vector("final.norm", "norm_quant", 512, x)
        head = self.matrix("head", 8, 64, norm)
        self.cpu("sample", price("sampler")["nodes"]["2048"], [head], "sample")
        return self


def intersections(left, right):
    """Overlapped ticks per left span. Each input must be a disjoint timeline."""
    hits = Counter()
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i], right[j]
        hits[a.name] += max(0, min(a.end, b.end) - max(a.start, b.start))
        if a.end <= b.end:
            i += 1
        else:
            j += 1
    return hits


def timeline(s, r):
    return sorted((a for a in s.spans if r in a.resources), key=lambda a: a.start)


def simulate(c=Config(), *, decoder=None):
    """Run the standard decode graph or an explicitly selected variant factory."""
    graph = (Decode if decoder is None else decoder)(c).build()
    initial = schedule_frontier(graph.tasks, RESOURCES)
    schedule = initial
    # One deterministic overlap correction around the independent schedule.
    # Use the union of PI x SP DMA windows, never PI x all RSP arithmetic.
    if c.contention:
        pi, sp = timeline(initial, "pi"), timeline(initial, "sp_dma")
        extra_pi, extra_sp = intersections(pi, sp), intersections(sp, pi)
        adjusted = [Task(t.name, t.ticks + ceil(.0369*extra_pi[t.name] +
                         .058*extra_sp[t.name]), t.resources, t.depends_on) for t in graph.tasks]
        schedule = schedule_frontier(adjusted, RESOURCES)
    chain = critical_chain(schedule)
    path = Counter()
    for s in chain:
        path[graph.labels[s.name]["stage"]] += s.end-s.start
    if sum(path.values()) != schedule.makespan_ticks or chain[-1].name != "sample":
        raise ValueError("unexplained time or work beyond sampling")
    savings = {}
    for resource, label in (("pi", "weight_pi"), ("cpu", "cpu"), ("rsp", "gemv")):
        # Reprice the actual graph without one service class. Resource interactions
        # can change issue order. Keep all other contention charges fixed.
        reduced = [Task(t.name, 0 if (resource == "cpu" and t.resources == ("cpu",)) or
                        (resource != "cpu" and graph.labels[t.name]["stage"] ==
                         ("weights" if resource == "pi" else "gemv")) else t.ticks,
                        t.resources, t.depends_on) for t in (adjusted if c.contention else graph.tasks)]
        savings[label] = round((schedule.makespan_ticks -
                                schedule_frontier(reduced, RESOURCES).makespan_ticks)/MS, 3)
    pi, sp = timeline(schedule, "pi"), timeline(schedule, "sp_dma")
    report = dict(evidence="SIM-UNVALIDATED", domain="one L1 decode step",
                  config=asdict(c), profile=asdict(PROFILES[c.profile]), count_hz=COUNT_HZ,
                  allocation=graph.mem, traffic=dict(graph.counts), tasks=len(graph.tasks),
                  ticks=schedule.makespan_ticks, wall_ms=round(schedule.makespan_ticks/MS, 3),
                  tok_s=round(COUNT_HZ/schedule.makespan_ticks, 4),
                  independent_ms=round(initial.makespan_ticks/MS, 3),
                  pi_sp_overlap_ms=round(sum(intersections(pi, sp).values())/MS, 3),
                  busy_ms={r: round(t/MS, 3) for r, t in schedule.resource_busy_ticks.items()},
                  utilization=schedule.resource_utilization,
                  critical_ms={k: round(t/MS, 3) for k, t in path.items() if t},
                  removal_delta_ms=savings)
    if hasattr(graph, "program"):
        report["model"] = graph.program.identity()
    return report, schedule, graph


def trace(schedule, graph):
    out = chrome_trace(schedule, COUNT_HZ, "SIM-UNVALIDATED L1 decode")
    critical = {s.name for s in critical_chain(schedule)}
    for event in out["traceEvents"]:
        if event["ph"] == "X":
            event["args"].update(graph.labels[event["name"]], critical=event["name"] in critical)
    out["metadata"].update(config=asdict(graph.c), profile=asdict(PROFILES[graph.c.profile]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=json.loads, default={}, help="JSON Config overrides")
    parser.add_argument("--trace", type=Path, help="new Perfetto/Chrome JSON path")
    parser.add_argument("--readbacks", type=Path, help="validate an actual PI profile record")
    args = parser.parse_args()
    c = Config(**args.config)
    if args.readbacks:
        from .l1_pi import check_readbacks
        check_readbacks(json.loads(args.readbacks.read_bytes()), c.profile)
    result, schedule, graph = simulate(c)
    result["sha256"] = provenance()
    if args.trace:
        with args.trace.open("x") as f:
            json.dump(trace(schedule, graph), f, separators=(",", ":"))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

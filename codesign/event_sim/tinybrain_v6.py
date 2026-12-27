"""Tick decode replay for the 12 x 24-expert v6 port.

Run python -m codesign.event_sim.tinybrain_v6 bram.tsv [probe.tsv ...] --deep
from the repository root. Direct uses the linked blocking CPU loop. All
staged paths require new RSP kernels and a sector-aligned expert layout.
"""
import argparse
import json
from collections import Counter
from functools import lru_cache
from math import ceil
from statistics import mean

from ..planner import route_cache
from .projection_tick import TICK_HZ, PI_MB_S, PI_SETUP_US, W8_MMAC_S
from . import q8_head_band
from .resource_dag import Task, schedule_tasks
from .v6_trace import compare, direct_stats, read_trace

LAYERS, TOP, WIDTH = 12, 4, 768
HEAD = WIDTH * 32000 * 34 // 32
ATTN = LAYERS * WIDTH * 2048 * 34 // 32
FIXED = HEAD + ATTN
SMALL = 4 * WIDTH * (25 + LAYERS * 24)
MIB = 1 << 20
CAP = dict.fromkeys(("sd", "pi", "cart", "cpu", "rsp"), 1)
# MB/s and us. Serial SD uses the isolated bulk slope as an extrapolation.
# Only the experimental path has distinct SD and PI resources.
LINKS = {"stock": (19.46, 22.17, 204, True),
         "tuned": (PI_MB_S, 22.17, 204, True),
         "image_c": (51.5, 131072/12600, 0, False)}


def footprint(bits, stages):
    """One staging slot per in-flight bundle, two PI bands, fixed 384 KV."""
    if stages < 1 or len(bits) != 3 or any(b not in (4, 5, 6, 7, 8) for b in bits):
        raise ValueError("invalid staging or precision")
    bundle = sum(768*512//32*(2+4*b) for b in bits)
    slots = (64*MIB - MIB - FIXED) // bundle - stages
    # Linked 384-context image includes the first band. Keep router/norm in RAM.
    ram = 0x5a9288 + MIB + SMALL + 128*768*34//32
    if slots < 0 or ram > 8*MIB:
        raise ValueError("infeasible memory placement")
    return dict(slots=slots, stages=stages, bundle=bundle,
                cart_bytes=MIB+FIXED+(slots+stages)*bundle, rdram_bytes=ram,
                pi_bytes=FIXED+48*bundle+816, fixed_pi_bytes=FIXED)


class Phase:
    """Branch-free segment between causal barriers. No speculative fetch."""
    def __init__(self, link, mmac):
        self.pi, self.sd, self.setup, self.serial = LINKS[link]
        self.mmac = mmac
        self.tasks, self.buffers = [], []
        self.cart = ("cart",) if self.serial else ()

    def add(self, name, us, resources, *parents):
        self.tasks.append(Task(name, ceil(us*TICK_HZ/1e6), resources,
                               tuple(dict.fromkeys(p for p in parents if p))))
        return name

    def matrix(self, name, rows, columns, bits, data, ready=None):
        # At most 64 KiB per DMA. Each RDRAM band stays live to the end of
        # its consumer. Q6/Q7 model the same math throughput as Q8 unless
        # a slower rate is supplied. No measured unpack implementation.
        for i in range(0, rows, 64):
            label = f"{name}.{i}"
            work = min(64, rows-i)*columns
            size = work//32*(2+4*bits)
            wait = self.buffers[-2] if len(self.buffers) >= 2 else None
            fetched = self.add(label+".pi", PI_SETUP_US+size/self.pi,
                               ("pi",)+self.cart, ready, wait, self.last_pi)
            self.last_pi = fetched
            data = self.add(label+".dot", work/self.mmac, ("rsp",), data, fetched)
            self.buffers.append(data)
        return data

    last_pi = None

    def finish(self):
        return schedule_tasks(self.tasks, CAP)


@lru_cache(None)
def experts(bits, stages, link, mmac, misses):
    """One routed layer. Hot work first, cold SD live through final PI."""
    if not 0 <= misses <= TOP:
        raise ValueError("expected 0..4 misses")
    size = footprint(bits, stages)["bundle"]
    phase = Phase(link, mmac)
    # Begin after the router. Each SD refill can issue while RSP is busy.
    # Register drains first for serial cart arbitration, avoiding a queue
    # of refills starving ready PI drains.
    done, drains = None, []
    for rank in range(TOP):
        cold = rank - (TOP - misses)
        name = f"bundle{rank}"
        ready = name+".sd" if cold >= 0 else None
        done = phase.matrix(name+".gate", 512, 768, bits[0], done, ready)
        done = phase.matrix(name+".up", 512, 768, bits[1], done, ready)
        done = phase.add(name+".silu", 94, ("cpu",), done)
        done = phase.matrix(name+".down", 768, 512, bits[2], done, ready)
        if ready:
            drains.append(phase.last_pi)
    for i in range(misses):
        name = f"bundle{TOP-misses+i}.sd"
        previous = f"bundle{TOP-misses+i-1}.sd" if i else None
        release = drains[i-stages] if i >= stages else None
        phase.add(name, size/phase.sd+phase.setup, ("sd",)+phase.cart, previous, release)
    phase.add("combine_in_original_order", 320+160, ("cpu",), done)
    return phase.finish()


@lru_cache(None)
def fixed(context, link, mmac):
    if not 1 <= context <= 384:
        raise ValueError("linked context is 384")
    p = Phase(link, mmac)
    norm = p.add("norm", 215, ("cpu",))
    qkv = p.matrix("qkv", 1280, WIDTH, 8, norm)
    rotary = p.add("rope_and_kv", 180, ("cpu",), qkv)
    qk = p.add("qk", WIDTH*context/14.804, ("rsp",), rotary)
    soft = p.add("softmax", 24+2*context, ("cpu",), qk)
    av = p.add("av", WIDTH*context/18.102, ("rsp",), soft)
    out = p.matrix("out", WIDTH, WIDTH, 8, av)
    norm2 = p.add("residual_norm", 160+215, ("cpu",), out)
    p.add("router", 2400, ("cpu",), norm2)
    h = Phase(link, mmac)
    head = h.add("final_norm", 160, ("cpu",))
    head = h.matrix("logits", 32000, WIDTH, 8, head)
    h.add("argmax", 800, ("cpu",), head)
    # Embedding of this token precedes all the layers.
    lookup = ceil((PI_SETUP_US+816/h.pi)*TICK_HZ/1e6)
    return lookup + LAYERS*p.finish().makespan_ticks + h.finish().makespan_ticks


def elapsed(row, bits, stages, link, context, mmac=W8_MMAC_S):
    if len(row) != LAYERS:
        raise ValueError("expected twelve routing barriers")
    ticks = fixed(context, link, mmac)
    for misses, count in Counter(row).items():
        ticks += count * experts(bits, stages, link, mmac, misses).makespan_ticks
    return ticks * 1000 / TICK_HZ


def policies(sequences, capacities, deep):
    """Fit on six complete prompts, score the seventh. No evaluation warmup."""
    for test, rows in sequences.items():
        train = [v for name, v in sequences.items() if name != test]
        if not train:
            raise ValueError("need at least two prompts")
        freq = route_cache.frequencies(train, LAYERS)
        plans = route_cache.fit(train, LAYERS, max(capacities)) if deep else None
        for slots in capacities:
            hot = route_cache.layout(freq, slots)
            cases = {"static": list(route_cache.replay(rows, hot)),
                     "lru": list(route_cache.global_lru(rows, slots))}
            if plans:
                cases["partition"] = list(route_cache.replay(rows, plans[slots]))
            yield test, slots, cases, route_cache.optimal_misses(rows, slots)


def solve(arm, bits, deep):
    sequences = {name: [p.layers for p in seq[1:]] for name, seq in arm.items()}
    spaces = [footprint(bits, n) for n in ((1, 2, 4) if deep else (1,))]
    samples = {s["slots"]: {} for s in spaces}
    for test, slots, cases, bound in policies(sequences, list(samples), deep):
        samples[slots][test] = (cases, bound)
    result = []
    for space in spaces:
        folds = samples[space["slots"]]
        for policy in next(iter(folds.values()))[0]:
            rows = [row for cases, _ in folds.values() for row in cases[policy]]
            stats = dict(space, policy=policy, steps=len(rows),
                         misses=mean(map(sum, rows)),
                         perfect_future_floor=sum(b for _, b in folds.values())/len(rows),
                         by_prompt={name: mean(map(sum, cases[policy]))
                                    for name, (cases, _) in folds.items()})
            stats["sd_bytes"] = stats["misses"] * space["bundle"]
            stats["hit_pct"] = 100*(1-stats["misses"]/48)
            for link in LINKS:
                stats[link] = {}
                for context in (128, 384):
                    times = sorted(elapsed(row, bits, space["stages"], link, context)
                                   for row in rows)
                    stats[link][str(context)] = dict(mean_ms=mean(times),
                        p95_ms=times[ceil(.95*len(times))-1])
            result.append(stats)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=argparse.FileType("r"))
    parser.add_argument("probes", nargs="*", type=argparse.FileType("r"))
    parser.add_argument("--deep", action="store_true", help="search DP and staging depths")
    parser.add_argument("--q8-head-band", nargs=2, type=int, metavar=("LOW", "HIGH"),
                        help="report the optional resident pre-interleaved band using "
                             "the supplied RSP cycles per invocation")
    parser.add_argument("--q8-head-cpu-issue-floor", action="store_true",
                        help="include the linked nonzero fixture CPU issue floors")
    args = parser.parse_args()
    if args.q8_head_cpu_issue_floor and args.q8_head_band is None:
        parser.error("--q8-head-cpu-issue-floor requires --q8-head-band")
    control = read_trace(args.trace)[0][8, "free"]
    data = dict(evidence="SIM-UNVALIDATED", deep=args.deep,
                direct={str(c): direct_stats(control, c) for c in (128, 384)},
                q8=solve(control, (8, 8, 8), args.deep), probes={})
    if args.q8_head_band is not None:
        cycles = tuple(args.q8_head_band)
        cpu = q8_head_band.linked_cpu_issue_floors() if args.q8_head_cpu_issue_floor else None
        band = q8_head_band.predict(cycles, cpu)
        if cpu is not None:
            band["cpu_scenario"] = "linked_nonzero_fixture_issue_floors"
        data["q8_preinterleaved_head_band"] = band
    for stream in args.probes:
        arms, meta = read_trace(stream)
        b = int(meta["BYTES"][0])
        bits = (b, b, int(meta.get("DOWN", [b])[0]))
        label = "q" + "".join(map(str, bits)) + ("_weighted" if "CALIBRATION" in meta else "")
        if label in data["probes"]:
            parser.error("duplicate probe " + label)
        if footprint(bits, 1)["bundle"]*288 != int(meta["BYTES"][1]):
            parser.error("expert byte count mismatch")
        quality = compare(control, arms, b)
        data["probes"][label] = dict(meta=meta, quality=quality,
            staged=solve(arms[b, "free"], bits, args.deep))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()

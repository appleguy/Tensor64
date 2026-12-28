"""Stress the c128 S5 host calendar and make an 8KV spill physically explicit."""
import argparse
from dataclasses import replace
import json
from math import ceil
import sys

from .native_klm_attention import prepare, policy, curve
from .resource_dag import Task


def inputs(doc):
    p = prepare(doc)
    p["cases"].update({"gate_"+k: v for k, v in prepare(doc, element_gate=True)["cases"].items()
                       if k.endswith("_1024")})
    full = prepare(doc, full_context=True)
    gated = prepare(doc, full_context=True, element_gate=True)
    for prefix, plan in (("full_",full), ("full_gate_",gated)):
        for key in ("kv2_1024", "kv4_512"):
            p["cases"][prefix+key] = plan["cases"][key]
    for key in ("kv8_512", "kv8_1024"):
        p["cases"]["full_"+key] = full["cases"][key]
    return p


def with_rsp(case, *, launch=112, gate_after=False, keep_gate_cost=False, priority=False):
    """Add one CPU dispatch per slab. No other RSP job may steal the launch."""
    after = iter(node+".av" for node in case["attention"])
    gate_first = set()
    if gate_after:
        readers = {t.name: t for t in case["tasks"]}
        for task in case["tasks"]:
            if not task.name.endswith(".SigmoidGate"):
                continue
            proj, = [p for p in task.depends_on if p.endswith(".projected")]
            first = proj.removesuffix(".projected")+".0.rsp"
            assert first in readers
            gate_first.add(first)
        assert len(gate_first) == len(case["attention"])
    kernels, calls = [], []
    for t in case["tasks"]:
        if t.name.endswith(".rsp"):
            assert t.resources == ("rsp",)
            wait = (next(after),) if t.name in gate_first else ()
            setup = Task(t.name+".dispatch", launch, ("cpu","rsp"), (*t.depends_on, *wait))
            calls.append(setup)
            kernels.append(replace(t, depends_on=(setup.name,)))
        elif keep_gate_cost and t.name.endswith(".SigmoidGate"):
            calls.append(replace(t, ticks=ceil(975*46.875)))
        else:
            calls.append(t)
    if priority:
        # Finish a pending PI first. A ready kernel can then launch on a
        # CPU boundary before the next head starts, never inside its dot.
        calls.sort(key=lambda t: 0 if "pi" in t.resources else 1 if
                   t.name.endswith(".dispatch") else 2)
    return dict(case, tasks=kernels+calls)


def spill_layout(src):
    """Complete-layer cache placement, globals first, with one layer buffer."""
    b = src["budget"]
    assert b["kv"] == 8 and b["ring_kib"] in (512, 1024)
    glob, local = (3, 8) if b["ring_kib"] == 512 else (4, 10)
    if all(a["span"] == 128 for a in src["attention"].values()):
        glob, local = (14, 0) if b["ring_kib"] == 512 else (16, 0)
    start = 57 << 20
    ptr = start
    rows = []
    for n, span in ((glob, 128), (local, 96)):
        chosen = [(i, node) for i, (node, a) in enumerate(src["attention"].items())
                  if a["span"] == span][:n]
        assert len(chosen) == n
        for i, node in chosen:
            rows.append(dict(layer=i, node=node, start=ptr, span=span))
            ptr += span*2048
    scratch = 128*2048
    spare = b["spare16"] + ptr-start-scratch
    assert b["cart_bytes"] <= 56 << 20 and ptr <= (64 << 20)-(128 << 10)
    assert spare >= 0 and ptr-start > b["cart_free"]
    return dict(layers=rows, start=start, end=ptr, spill_bytes=ptr-start,
                scratch=scratch, strict_free=spare, usb=[56 << 20, start],
                stock_usb_shortfall=ptr-start-b["cart_free"])


def pieces(base, span, pos):
    """Transfer chronological old rows, then commit this half-rounded row.

    The new row is already live in scratch. Read neither a stale slot nor
    the overwritten row. Split at wrap, 128 KiB source seam and 64 KiB cap.
    """
    rows = min(span, pos)
    current = pos-1
    prior = pos-rows
    while prior < current:
        slot = prior % span
        src = base+slot*2048
        size = min(32, span-slot, current-prior, 64-(src//2048)%64)
        assert size > 0
        yield ("read", src, 2048*size)
        prior += size
    yield ("write", base+(current%span)*2048, 2048)


def spill_case(p, src, layout, write_rate):
    case = policy(p, src)
    varies = dict(case["varying"])
    extra, jobs = {}, []
    totals = {pos: dict(read=0, write=0, requests=0, count=0)
              for pos in range(1, p["context"]+1)}
    for layer in layout["layers"]:
        costs = []
        for pos, proxy in totals.items():
            ticks = 0
            for op, addr, size in pieces(layer["start"], layer["span"], pos):
                assert layer["start"] <= addr < addr+size <= layer["start"]+layer["span"]*2048
                rate = p["pi_mb_s"] if op == "read" else write_rate
                ticks += 74 + ceil(size*p["tick_hz"]/rate/1e6) + 38
                proxy[op] += size
                proxy["requests"] += 1
            proxy["count"] += ticks
            costs.append(ticks)
        extra[layer["node"]+".qk.part0"] = costs
    for task in case["tasks"]:
        if task.name in extra:
            name = task.name+".spill"
            costs = extra.pop(task.name)
            varies[name] = costs
            jobs.append(Task(name, costs[-1], ("cpu","pi"), task.depends_on))
            task = replace(task, depends_on=(name,))
        jobs.append(task)
    assert not extra
    assert totals[128]["read"]+totals[128]["write"] == layout["spill_bytes"]
    return dict(case, tasks=jobs, varying=varies), totals


def gate_storage(src):
    """Fixed bias, same FP32 treatment, and projection sensitivities."""
    b = src["budget"]
    weight = 24*512*512
    compressed = b["matrices"]["output_gate"]
    assert compressed == 3170304
    # Relative to the W4 plan. Its 512 FP32 biases per layer are already resident.
    cases = {}
    for kind, size in (("fp32", 4*weight), ("fp16", 2*weight), ("w8", 24*512*516),
                       ("w4", compressed)):
        cart = b["cart_bytes"]-compressed+size
        pi_bytes = b["pi_bytes"]-compressed+size
        stock = max(0, cart-(56 << 20))
        split = max(0, cart-((63 << 20)-(128 << 10)))
        cases[kind] = dict(weight_bytes=size, bias_bytes=24*512*4, image=cart,
                           free_stock=(56 << 20)-cart, missing_split=split,
                           resident_spare16=b["spare16"]-size,
                           resident_spare8=b["spare8"]-size,
                           streamed_pi=pi_bytes, pi_floor_ms=pi_bytes/49330,
                           stock_capacity_gap=stock)
    return cases

def run(p):
    result = {"evidence": "SIM-UNVALIDATED", "reader": {}, "spill": {}, "gate": {}}
    for key, src in p["cases"].items():
        b = src["budget"]
        if b["kv"] == 8:
            layout = spill_layout(src)
            deployed, traffic = spill_case(p, src, layout, 25)
            other, _ = spill_case(p, src, layout, 10)
            result["spill"][key] = dict(placement=layout, traffic=traffic,
                                        assumed25=curve(p, deployed), slow10=curve(p, other, full=False))
            continue
        if b["ring_kib"] != 1024 and not key.startswith("full_"):
            continue
        gated = "gate_" in key
        if gated:
            result["gate"][key] = gate_storage(src)
        rows = {}
        for kind, opts in (("half", {}), ("shared10", dict(saving=10, grouped=True)),
                           ("signed", dict(precision="signed"))):
            c = policy(p, src, **opts)
            variants = dict(primary=c, dispatch112=with_rsp(c), dispatch284=with_rsp(c, launch=284),
                            priority=with_rsp(c, priority=True),
                            priority284=with_rsp(c,priority=True,launch=284))
            if gated:
                variants["after_av"] = with_rsp(c, gate_after=True)
                variants["priority_after_av"] = with_rsp(c, gate_after=True, priority=True)
                variants["old_cpu"] = with_rsp(c, keep_gate_cost=True)
            rows[kind] = {name: curve(p, plan, full=False) for name, plan in variants.items()}
        result["reader"][key] = rows
    result["limits"] = ("112/284 Count per RSP slab are sensitivities. The spill uses one full layer "
                        "in RDRAM, chronological rows, 49.33 MB/s read, 25 or 10 MB/s write, "
                        "synchronous service. No hardware or learned-quality claim.")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    data = json.load(sys.stdin)
    if not args.replay:
        data = inputs(data)
    print(json.dumps(data if args.prepare else run(data)))

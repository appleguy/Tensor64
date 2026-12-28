"""Fixed S5 FFN and eight 64-wide queries. Price KV width at c128.

A resident-cache timing without a legal placement is a diagnostic only.
Full-prefix BF16 training quality and projected cached CPU costs are separate.
"""
import argparse
from collections import Counter
from dataclasses import replace
import json
import sys

from .native_klm_curve import live_cost
from .native_klm_fp16 import ledger, scalar_case
from .native_klm_margin import host_case, witness, counts, panel_lengths, summary
from .resource_dag import Task


def prepare(doc, *, element_gate=False, full_context=False):
    from .native_klm import (RECIPES, STRICT, SURFACE, CONTEXT, HELD, graph,
                             footprint, cart_layout, matrix_family)
    from .native_klm_curve import templates
    from .native_klm_fp16 import inputs
    from .projection_tick import PI_MB_S
    from .scaled_tick import program

    panel = panel_lengths(doc)
    packet = inputs()
    packet.update(cases={}, panel=panel, pi_mb_s=PI_MB_S)
    widths = (2, 4) if element_gate else (2, 4, 8)
    shapes = {str(k): replace(RECIPES["S5"], kv_heads=k, element_gate=element_gate,
                              local_span=CONTEXT if full_context else RECIPES["S5"].local_span)
              for k in widths}
    packet["element_gate"] = element_gate
    packet["full_context"] = full_context
    rings = (1024, 512, 256) if full_context and not element_gate else (1024, 512)
    for kib in rings:
        active = {"8": shapes["8"]} if kib == 256 else shapes
        plans = templates(active, staging_bytes=kib << 10)
        for name, shape in active.items():
            key = f"kv{name}_{kib}"
            case = plans["cases"][name]
            g = graph("S1", CONTEXT, dense=shape)
            mem = footprint("S1", CONTEXT, dense=shape)
            transfers = {}
            _, info = program(g, mem, staging_bytes=kib << 10, transfers=transfers)
            assert case["rdram_bytes"] == info["rdram_bytes"]
            placement, _ = cart_layout(mem, shape, transfers)
            matrices = Counter()
            for t in transfers.values():
                key_type = matrix_family(t["weight"])
                if key_type == "attention" and t["weight"].endswith(".gate.weight"):
                    key_type = "output_gate"
                matrices[key_type] += t["size"]
            assert matrices["output_gate"] == (24*128*1032 if element_gate else 0)
            assert mem["cart_image_budget_bytes"] <= HELD
            grow = {}
            for node, d in g.nodes(data=True):
                if d.get("name", "").endswith((".rot_k", ".k_canon", ".v_canon", ".reuse_v", ".kv.present")):
                    if d["op"] in ("QKNormRoPE", "CausalProjection", "ReusedValue", "KVAppend"):
                        grow[node+"."+d["op"]] = d["name"]
            assert len(grow) == 5*24-1
            assert set(grow) <= {t["name"] for t in case["tasks"]}
            f16 = mem["kv_bf16_bytes"]
            q8 = mem["kv_int8_fp16_scales_bytes"]
            ram8 = case["rdram_bytes"]+SURFACE
            ram16 = ram8 + f16-q8
            case["grow"] = grow
            case["budget"] = dict(kv=shape.kv_heads, ring_kib=kib, matrices=dict(matrices),
                                  matrix_reads=len(transfers), cart=placement,
                                  cart_bytes=mem["cart_image_budget_bytes"], pi_bytes=info["pi_bytes"],
                                  cart_free=HELD-mem["cart_image_budget_bytes"],
                                  small=mem["small_resident_parameters_fp32_bytes"],
                                  history=mem["canon_fp16_ring_bytes"],
                                  first_value=mem["first_value_fp16_live_bytes"],
                                  kv16=f16, kv8=q8, ram16=ram16, ram8=ram8,
                                  spare16=STRICT-ram16, spare8=STRICT-ram8)
            packet["cases"][key] = case
    return packet


def widen(src):
    """Linear sensitivity for K/V CPU work only. PI and projection already grow."""
    factor = src["budget"]["kv"]//2
    jobs = []
    for raw in src["tasks"]:
        task = Task(**raw)
        task = replace(task, resources=tuple(task.resources))
        if task.name in src["grow"]:
            assert task.resources == ("cpu",)
            task = replace(task, ticks=factor*task.ticks)
        jobs.append(task)
    return dict(src, tasks=jobs)


def policy(p, src, *, precision="half", grouped=False, saving=0, scaled=True,
           issue=True, checkpoint=0, **kwargs):
    case = widen(src) if scaled else src
    if precision == "half":
        if saving and not grouped:
            raise ValueError("duplicate conversion savings require explicit sharing")
        case = scalar_case(p, case, saved_decode=saving, **kwargs)
    elif precision != "signed" or not scaled:
        raise ValueError("unknown price")
    return host_case(case, p["pi_setup"], grouped=grouped, checkpoint=checkpoint) if issue else case


def curve(packet, case, *, full=True):
    ms = 1000 / packet["tick_hz"]
    if not full:
        return {p: witness(packet, case, p)["makespan_ms"] for p in (32,64,77,96,128)}
    decode, body, prefill = {}, {}, {}
    elapsed = 0
    for pos in range(1, packet["context"]+1):
        d, b = live_cost(case, packet["resources"], pos)
        decode[pos], body[pos] = d, b
        prefill[pos] = (elapsed+d)*ms
        elapsed += b
    return dict(decode_ms={p: t*ms for p, t in decode.items()}, serial_prefill_ms=prefill,
                intermediate_ms={p: t*ms for p, t in body.items()},
                scenario=summary(packet["panel"], decode, body, ms),
                endpoints={p: witness(packet, case, p) for p in (32,77,128)})


def run(p):
    plans = {}
    for key, src in p["cases"].items():
        budget = src["budget"]
        main = budget["ring_kib"] == 1024
        smaller = p["full_context"] and ((budget["kv"] == 4 and budget["ring_kib"] == 512)
                                        or budget["ring_kib"] == 256)
        costs = dict(half={}, signed=dict(precision="signed"),
                     shared10=dict(grouped=True, saving=10))
        if main:
            costs.update(shared0=dict(grouped=True), shared5=dict(grouped=True, saving=5),
                         shared10_cold=dict(grouped=True, saving=10, read_rate=38.70),
                         half_cold=dict(read_rate=38.70), half_smooth=dict(softmax="smooth_worst"),
                         half_locked_free=dict(issue=False), half_flat=dict(scaled=False),
                         shared10_check=dict(grouped=True, saving=10, checkpoint=38))
        profiles, sensitivities = {}, {}
        for label, options in costs.items():
            model = policy(p, src, **options)
            if (main and label in ("half", "signed", "shared10")
                    or smaller and (budget["kv"] == 4 or label == "signed")):
                profiles[label] = curve(p, model)
            else:
                sensitivities[label] = curve(p, model, full=False)
        visits = list(src["attention"].values())
        cpu = sum(t["ticks"] for t in src["tasks"] if t["name"] in src["grow"])
        plans[key] = dict(budget=budget, visits=ledger(visits,128), profiles=profiles,
                          sensitivities=sensitivities, extra_cpu_count=cpu*(budget["kv"]//2-1))
    last, warm, body = counts(p["panel"])
    return dict(evidence="SIM-UNVALIDATED", context=p["context"], tick_hz=p["tick_hz"], cases=plans,
                all_global=p["full_context"],
                gate="W4 element projection, FP32 bias" if p["element_gate"] else "FP32 per head",
                panel=dict(**p["panel"], prompt_ids=sum(last.values())+sum(body.values()),
                           post_prefill=sum(warm.values()), max_live=max(warm or last)),
                assumptions="S5 W4 matrices, W8 tied output, 32 lexical channels, 8 queries, 24 visits, "
                "1664 FFN. No trained quality "
                "inference. Negative spare makes the corresponding resident calendar infeasible.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--replay", action="store_true")
    cli.add_argument("--element-gate", action="store_true")
    cli.add_argument("--global-context", action="store_true")
    args = cli.parse_args()
    data = json.load(sys.stdin)
    if not args.replay:
        data = prepare(data, element_gate=args.element_gate, full_context=args.global_context)
    print(json.dumps(data if args.prepare else run(data)))

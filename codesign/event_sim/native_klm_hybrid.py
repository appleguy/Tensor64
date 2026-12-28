"""Fixed S5 FFNs with six GDN-2 readers, 128 total tokens.

The live graph accounts for GDN-2 projections independently of recurrent
arithmetic. A zero-duration mixer is an isolation control. Reduced state
widths do not imply equivalent outputs or the existence of a guest kernel.
"""
import argparse
from collections import Counter
from dataclasses import replace
import json
from math import ceil
import sys

from .native_klm_attention import curve
from .native_klm_controller import with_rsp
from .native_klm_fp16 import scalar_case
from .native_klm_margin import host_case, panel_lengths, witness

SITES = tuple(range(2, 24, 4))
CELLS = 8*64*64
RING = 3*3*512
WORK = 24 << 10  # Dedicated active mixer vectors plus one eight-value stripe.
TRAINER = "ac691e680abb26c074ba8a92358664cff98c3ef9"


def state_plan(mem, baseline, matrix_width, ring_width):
    """Keep layers resident. The in-place cold start can read implicit zeros."""
    from .native_klm import STRICT, SURFACE
    size = len(SITES)*CELLS*matrix_width
    ring = len(SITES)*RING*ring_width
    live = (baseline + SURFACE + mem["kv_bf16_bytes"] - mem["kv_int8_fp16_scales_bytes"]
            - mem["gdn_fp32_matrix_bytes"] - mem["gdn_fp16_short_conv_bytes"]
            + size + ring + WORK)
    return dict(matrix_bytes=size, conv_bytes=ring, extra_workspace=WORK,
                rdram_bytes=live, strict_free=STRICT-live, physical_free=(8 << 20)-live,
                updated_site_free=STRICT-live-CELLS*matrix_width,
                updated_all_free=STRICT-live-size,
                warm_matrix_io=2*size, warm_conv_io=ring+ring//3,
                clear_ms_if_eager=(size+ring)/22040)


def service():
    """Reuse GDN2's core and traffic donors, with explicit g1 bias and decay."""
    from .gdn2_tick import cost
    base = cost()
    profiles = {}
    for edge, label, lut in ((0, "low", 16), (1, "high", 48)):
        # The earlier seven-function donor covers three SiLU, three sigmoid
        # and softplus. Include exp(decay), the g1 bias and every bias read.
        common = (base["cpu_common_compute_lut_ms"][edge]
                  + 512*(lut+3)/93750 + 512*4/38700)
        # A_log is folded offline. dt_bias, A, output gain and 4-tap weights.
        coefficients = (3*512*4 + 512 + 8 + 64)*4
        core = (base["cpu_fp32_matrix_arithmetic_ms"]
                + base["cpu_fp32_matrix_local_issue_sensitivity_ms"][edge])
        for name, mw, rw in (("fp32", 4, 4), ("half_conv", 4, 2), ("half_store", 2, 2),
                             ("fixed", 2, 2)):
            prep_io = (coefficients+RING*rw)/38700 + (RING//3)*rw/22040
            # Paired half-conversion cost is an assumed 10 or 24 clocks per
            # value, charged on both load and store without an FPU16 path.
            halves = ((RING + RING//3 if rw == 2 else 0)
                      + (2*CELLS if name == "half_store" else 0))
            convert = halves * (10, 24)[edge]/93750
            if name == "fixed":
                math_ms = base["rsp_fixed_matrix_compute_sensitivity_ms"][edge]
                io = base["rsp_fixed_matrix_dma_proxy_ms"][edge] + base["rsp_fixed_vector_dma_proxy_ms"]
            else:
                math_ms = core
                io = CELLS*mw*(1/38700 + 1/22040)
            profiles[name+"_"+label] = dict(storage=name, common_ms=common, prep_io_ms=prep_io,
                                            convert_ms=convert, matrix_ms=math_ms, io_ms=io,
                                            total_ms=common+prep_io+convert+math_ms+io)
    return profiles


def inputs(doc, *, dense_pair=False):
    from .native_klm import (RECIPES, CONTEXT, STRICT, HELD, SURFACE, footprint, graph,
                             cart_layout, matrix_family)
    from .native_klm_curve import templates
    from .h1_k1_tick import FLA_SOURCE
    from .projection_tick import PI_MB_S, TICK_HZ, PI_SETUP_US
    from .scaled_tick import program
    from .v6_trace import HALF_QK_CYCLES, HALF_AV_CYCLES
    s5 = RECIPES["S5"]
    shapes = (dict(s5=s5, s6=RECIPES["S6"]) if dense_pair
              else dict(s5=s5, gdn2=replace(s5, delta_sites=SITES)))
    p = templates(shapes)
    p.update(qk=HALF_QK_CYCLES, av=HALF_AV_CYCLES, pi_setup=ceil(PI_SETUP_US*TICK_HZ/1e6),
             pi_mb_s=PI_MB_S, panel=panel_lengths(doc), profiles=service(),
             trainer=TRAINER, fla=FLA_SOURCE)
    for key, shape in shapes.items():
        src = p["cases"][key]
        g = graph("S1", CONTEXT, dense=shape)
        mem = footprint("S1", CONTEXT, dense=shape)
        xf = {}
        _, info = program(g, mem, staging_bytes=p["staging_bytes"], transfers=xf)
        cart, _ = cart_layout(mem, shape, xf)
        by_family, reads = Counter(), Counter()
        for t in xf.values():
            asset = t["weight"]
            fam = matrix_family(asset)
            if fam == "attention" and int(asset[5:7]) in shape.delta_sites:
                fam = "delta"
            by_family[fam] += t["size"]
            reads[fam] += 1
        assert info["rdram_bytes"] == src["rdram_bytes"]
        assert mem["cart_image_budget_bytes"] <= HELD and cart["usb_mib"] == 8
        assert by_family["ffn"] == 3*shape.layers*shape.ffn*512//2048*1032
        ram = src["rdram_bytes"] + SURFACE + mem["kv_bf16_bytes"]-mem["kv_int8_fp16_scales_bytes"]
        src["budget"] = dict(cart_bytes=mem["cart_image_budget_bytes"], placement=cart,
                             free_56mib=HELD-mem["cart_image_budget_bytes"],
                             pi_bytes=info["pi_bytes"], matrix_bytes=dict(by_family),
                             matrix_requests=dict(reads), lookup_bytes=info["lookup_pi_bytes"],
                             small=mem["small_resident_parameters_fp32_bytes"],
                             kv16=mem["kv_bf16_bytes"], canon16=mem["canon_fp16_ring_bytes"],
                             first_value=mem["first_value_fp16_live_bytes"],
                             attention_spans=dict(Counter(a["span"] for a in src["attention"].values())))
        if shape.delta_sites:
            src["budget"]["storage"] = {
                name:state_plan(mem,src["rdram_bytes"],mw,rw)
                for name,mw,rw in (("fp32",4,4), ("half_conv",4,2), ("half_store",2,2))}
        else:
            src["budget"].update(rdram_bytes=ram, strict_free=STRICT-ram)
    return p


def priced(p, label, *, launch=None):
    """One causal mixer after its projections and before O. No hidden parallel CPU."""
    base = label in ("s5","s6")
    src = p["cases"][label if base else "gdn2"]
    c = host_case(scalar_case(p, src), p["pi_setup"])
    if not base:
        ms = 0 if label == "free" else p["profiles"][label]["total_ms"]
        n = 0
        tasks = []
        for t in c["tasks"]:
            if t.name.endswith(".mixer"):
                n += 1
                # Fixed-point sensitivity holds the RSP through the CPU prep
                # too, a conservative synchronous call, including both DMAs.
                owners = ("cpu","rsp") if label.startswith("fixed") else ("cpu",)
                t = replace(t, ticks=ceil(ms*p["tick_hz"]/1000), resources=owners)
            tasks.append(t)
        assert n == len(SITES)
        c = dict(c, tasks=tasks)
    return c if launch is None else with_rsp(c, launch=launch, priority=True)


def run(p):
    plans = {}
    for label in ("s5", "free", *p["profiles"]):
        case = priced(p,label)
        full = label in ("s5","fp32_low","fp32_high","fixed_low","half_store_low")
        primary = curve(p, case, full=full)
        points = primary["endpoints"] if full else {i:witness(p,case,i) for i in (32,77,128)}
        signals = {i:points[i] for i in (32,77,128)}
        dispatch = {n:curve(p, priced(p,label,launch=n), full=False) for n in (112,284)}
        plans[label] = dict(samples=signals, priority=dispatch)
        if full:
            plans[label]["curve"] = primary
    for label, r in plans.items():
        for n, row in r["samples"].items():
            row["delta_ms"] = row["makespan_ms"]-plans["s5"]["samples"][n]["makespan_ms"]
    return dict(evidence="SIM-UNVALIDATED", trainer=p["trainer"], fla=p["fla"],
                capacity=p["context"], sites=SITES, profiles=p["profiles"],
                budgets={k:v["budget"] for k,v in p["cases"].items()}, plans=plans,
                assumption="Same 24 FFNs and 18 surviving attentions with FP16 KV. "
                "FP32 refers to the recurrent state and convolution. "
                "Warm decode, zero initial state supplied instead of eager reset. "
                "At live 1, charge full recurrent service. No batched prefill, VI or quality prediction.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--prepare",action="store_true")
    modes.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    data = json.load(sys.stdin)
    if not args.replay:
        data = inputs(data)
    print(json.dumps(data if args.prepare else run(data)))

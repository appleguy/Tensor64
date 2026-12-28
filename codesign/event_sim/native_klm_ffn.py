"""Full-head S5 FFN width frontier at fixed KV precision and causal span."""
import argparse
from dataclasses import replace
import json
import sys

from .native_klm_fp16 import scalar_case, ledger
from .native_klm_margin import host_case, witness

LENGTHS = (32, 64, 77, 96, 128)
BASE = 1664
STEP = 64


def shapes():
    from .native_klm import RECIPES
    s5 = RECIPES["S5"]
    uniform = {f"u{n}": replace(s5, ffn=n) for n in range(832, BASE+1, STEP)}
    early = {f"e{n}": replace(s5, early_ffn=n) for n in range(512, 1216, STEP)}
    return {**uniform, **early}


def inputs():
    from .native_klm import CONTEXT, footprint, STRICT, SURFACE
    from .native_klm_curve import templates
    from .projection_tick import PI_SETUP_US, TICK_HZ
    from .v6_trace import HALF_QK_CYCLES, HALF_AV_CYCLES
    from math import ceil

    plans = shapes()
    p = templates(plans)
    p.update(qk=HALF_QK_CYCLES, av=HALF_AV_CYCLES, pi_setup=ceil(PI_SETUP_US*TICK_HZ/1e6),
             strict=STRICT, second_surface=SURFACE)
    for key, shape in plans.items():
        case = p["cases"][key]
        mem = footprint("S1", CONTEXT, dense=shape)
        early = shape.early_ffn or shape.ffn
        ffn = 12 * (early+shape.ffn) * 3 * 512
        assert ffn % 2048 == 0 and shape.early_query_heads == 8 and shape.layers == 24
        assert case["attention"] == p["cases"]["u1664"]["attention"]
        case["budget"] = dict(early=early, late=shape.ffn, ffn_params=ffn,
                              ffn_bytes=ffn//2048*1032,
                              cart_bytes=mem["cart_image_budget_bytes"],
                              ram_double=case["rdram_bytes"]+SURFACE+mem["kv_bf16_bytes"]
                                         -mem["kv_int8_fp16_scales_bytes"],
                              pi_bytes=mem["projection_bytes"]+4104+8*40)
    return p


def point(packet, case, i):
    return witness(packet, case, i+1)["makespan_ms"]


def frontier(cases, policy):
    winners = {}
    for family in ("u", "e"):
        legal = [key for key, c in cases.items()
                 if key.startswith(family) and c[policy][128] <= 1200]
        largest = max(legal, key=lambda k: cases[k]["ffn_params"], default=None)
        winners[family] = largest
    return winners


def run(packet):
    cases = {}
    for name, src in packet["cases"].items():
        row = dict(src["budget"])
        row["strict_free"] = packet["strict"] - row["ram_double"]
        assert row["strict_free"] > 0 and row["cart_bytes"] <= (56 << 20)
        for key in ("nominal", "host", "shared10"):
            shared = key == "shared10"
            base = scalar_case(packet, src, lengths=LENGTHS, saved_decode=10 if shared else 0)
            case = base if key == "nominal" else host_case(base, packet["pi_setup"], grouped=shared)
            row[key] = {p: point(packet, case, i) for i, p in enumerate(LENGTHS)}
        cases[name] = row
    ref = cases["u1664"]
    for row in cases.values():
        removed = ref["ffn_bytes"]-row["ffn_bytes"]
        assert ref["cart_bytes"]-row["cart_bytes"] == ref["pi_bytes"]-row["pi_bytes"] == removed
        assert ref["ram_double"] == row["ram_double"]
    kv = packet["cases"]["u1664"]["attention"].values()
    return dict(evidence="SIM-UNVALIDATED", capacity=packet["context"], cases=cases,
                frontier={k: frontier(cases, k) for k in ("nominal", "host", "shared10")},
                visits=ledger(kv, 128), scope="Full 8Q, 2KV and 24 visits. Shared10 is a "
                "sensitivity to saving ten cycles per duplicate conversion, not measured timing.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    data = json.load(sys.stdin) if args.replay else inputs()
    print(json.dumps(data if args.prepare else run(data)))

#!/usr/bin/env python3
"""Whole-machine resource sweep: PI, CPU+RSP, RDRAM, SC64 SDRAM and SD use per candidate (MoE layouts, attention variants).

Owner 2026-10-21 12:1x: "think harder about how to meet my owner requirements (fully utilize SDRAM, PI bus, CPU and RSP available
compute). Maybe more model architecture tweaks needed to do this. Let me know if you run into intrinsic tradeoffs. Run simulator."
Owner 12:2x: "Where are we on attention mechanisms ... a better way to use the compute-rich machine VS more recurrent loops?"

EVIDENCE CLASS: SIM. ms/token comes from the x5 v6 phase model (x5v6_phase_model_v3.Sim, p5_sd8_hold steady, 2.52 ms gap), whose
constants are MEASURED-PHYS (x5 v4 traces) and whose (G, R) shapes were held-out validated on the console (x5 v6, d847cc6:
g3l2 579.0, g4l2 765.2 ms). This tool changes per-layer inputs the console has NOT measured:
  * H-LIN: DMA ms and per-pass CPU+RSP ms are linear in active streamed layer params, fitted through the two measured widths
    F1024 (2,228,224 params) and F1344 (2,719,744). Outside [F1024, F1344] this is extrapolation.
  * H-ROUTER: one 512 x E router GEMV per physical layer per token (prev_token_early) on the CPU at the MEASURED-PHYS scalar rate
    4.3 MMAC/s (ROM 2 v4), charged to the layer's loop-0 pass. On the RSP it would be ~0.05 ms.
  * H-ATT: softmax-stage time scales with context (attn_scale semantics of the phase model); per-loop K/V adds the K/V
    projection MACs to loop >= 1 passes at the per-param rate; head-wise output gate (512 x heads) costs `gate_ms` per pass.
  * RDRAM: C4 model-relevant 7,513,568 B MEASURED-PHYS (x5 v5) + 3 ring slots x delta layer bytes + delta INT8 KV bytes.
  * SC64 SDRAM: stored bytes per layer 1,445,408 at F1344 (CDB1 - CDB2 backlog rows) scaled by params; C4 total 19,572,160 B.
Nothing here is a measurement of a new shape. Freeze predictions before any console run of these shapes.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pwd0  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x5v6_phase_model_v3 as pm  # noqa: E402

D, HEADS, HD = 512, 8, 64
P1024, P1344 = 2_228_224, 2_719_744
PWD5_B_PER_MS = pwd0.rate("pwd5") / 1000  # PWD0 unless the PWD5 recordings are named
CPU_MMAC_S = 4.3
RDRAM_C4 = 7_513_568
RDRAM_STRICT, RDRAM_STRETCH = 7_597_480, 8_357_228
SC64_C4 = 19_572_160
SC64_CAP = 64 * 1024 * 1024
STORED_B_PER_LAYER_F1344 = 1_445_408
SD_C4 = 427_819_008
SD_CAP = 512_000_000
CTX0 = 128
# CDB1 MEASURED-PHYS model-relevant 7,599,824 - C4 7,513,568 = 86,256 B for 2 more layers; 65,536 of it is INT8 KV.
RDRAM_MISC_PER_LAYER = (86_256 - 65_536) // 2


def attn_params(n_kv: int) -> int:
    return 2 * D * HEADS * HD + 2 * D * n_kv * HD


def ffn_params(f: int) -> int:
    return 3 * D * f


def layer_bytes_dma(params: int) -> float:
    c = pm.CALIB
    slope = (c["f1344"]["dma_ms"] - c["f1024"]["dma_ms"]) * PWD5_B_PER_MS / (P1344 - P1024)
    return c["f1344"]["dma_ms"] * PWD5_B_PER_MS + slope * (params - P1344)


def cand(name, groups=3, loops=2, shared=1344, experts=0, expert_f=0, top_k=1, n_kv=2, ctx=128, kv_share=True,
         gate=False, gate_ms=0.5, engram_extra_ms=0.0, note=""):
    return dict(name=name, groups=groups, loops=loops, shared=shared, experts=experts, expert_f=expert_f, top_k=top_k,
                n_kv=n_kv, ctx=ctx, kv_share=kv_share, gate=gate, gate_ms=gate_ms, engram_extra_ms=engram_extra_ms, note=note)


def evaluate(c: dict) -> dict:
    C = pm.CALIB
    k24, k44 = C["f1024"], C["f1344"]
    attn = attn_params(c["n_kv"])
    router = D * c["experts"] if c["experts"] else 0
    gate = D * HEADS if c["gate"] else 0
    active = attn + ffn_params(c["shared"]) + c["top_k"] * ffn_params(c["expert_f"]) + router + gate
    stored_layer = attn + ffn_params(c["shared"]) + c["experts"] * ffn_params(c["expert_f"]) + router + gate
    a = (active - P1024) / (P1344 - P1024)
    cal = copy.deepcopy(C)
    K = cal["f1344"]
    K["dma_ms"] = layer_bytes_dma(active) / PWD5_B_PER_MS
    cpu = [x + a * (y - x) for x, y in zip(k24["cpu_pass"], k44["cpu_pass"])]
    per_param_ms = (sum(k44["cpu_pass"]) - sum(k24["cpu_pass"])) / len(cpu) / (P1344 - P1024)
    asoft = K["asoft_pass"]
    order = pm.CAL_ORDER
    router_ms = router / (CPU_MMAC_S * 1e3) if router else 0.0
    kv_proj = 2 * D * c["n_kv"] * HD
    for i, (g, r, l) in enumerate(order):
        cpu[i] += asoft[i] * (c["ctx"] / CTX0 - 1.0)
        if r == 0:
            cpu[i] += router_ms
        if r >= 1 and not c["kv_share"]:
            cpu[i] += kv_proj * per_param_ms
        if c["gate"]:
            cpu[i] += c["gate_ms"]
    K["cpu_pass"] = cpu
    K["engram_ms"] = K["engram_ms"] + c["engram_extra_ms"]
    res = pm.simulate("f1344", "p5_sd8_hold", "steady", {"steady_gap_ms": pm.STEADY_GAP_MS}, cal, c["groups"], c["loops"])
    s = res["_sim"]
    wall = res["wall_period_ms"]
    layers = 2 * c["groups"]
    pi_ms = layers * K["dma_ms"]
    compute_ms = sum(s.cpu_pass) + K["tail_head"] + K["engram_ms"] + K["sd_job"]["0"]
    kv_layer = 2 * c["ctx"] * c["n_kv"] * HD * (1 if c["kv_share"] else c["loops"])
    kv_c4 = 2 * CTX0 * 2 * HD
    rdram = (RDRAM_C4 + 3 * (layer_bytes_dma(active) - layer_bytes_dma(P1344)) + layers * kv_layer - 6 * kv_c4
             + (layers - 6) * RDRAM_MISC_PER_LAYER)
    stored_b = STORED_B_PER_LAYER_F1344 * stored_layer / P1344
    sc64 = SC64_C4 + layers * stored_b - 6 * STORED_B_PER_LAYER_F1344
    embed = 8192 * D
    return {
        "name": c["name"], "note": c["note"], "shape": f"{c['groups']}x2x{c['loops']}",
        "ffn": f"shared {c['shared']}" + (f" + {c['top_k']} of {c['experts']} x F{c['expert_f']}" if c["experts"] else ""),
        "attn": f"8Q/{c['n_kv']}KV ctx{c['ctx']}" + ("" if c["kv_share"] else " perloopKV") + (" gate" if c["gate"] else ""),
        "active_params_M": round((layers * active + embed) / 1e6, 2),
        "stored_params_M": round((layers * stored_layer + embed) / 1e6, 2),
        "ms_token_sim": round(wall, 1), "tok_s": round(1000 / wall, 3),
        "pi_busy_pct": round(100 * pi_ms / wall, 1), "compute_busy_pct": round(100 * compute_ms / wall, 1),
        "compute_slack_ms": round(pi_ms - (compute_ms - K["tail_head"]), 1),
        "rdram_B": int(rdram), "rdram_vs_strict": int(rdram - RDRAM_STRICT), "rdram_tier":
            "fits" if rdram <= RDRAM_STRICT else ("stretch" if rdram <= RDRAM_STRETCH else "OVER"),
        "sc64_B": int(sc64), "sc64_pct": round(100 * sc64 / SC64_CAP, 1), "sc64_fits": sc64 <= SC64_CAP,
        "sd_pct": round(100 * SD_C4 / SD_CAP, 1),
        "extrapolated": not (P1024 <= active <= P1344),
        "label": "SIM (x5v6 phase model, MEASURED-PHYS constants; H-LIN/H-ROUTER/H-ATT per docstring)",
    }


CANDIDATES = [
    cand("C4", note="dense base, MEASURED-PHYS 579.0"),
    cand("CDB1", groups=4, note="4 groups, MEASURED-PHYS 765.2, Delta -0.0257"),
    cand("CDB2", loops=3, note="3 loops, MEASURED-PHYS 777.9, NO GAIN"),
    # MoE at C4 PI bytes (active FFN 1344 per layer)
    cand("MOE_S672_8x672", shared=672, experts=8, expert_f=672, note="split slot, 8 experts"),
    cand("MOE_S672_16x672", shared=672, experts=16, expert_f=672, note="split slot, 16 experts"),
    cand("MOE_R8x1344", shared=0, experts=8, expert_f=1344, note="routed only, no shared"),
    cand("MOE_S672_32x336_top2", shared=672, experts=32, expert_f=336, top_k=2, note="fine-grained, 2 active"),
    cand("MOE_S448_24x448_top2", shared=448, experts=24, expert_f=448, top_k=2, note="fine-grained, 2 active"),
    cand("MOE_S672_14x672", shared=672, experts=14, expert_f=672, note="split slot, fills SDRAM"),
    cand("MOE_S672_26x336_top2", shared=672, experts=26, expert_f=336, top_k=2, note="fine-grained, fills SDRAM"),
    cand("MOE_S1344_4x1344", shared=1344, experts=4, expert_f=1344, note="full shared + routed (adds PI bytes)"),
    cand("MOE_S1344_8x672", shared=1344, experts=8, expert_f=672, note="full shared + half-size routed"),
    # 4-group shapes with MoE
    cand("CDB1_MOE_S672_8x672", groups=4, shared=672, experts=8, expert_f=672, note="4 groups + split 8"),
    cand("CDB1_MOE_S672_12x672", groups=4, shared=672, experts=12, expert_f=672, note="4 groups + split 12"),
    cand("CDB1_MOE_S672_10x672", groups=4, shared=672, experts=10, expert_f=672, note="4 groups, fills SDRAM"),
    cand("CDB1_MOE_S672_24x336_top2", groups=4, shared=672, experts=24, expert_f=336, top_k=2, note="4 groups fine-grained"),
    # attention variants on C4 (compute / RDRAM levers, little or no PI)
    cand("ATT_KV4", n_kv=4, note="8Q/4KV"),
    cand("ATT_KV8", n_kv=8, note="full MHA"),
    cand("ATT_CTX256", ctx=256, note="2x context"),
    cand("ATT_PERLOOP_KV", kv_share=False, note="loop 1 gets its own K/V"),
    cand("ATT_GATE", gate=True, note="head-wise sigmoid output gate (Qiu et al. 2025 gated attention)"),
    cand("ATT_KV4_CTX256", n_kv=4, ctx=256, note=""),
    # compute-only adds: real Engram v2 compute
    cand("C4_ENGRAM_V2_UPPER", engram_extra_ms=23.1, note="real Engram v2 compute at the SIM upper (+26 total)"),
]


def slack_curve(groups: int, loops: int, deltas=(0, 1, 2, 3, 4, 5, 6, 8, 10)) -> list[dict]:
    out = []
    base = None
    for d in deltas:
        cal = copy.deepcopy(pm.CALIB)
        cal["f1344"]["cpu_pass"] = [x + d for x in cal["f1344"]["cpu_pass"]]
        r = pm.simulate("f1344", "p5_sd8_hold", "steady", {"steady_gap_ms": pm.STEADY_GAP_MS}, cal, groups, loops)
        w = r["wall_period_ms"]
        base = w if base is None else base
        added = d * 2 * groups * loops
        out.append({"cpu_ms_added_per_pass": d, "cpu_ms_added_per_token": added, "wall_ms": round(w, 1),
                    "visible_ms": round(w - base, 1), "hidden_frac": round(1 - (w - base) / added, 2) if added else None})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write results JSON here")
    args = ap.parse_args(argv)
    rows = [evaluate(c) for c in CANDIDATES]
    out = {"label": "SIM (see module docstring for hypotheses)", "rows": rows,
           "slack_curve_C4": slack_curve(3, 2), "slack_curve_CDB1": slack_curve(4, 2)}
    cols = ["name", "shape", "ffn", "attn", "active_params_M", "stored_params_M", "ms_token_sim", "pi_busy_pct",
            "compute_busy_pct", "rdram_vs_strict", "rdram_tier", "sc64_pct", "extrapolated"]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r[k]) for k in cols))
    for key in ("slack_curve_C4", "slack_curve_CDB1"):
        print(key)
        for s in out[key]:
            print("  ", s)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

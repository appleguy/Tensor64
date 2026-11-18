#!/usr/bin/env python3
"""Falcon-H1-Tiny-90M ctx 64 attention, ms/token: RSP-only vs a CPU share, Q15 KV (b-5fbif.13).

RSP columns are SIM-TICK (checkpoint_tick, physical Falcon fine-attention slope). CPU columns use
PHYS probe rates for the CPU data path under --cond (default pisp) and the ANALYTIC-for-Q15 CPU
GEMV rate 4.36 MMAC/s (numerics study: 172 cyc/8 MAC, measured on INT8). Handoff and softmax costs
are listed separately. Split is by query head, aligned to KV head groups (4 q heads per KV head).

    python3 price_falcon_attention.py --phys aggregate.json [--cond solo|pi|pisp]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from codesign.event_sim import checkpoint_tick as ct  # noqa: E402
from price_cpu_roles import load_rates  # noqa: E402

CPU_MACS_PER_S = 4.36e6          # numerics study [NUM:38]; INT8 scalar C; Q15 assumed equal (ANALYTIC, unmeasured)
CTX, KV_BYTES = 64, 2            # Q15 KV, 2 B/elem


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phys", type=Path, required=True)
    ap.add_argument("--cond", choices=("solo", "pi", "pisp"), default="pisp")
    a = ap.parse_args()
    g = ct.load_geometries()["tiiuae/Falcon-H1-Tiny-90M-Instruct"]
    ev = {e["name"]: e["ms"] for e in ct.predict(g, CTX)["events"]}
    rsp_dr, rsp_sm, rsp_other = ev["attention_dots"] + ev["attention_reduce"], ev["attention_softmax"], ev["attention_rope"] + ev["attention_other"]
    L, H, KVH, HD = g.num_hidden_layers, g.num_attention_heads, g.num_key_value_heads, g.head_dim
    kv_bytes = 2 * L * KVH * CTX * HD * KV_BYTES                 # K and V, whole token
    macs = 2 * L * H * CTX * HD                                   # Q.K and P.V
    r = load_rates(None, a.phys, a.cond)
    rd, dr, dw = r["read"][0], r["dmem_read"][0], r["dmem_write"][0]
    kv_ms, mac_ms = kv_bytes / (rd * 1e6) * 1e3, macs / CPU_MACS_PER_S * 1e3
    cpu_dr = kv_ms + mac_ms
    per_layer_hand = (H // KVH * HD * 2) / (dr * 1e6) + (H // KVH * HD * 2) / (dw * 1e6)   # q in by LW, ctx out by SW, per KV group
    print(f"Falcon ctx{CTX}: {L} layers, {H} q heads, {KVH} KV heads, head_dim {HD}; KV {kv_bytes/1024:.0f} KiB Q15, {macs/1e6:.3f} M MAC/token. CPU cond {a.cond}.")
    print(f"RSP-only (SIM-TICK): dots+reduce {rsp_dr:.1f}, softmax {rsp_sm:.1f}, rope+other {rsp_other:.1f} => attention {rsp_dr + rsp_sm + rsp_other:.1f} ms/token")
    print(f"CPU full dots+reduce (PHYS read {rd:.2f} MB/s, ANALYTIC {CPU_MACS_PER_S/1e6:.2f} MMAC/s): KV read {kv_ms:.1f} + MAC {mac_ms:.1f} = {cpu_dr:.1f} ms\n")
    print("| q heads on CPU (of 8) | CPU ms (dots+reduce+softmax+handoff) | RSP ms (its heads) | attention ms/token = rope/other + max | vs RSP-only |\n|---:|---:|---:|---:|---:|")
    base = rsp_dr + rsp_sm + rsp_other
    for h in range(0, H + 1, H // KVH):
        s = h / H
        cpu = s * (cpu_dr + rsp_sm) + (h // (H // KVH)) * L * per_layer_hand * 1e3
        rsp = (1 - s) * (rsp_dr + rsp_sm)           # RSP's share of the head-parallel part
        t = rsp_other + max(cpu, rsp)               # rope/other stay serial on the RSP: same-layer dependency
        print(f"| {h} | {cpu:.1f} | {rsp:.1f} | {t:.1f} | {t - base:+.1f} |")


if __name__ == "__main__":
    main()

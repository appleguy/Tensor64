#!/usr/bin/env python3
"""Re-price every reported 25M policy with the ledger's OWN pi formula.

Defect this fixes
-----------------
RESULT-MIXED-ALLOC.md quotes s/token as

    seconds = W5_seconds + (payload_bytes - W5_payload) / BW

which silently assumes d(pi_B) == d(payload_bytes). It does not. In the roofline module
(`pebble25_128_roofline.py`):

    payload = code_total + scales_B
    fixed   = RUNTIME_SCRATCH + STAGE + LINKED_OVERHEAD + EXTRA_STACK + EXTRA_SAFETY
              + ssm_state + conv_ring + kv + controls + scales_B
    pin     = exact all-or-nothing knapsack(entries, cap = RAM - fixed)
    pi_B    = (code_total - pin.bytes_saved_on_PI) + kv_B + conv_B + embed_row(bits[wte])

so a per-matrix bit change moves THREE things the linear model misses:
  1. scales_B changes -> the pin cap moves -> the knapsack picks a different matrix set;
     one matrix is worth hundreds of KB of pi_B, so the jump is discrete and can go either way;
  2. embed_row changes with wte's width (wte is one of the 21 matrices);
  3. code_total and scales_B move by different amounts.
n64-console found the same effect at 16 KiB granularity on the state ladder (a 16,384 B
addition flipped the pin and cost 2.651 ms, ~3x its byte price). This script applies the
lesson to my own numbers.

What this is
------------
Exact recomputation, not a correction factor: the same functions the anchors were produced
with (`matrix_record`, `optimal_code_pin`), same header, same convention. It first reproduces
the recorded uniform all-slimmed rows in PEBBLE25_PI_FRONTIER.json for W4/W5/W6/W8, then
prices each mixed policy from PEBBLE25_MIXED_ALLOC.json.

Host CPU arithmetic over published header shapes. No weights are read, no GPU, no console,
no SC64, no ROM, no N64 and no hardware timing. This is the inherited-ledger price, nothing more.

Usage: python3 rep_command_placeholder.py   (see main)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent
ROOFLINE_DIR = Path("/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-quality-20261121")
sys.path.insert(0, str(ROOFLINE_DIR))

import pebble25_128_roofline as rl  # noqa: E402

BW = 19_467_979.06802891          # CP0_HZ / (PI_TICKS_PER_B) exactly as the module uses it
RAM = rl.RAM

# The all-slimmed state point the whole 25M frontier is quoted at:
#   SSM fp16, KV int8, conv fp16, controls F32
KV_INT8_B = 311_296               # 2 attn layers * 2 * 8 heads * 76 * 128 * 1 B
CONV_F16_B = 70_656               # 6 ssm layers * 1472 ch * 4 tap * 2 B
# fixed_B at W5 all-slimmed is 5,255,552 of which 791,400 is W5's scale bytes:
FIXED_NONSCALE_B = 5_255_552 - 791_400


def embed_row_B(bits: int) -> int:
    return rl.ceil64(608) * bits // 8


def price(entries: list[dict]) -> dict:
    code_total = sum(e["code_B"] for e in entries)
    scales_B = sum(e["scale_F16_B"] for e in entries)
    fixed = FIXED_NONSCALE_B + scales_B
    cap = max(0, RAM - fixed)
    pin = rl.optimal_code_pin(entries, cap)
    # wte is one of the 21 matrices in the ledger; find its width for the embed row.
    wte = next(e for e in entries if e["name"] == "wte.weight")
    embed = embed_row_B(wte["bits"])
    stream = code_total - pin["bytes_saved_on_PI"]
    pi = stream + KV_INT8_B + CONV_F16_B + embed
    return {
        "code_total_B": code_total,
        "scales_B": scales_B,
        "payload_B": code_total + scales_B,
        "fixed_B": fixed,
        "pin_cap_B": cap,
        "pinned_B_unaligned_saved": pin["bytes_saved_on_PI"],
        "pinned_B_aligned_occupancy": pin["RDRAM_pinned_code_B_aligned"],
        "pinned": pin["selected"],
        "pinned_count": len(pin["selected"]),
        "embed_row_B": embed,
        "pi_B": pi,
        "seconds": pi / BW,
        "memory_satisfied": cap >= 0,
    }


def main() -> int:
    hdr, _cfg = rl.source()
    names, _controls = rl.tensor_classification(hdr)
    shapes = {n: tuple(hdr["tensors"][n]["shape"]) for n in names}

    frontier = json.loads((WS / "PEBBLE25_PI_FRONTIER.json").read_text())
    slim = [p for p in frontier["frontier"]
            if p["ssm"] == "fp16" and p["kv"] == "int8" and p["conv"] == "fp16"]

    print("=== anchor reproduction (uniform, all-slimmed state) ===")
    anchors: dict[int, dict] = {}
    bad = []
    for row in slim:
        bits = row["bits"]
        entries = [rl.matrix_record(n, shapes[n], bits) for n in names]
        got = price(entries)
        anchors[bits] = got
        ok = (got["pi_B"] == row["pi_B"]
              and abs(got["seconds"] - row["seconds"]) <= 1e-15
              and got["pinned_B_unaligned_saved"] == row["pinned_B"])
        if not ok:
            bad.append((bits, got["pi_B"], row["pi_B"], got["seconds"], row["seconds"]))
        print(f"  W{bits}: pi_B {got['pi_B']:>9,} (recorded {row['pi_B']:>9,}) "
              f"seconds {got['seconds']:.10f} (recorded {row['seconds']:.10f}) "
              f"pinned {got['pinned_count']} {got['pinned']} "
              f"{'OK' if ok else 'MISMATCH'}")
    if bad:
        print(f"FAIL: {len(bad)} uniform rows do not reproduce the frontier receipt: {bad}")
        return 1

    print("\n=== mixed policies (same formula) ===")
    alloc_path = next(p for p in (WS / "PEBBLE25_MIXED_ALLOC.json",
                                  WS / "w5-format-probe" / "PEBBLE25_MIXED_ALLOC.json")
                      if p.exists())
    alloc = json.loads(alloc_path.read_text())
    w5 = anchors[5]
    rows = []
    for pol in alloc["policies"]:
        bits = pol["bits_by_matrix"]
        entries = [rl.matrix_record(n, shapes[n], bits.get(n, 32)) for n in names]
        # fp32 entries are not in the quant ledger; skip if any matrix is unquantized.
        if any(bits.get(n, 32) == 32 for n in names):
            print(f"  lambda {pol.get('lambda')}: contains fp32 matrices, skipped")
            continue
        got = price(entries)
        linear = w5["seconds"] + (got["payload_B"] - w5["payload_B"]) / BW
        rec = {
            "label": pol.get("label") or f"kl_alloc lambda={pol.get('lambda')}",
            "lambda": pol.get("lambda"),
            "objective": pol.get("objective"),
            **got,
            "delta_bytes_pct_vs_w5": 100.0 * (got["payload_B"] / w5["payload_B"] - 1.0),
            "seconds_linear_extrapolation": linear,
            "linear_error_ms": 1000.0 * (linear - got["seconds"]),
            "pin_changed_vs_w5": got["pinned"] != w5["pinned"],
        }
        rows.append(rec)
        print(f"  {rec['label']}: payload {got['payload_B']:>9,} B "
              f"({rec['delta_bytes_pct_vs_w5']:+.3f}%) pi_B {got['pi_B']:>9,} "
              f"seconds {got['seconds']:.6f} | linear {linear:.6f} "
              f"(err {rec['linear_error_ms']:+.2f} ms) | pinned {got['pinned_count']} "
              f"{'CHANGED' if rec['pin_changed_vs_w5'] else 'same'}")

    out = {
        "schema": "t64.pebble25.policy_ledger_price.v1",
        "bead": "b-v2qma",
        "seat": "tensor64-lead",
        "purpose": ("exact ledger pi_B/seconds for every mixed policy, replacing the linear "
                    "payload-byte extrapolation used in RESULT-MIXED-ALLOC.md"),
        "evidence_class": ("HOST-STATIC arithmetic over the Web-lane roofline module and the "
                           "public checkpoint header; inherited 19.468 MB/s PI prior; NOT a "
                           "measurement"),
        "accounting_source": str(ROOFLINE_DIR / "pebble25_128_roofline.py"),
        "bandwidth_B_per_s": BW,
        "state_point": "SSM fp16, KV int8 (311,296 B), conv fp16 (70,656 B), controls F32",
        "fixed_nonscale_B": FIXED_NONSCALE_B,
        "anchor_reproduction": {str(k): v for k, v in anchors.items()},
        "mixed_policies": rows,
        "not_claimed": ["no measurement", "no RSP/CPU compute cost (PI floor only)",
                        "no fidelity claim", "no GPU/console/SC64/ROM/N64 timing"],
    }
    out_path = WS / "PEBBLE25_POLICY_LEDGER_PRICE.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

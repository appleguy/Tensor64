#!/usr/bin/env python3
"""Verifier for PEBBLE25_POLICY_LEDGER_PRICE.json.

Checks that the exact ledger prices follow from the receipt's own terms, that the uniform
anchors reproduce PEBBLE25_PI_FRONTIER.json, and that the pin never exceeds its cap.
Five negative controls must each break their intended check.

Usage: python3 check_policy_ledger_price.py [--file JSON] [--expect PASS]
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent
BW = 19_467_979.06802891
KV_INT8_B = 311_296
CONV_F16_B = 70_656

results: list[tuple[str, bool, str]] = []


def ck(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))


def close(a: float, b: float, rel: float = 1e-12) -> bool:
    return abs(a - b) <= rel * max(abs(a), abs(b), 1.0)


def run(doc: dict, frontier: dict) -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []

    def c(name: str, ok: bool, detail: str = "") -> None:
        out.append((name, bool(ok), detail))

    slim = {p["bits"]: p for p in frontier["frontier"]
            if p["ssm"] == "fp16" and p["kv"] == "int8" and p["conv"] == "fp16"}

    # A. uniform anchors reproduce the frontier receipt exactly
    for bits_str, got in doc["anchor_reproduction"].items():
        bits = int(bits_str)
        ref = slim[bits]
        c(f"A.W{bits}_pi_matches_frontier", got["pi_B"] == ref["pi_B"],
          f"{got['pi_B']:,} vs {ref['pi_B']:,}")
        c(f"A.W{bits}_seconds_matches_frontier", close(got["seconds"], ref["seconds"]),
          f"{got['seconds']:.10f} vs {ref['seconds']:.10f}")

    # B. every row's arithmetic follows from its own terms
    rows = [(f"W{bits}", r) for bits, r in doc["anchor_reproduction"].items()]
    rows += [(r["label"], r) for r in doc["mixed_policies"]]
    for label, r in rows:
        c(f"B.{label}.seconds_is_pi_over_bw", close(r["seconds"], r["pi_B"] / BW),
          f"{r['seconds']:.10f} vs {r['pi_B'] / BW:.10f}")
        c(f"B.{label}.pi_is_stream_plus_state",
          r["pi_B"] == r["code_total_B"] - r["pinned_B_unaligned_saved"]
          + KV_INT8_B + CONV_F16_B + r["embed_row_B"],
          f"pi {r['pi_B']:,} vs "
          f"{r['code_total_B'] - r['pinned_B_unaligned_saved'] + KV_INT8_B + CONV_F16_B + r['embed_row_B']:,}")
        c(f"B.{label}.payload_is_code_plus_scales",
          r["payload_B"] == r["code_total_B"] + r["scales_B"],
          f"{r['payload_B']:,} vs {r['code_total_B'] + r['scales_B']:,}")
        c(f"B.{label}.pin_within_cap",
          r["pinned_B_aligned_occupancy"] <= r["pin_cap_B"],
          f"{r['pinned_B_aligned_occupancy']:,} <= {r['pin_cap_B']:,}")

    # C. the correction actually was one: mixed policies change the pin set, and the linear
    #    extrapolation differs from the exact price by a finite, signed amount.
    mixed = doc["mixed_policies"]
    c("C.mixed_policies_present", len(mixed) >= 2, f"{len(mixed)} rows")
    c("C.pin_changed_on_every_mixed_policy",
      all(r["pin_changed_vs_w5"] for r in mixed),
      f"{sum(r['pin_changed_vs_w5'] for r in mixed)}/{len(mixed)} changed")
    c("C.linear_error_is_small_and_bounded",
      all(abs(r["linear_error_ms"]) < 2.0 for r in mixed),
      "max |err| ms = %.2f" % max(abs(r["linear_error_ms"]) for r in mixed))
    return out


def main() -> int:
    argv = sys.argv
    path = Path(argv[argv.index("--file") + 1]) if "--file" in argv else \
        WS / "PEBBLE25_POLICY_LEDGER_PRICE.json"
    expect = argv[argv.index("--expect") + 1] if "--expect" in argv else "PASS"
    doc = json.loads(path.read_text())
    frontier = json.loads((WS / "PEBBLE25_PI_FRONTIER.json").read_text())

    checks = run(doc, frontier)
    for n, ok, d in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}  {d}")

    controls: list[tuple[str, dict, str]] = []
    d = copy.deepcopy(doc)
    d["anchor_reproduction"]["5"]["pi_B"] += 64
    controls.append(("anchor pi off by 64 B", d, "A.W5_pi_matches_frontier"))
    d = copy.deepcopy(doc)
    d["mixed_policies"][0]["pi_B"] += 1024
    controls.append(("mixed pi inflated 1 KiB", d,
                     f"B.{d['mixed_policies'][0]['label']}.seconds_is_pi_over_bw"))
    d = copy.deepcopy(doc)
    d["mixed_policies"][0]["pinned_B_unaligned_saved"] += 1
    controls.append(("pin saving inflated 1 B", d,
                     f"B.{d['mixed_policies'][0]['label']}.pi_is_stream_plus_state"))
    d = copy.deepcopy(doc)
    d["anchor_reproduction"]["6"]["pinned_B_aligned_occupancy"] = 10 ** 9
    controls.append(("pin occupancy over cap", d, "B.W6.pin_within_cap"))
    d = copy.deepcopy(doc)
    for r in d["mixed_policies"]:
        r["pin_changed_vs_w5"] = False
    controls.append(("pin invariance asserted", d, "C.pin_changed_on_every_mixed_policy"))

    print("negative controls:")
    ctl_out = []
    for label, mutated, target in controls:
        failed = {n for n, ok, _ in run(mutated, frontier) if not ok}
        ctl_out.append((label, target in failed, sorted(failed)[:3]))
        print(f"  {'PASS' if target in failed else 'FAIL'}  {label}  target={target}")

    np_ = sum(1 for _n, ok, _d in checks if ok)
    nc = sum(1 for _l, ok, _d in ctl_out if ok)
    verdict = "PASS" if (np_ == len(checks) and nc == len(ctl_out)) else "FAIL"
    print(f"\nverdict: {verdict}  checks {np_}/{len(checks)}  controls {nc}/{len(ctl_out)}")
    return 0 if verdict == expect else 1


if __name__ == "__main__":
    raise SystemExit(main())

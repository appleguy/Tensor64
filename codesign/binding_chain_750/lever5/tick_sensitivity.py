#!/usr/bin/env python3
"""Sensitivity-only Tick comparison of T-23 w1 and row-paired G3 GEMV.

Prices only the GEMV body from pinned Ares ratios, *not* hardware-fitted
group service. Unknown Tick resources receive a diagnostic zero for replay
but are NOT assumed absent in the console. This is not a physical forecast.
"""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from codesign.tick_e2e.full_expansion import expand_all
from codesign.tick_e2e.g3_recipe import compile_g3_reference
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.replay import replay
from codesign.tick_e2e.service_catalog import price_graph
from codesign.tick_e2e.tick import CONSERVATIVE_PROFILES
from codesign.tick_e2e.token_triage import TICKS_PER_MS

# Legacy reference/row-paired Ares measurements are from different 2 KiMAC
# kernel bodies; neither includes real SP-DMA, PI, setup, or CPU wait overhead.
CYCLES_PER_TILE = dict(legacy_ares=823, w1_ares=803, row_paired_ares=514)
GROUP_OP = "rsp_scaled_i4_group"
CP0_MHZ = 46.875
PI_BYTES_PER_TOKEN = 13_786_880
PI_BUSY_FLOOR_MS = 717.0  # user-supplied approximate physical PI busy floor
CONSOLE_BASELINE_MS = 783.779


def run():
    graph = expand_all(compile_g3_reference(), overlap=True)
    pricing = price_graph(graph, **CONSERVATIVE_PROFILES)
    gems = [e for e in graph.events if e.operation == GROUP_OP]
    assert gems and all(e.id in pricing.prices for e in gems)
    orig = [pricing.prices[e.id] for e in gems]
    assert {x.value for x in orig} == {608}, "scaled-group calibration drift"
    unknown = {e.id for e in graph.events if e.service_ref is not None
               and e.id not in pricing.prices}
    assert len(unknown) == len(pricing.unpriced)
    zero = Quantity(0, "cp0_tick", "DIAGNOSTIC-UNKNOWN-NOT-ZERO",
                    "Unpriced Tick service, omitted only for comparison")
    base = dict(pricing.prices)
    base.update({name: zero for name in unknown})
    n = len(gems)

    def scenario(label, cycles):
        changed = dict(base)
        modified = round(orig[0].value * cycles / CYCLES_PER_TILE["legacy_ares"])
        for e in gems:
            changed[e.id] = Quantity(
                modified, "cp0_tick", "SENSITIVITY-NOT-PHYSICAL",
                "codesign/rsp_superopt/search/frontier.md and paired_gemv.py",
                "Conditional Ares body ratio, excludes queue and DMA service")
        spans = replay(replace(graph, complete=True, omissions=()),
                       {}, event_prices=changed)
        end = max(s.end for s in spans)
        demands = Counter()
        for span in spans:
            for res in ("cpu", "rsp", "sp_dma", "pi"):
                if res in span.resources:
                    demands[res] += span.end-span.start
        ms = end / TICKS_PER_MS
        return {"ares_body_cycles_per_tile": cycles,
                "gemv_event_ticks": modified,
                "gemv_events": n,
                "duration_diagnostic_ms": ms,
                "utilization_diagnostic_pct": {
                    k: round(100 * demands[k] / end, 3) for k in
                    ("cpu", "rsp", "sp_dma", "pi")
                }, "rsp_gemv_service_ms": round(n*modified/TICKS_PER_MS, 3),
                "rsp_gemv_body_service_saved_ms_vs_legacy":
                    round(n*(orig[0].value-modified)/TICKS_PER_MS, 3)}
    rows = {label: scenario(label, cyc) for label, cyc in CYCLES_PER_TILE.items()}
    baseline = rows["legacy_ares"]["duration_diagnostic_ms"]
    for row in rows.values():
        row["delta_diagnostic_ms_vs_legacy"] = round(
            row["duration_diagnostic_ms"]-baseline, 3)
    code_bytes = 13_598_720
    pi_floor = PI_BUSY_FLOOR_MS
    return {
        "schema": "t64-gemv-tick-sensitivity-v1",
        "source": "codesign/tick_e2e/scaled_group_calibration.json",
        "replay": "G3 expanded token graph; unknown services = diagnostic zero",
        "status": "UNCERTIFIED-SENSITIVITY-NOT-PHYSICAL",
        "source_console_ms": CONSOLE_BASELINE_MS,
        "source_console_gemv_span_ms": 395.9,
        "original_unpriced": len(unknown),
        "source_graph_complete": graph.complete,
        "events": len(graph.events),
        "total_rsp_gemv_groups": n,
        "byte_assumptions": {
            "stream_bytes_per_token": PI_BYTES_PER_TOKEN,
            "weight_code_bytes_per_token": code_bytes,
            "implied_pi_rate_MBps": round(PI_BYTES_PER_TOKEN/PI_BUSY_FLOOR_MS/1000, 3),
            "pi_floor_ms_approx": round(pi_floor, 3),
            "byte_neutral_pair_bytes": PI_BYTES_PER_TOKEN,
            "all_weights_int8_bytes": PI_BYTES_PER_TOKEN+code_bytes,
            "all_weights_int8_floor_ms": round(
                PI_BUSY_FLOOR_MS*(PI_BYTES_PER_TOKEN+code_bytes)/PI_BYTES_PER_TOKEN, 3)},
        "scenarios": rows,
        "caveat": "Scenarios replace legacy body ratios, but today's physical G3 "
                  "baseline already uses row-paired; do NOT add paired gain to 783.779ms. "
                  "Vector-body Ares cycles are not hardware full-command times; Tick "
                  "has unpriced operations and no physical calibration of the new body.",
    }


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).with_name("TICK.json")
    result = run()
    out.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print(json.dumps({k: result[k] for k in
                      ("status", "events", "original_unpriced",
                       "total_rsp_gemv_groups", "byte_assumptions", "scenarios")},
                     indent=2, sort_keys=True))

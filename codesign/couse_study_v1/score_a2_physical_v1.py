#!/usr/bin/env python3
"""Score A2 CDB3-MoE strict console sessions against the frozen SIM (A2 spec 8dffd75; frozen_probes.json 4cfe72b). No refit.

One timing metric: trace wall = mean of TOKEN_BEG periods 1-2 (score_sol10_v3_predictions_v1.session_metrics; the metric
of the frozen bands and of the CDB3 base). SRAM ms/token is reported separately and never compared with the bands.
Usage: score_a2_physical_v1.py --session P1:r1:<capture> ... [--out FILE]   (variants P1, P2, D, P1G, P2G, P3, P3c32, P3p)
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import score_sol10_v3_predictions_v1 as S  # noqa: E402

STRETCH = 8_357_228
ROMS = {"P1": "db77a20337af023856d9f85a159f4068a12e9f398a170c3eac9aa64044ef1b2a",
        # P2 = quantized-x FP32 router (cd04cb5). The raw-x P2 ROM 346d7760 failed strict (decode_mismatch) and is not scored.
        "P2": "f0df2f4832a79de347a2dc857286dc9cce97be05ce90145553c286516243b348",
        "D": "fab2144e8a5d5e0dd15a8622c2c98569ec21674601e27f5a3077aca7c10faf4c",
        # c5c6746 --moe-gap: same weights/expected, group-4 layer 9 moved past the libdragon USB debug window (0x3800000):
        "P1G": "55bc4288818002b843ec1851b15fccfeae02bc1100448b0c83e83e9b8d54b2f3",   # --moe-gap 4:4624512
        "P2G": "100c0a3f2a7adb2529e97532aaf1f64961a5ced55e5a8cfc7b13890226e6b3ea",   # --moe-gap 4:4624576
        # P2G + --a2-router-defer (97d22ca): same router, run in 128-element chunks inside the PI fence waits
        "P3": "b173a03489fd20b5a7c455a589dbf39a08e1346802b1de0803399f5ab5689707",
        # P3 with 32-element chunks (504ab29 --a2-router-chunk 32): chunk-granularity calibration probe
        "P3c32": "d621df8eca4bdd18b4ddca05cc91e65ef407016d1501765125b76f2fc8b39114",
        # P3 + --text-pad 12288 (bbfc2dc): e2e_core kernels back on P2G's I-cache lines (P3 aliased quant with lrintf)
        "P3p": "560002b622904b7d70f75fa217c0fd7494da30f17186d393e586a7b349cf8aca"}
# SIM, frozen 8dffd75 (A2 spec table; hold rows equal frozen_probes.json 4cfe72b)
FROZEN = {("P1", "p5_steady"): (935.94, [934.97, 938.94]), ("P1", "p5_sd8_hold_steady"): (956.52, [955.32, 958.52]),
          ("P2", "p5_steady"): (939.51, [936.70, 945.08]), ("P2", "p5_sd8_hold_steady"): (958.90, [957.02, 962.61])}
FROZEN.update({(v + "G", c): FROZEN[(v, c)] for v, c in list(FROZEN)})  # layout-only change: the frozen SIM is unchanged
# P3 scores against the same frozen P2 rows: cdb3_moe_predict_v1 spreads the router over the 2GR passes, which is P3's
# schedule (P2G runs it as one block). Frozen 8dffd75, before P3 existed; no refit.
FROZEN.update({(v, c): FROZEN[("P2", c)] for v in ("P3", "P3c32", "P3p") for c in ("p5_steady", "p5_sd8_hold_steady")})
# SIM paired deltas on the hold case (frozen_probes sim_delta_vs_dense; P2-P1 = difference of the frozen points)
DELTAS = {("P1", "D"): 2.56, ("P2", "D"): 4.94, ("P2", "P1"): 958.898 - 956.516, ("P2G", "P1G"): 958.898 - 956.516,
          ("P3", "P1G"): 958.898 - 956.516, ("P3c32", "P1G"): 958.898 - 956.516, ("P3", "P3c32"): 0.0,
          ("P3p", "P1G"): 958.898 - 956.516, ("P3", "P3p"): 0.0,
          ("P2G", "P3"): 0.0}  # the SIM has no block-vs-chunked distinction: this residual is the exposure it misses
# Secondary SIM, frozen cd04cb5 06:53 PDT before the first quantized-P2 session: 8dffd75 P2 + uncalibrated 64-cycle x quantization
# (codesign/a2_p2_quant_router_v1/p2_quant_router_sim_frozen_v1.json, sha256 c6666c09...). Reported beside, never instead of, FROZEN.
SECONDARY = {("P2", "p5_sd8_hold_steady"): (959.247525, [957.023, 962.961525])}
SECONDARY[("P2G", "p5_sd8_hold_steady")] = SECONDARY[("P2", "p5_sd8_hold_steady")]
SECONDARY[("P3", "p5_sd8_hold_steady")] = SECONDARY[("P3c32", "p5_sd8_hold_steady")] = SECONDARY[("P3p", "p5_sd8_hold_steady")] = SECONDARY[("P2", "p5_sd8_hold_steady")]
CASES = ("p5_steady", "p5_sd8_hold_steady", "p5_sd8_sched_steady")
A2 = Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe")
ROUTE_BUILDS = {"P2": A2 / "build_p2_quant_r2/g5l2", "P2G": A2 / "build_p2_gap_v2/g5l2",
                "P3": A2 / "build_p3_defer_v1/g5l2", "P3c32": A2 / "build_p3c32_v1/g5l2", "P3p": A2 / "build_p3p_v1/g5l2"}  # host oracle routes


def _route_rows(text: str, marker: str) -> list[tuple[dict, list[int], list[int]]]:
    """Parse '<marker>,k=v,...,routes=a,b,..,margin_units=c,d,..' lines (A2 FP32 router builds only)."""
    rows = []
    for line in text.splitlines():
        if marker not in line:
            continue
        head, _, rest = line.partition(",routes=")
        routes, _, margins = rest.partition(",margin_units=")
        kv = dict(f.split("=", 1) for f in head.split(",") if "=" in f)
        rows.append((kv, [int(v) for v in routes.split(",")], [int(v) for v in margins.strip().split(",")]))
    return rows


def route_check(capture: Path, var: str) -> dict:
    """Guest T64BENCH,X5_A2_ROUTE vs host oracle HOST,X5_A2_ROUTE by (position, layer)."""
    import hashlib
    build = ROUTE_BUILDS[var]
    if hashlib.sha256((build / "x5v6_g5l2.z64").read_bytes()).hexdigest() != ROMS[var]:
        raise SystemExit(f"{build}: ROM is not {var} {ROMS[var][:12]}")
    host = {int(kv["pos"]): (r, m) for kv, r, m in
            _route_rows((build / "oracle" / "host_route_diagnostics.txt").read_text(), "HOST,X5_A2_ROUTE,")}
    guest = _route_rows((capture / "guest_usb.log").read_text(errors="replace"), "T64BENCH,X5_A2_ROUTE,")
    bad = [(kv.get("case"), kv.get("rep"), int(kv["pos"]), layer) for kv, r, m in guest
           for layer, e in enumerate(r) if host[int(kv["pos"])][0][layer] != e]
    margins = [x for _, (r, m) in host.items() for x in m]
    return {"guest_lines": len(guest), "host_positions": sorted(host), "route_mismatches": bad[:20], "n_mismatches": len(bad),
            "margin_mismatch_lines": sum(m != host[int(kv["pos"])][1] for kv, r, m in guest),
            "host_min_margin_units": min(margins) if margins else None}


def router_defer_stats(capture: Path) -> dict:
    """P3 guest T64BENCH,X5_A2_ROUTER_DEFER per case: chunks run inside fence waits vs forced at token_end (exposed)."""
    out = {}
    for line in (capture / "guest_usb.log").read_text(errors="replace").splitlines():
        if "T64BENCH,X5_A2_ROUTER_DEFER," not in line:
            continue
        kv = dict(f.split("=", 1) for f in line.strip().split(",") if "=" in f)
        tps = int(kv["ticks_per_sec"])
        out[kv["case"]] = {k: int(kv[k]) for k in ("tokens", "chunks_per_token", "wait_chunks", "forced_chunks")}
        out[kv["case"]]["forced_ms_total"] = int(kv["forced_ticks"]) * 1000.0 / tps
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", action="append", required=True, help="VARIANT:ROUND:CAPTURE_DIR")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sessions = []
    for spec in a.session:
        var, rnd, cap = spec.split(":", 2)
        m = S.session_metrics(Path(cap))  # exits unless strict.json passed
        if m["rom_sha256"] != ROMS[var]:
            raise SystemExit(f"{cap}: ROM {m['rom_sha256'][:12]} is not {var}")
        # 64DD on maps the IPL at SDRAM 0x3BC0000 (+4 MiB) over the A2 layer-9 weights (fbea turn 7): only DD-off sessions score.
        info = (Path(cap) / "capture" / "sc64-info.txt").read_text()
        if not any(l.split(":", 1)[0].strip() == "64DD mode" and l.split(":", 1)[1].strip() == "Disabled" for l in info.splitlines()):
            raise SystemExit(f"{cap}: sc64-info.txt does not say '64DD mode: Disabled'")
        strict = json.loads((Path(cap) / "strict.json").read_text())
        row = {"variant": var, "round": rnd, "capture": cap, "cases": {}}
        if var in ROUTE_BUILDS:
            row["route_check"] = route_check(Path(cap), var)
        if var.startswith("P3"):
            row["router_defer"] = router_defer_stats(Path(cap))
        for c in CASES:
            mc = m["cases"][c]
            row["cases"][c] = {"trace_wall_ms": mc["wall_ms"], "sram_ms_per_token": strict["cases"][c]["ms_per_decoded_token"],
                               "rdram_highwater_bytes": mc["rdram_highwater_bytes"],
                               "rdram_under_stretch": mc["rdram_highwater_bytes"] <= STRETCH,
                               **{k: mc[k] for k in ("sd_job_ms", "job_reasons", "deadline_hits", "sd_pi_overlaps") if k in mc}}
        sessions.append(row)
    out = {"schema": "t64_a2_physical_score_v1", "metric": "trace wall = mean TOKEN_BEG periods 1-2 (MEASURED-PHYS)",
           "frozen_source": "8dffd75 A2 spec table; codesign/couse_study_v1/frozen_probes.json (4cfe72b)",
           "sessions": sessions, "absolute": {}, "paired": {}, "per_variant": {}}
    for var in ROMS:
        rows = [s for s in sessions if s["variant"] == var]
        if not rows:
            continue
        pv = {}
        for c in CASES:
            walls = [r["cases"][c]["trace_wall_ms"] for r in rows]
            pv[c] = {"n": len(walls), "trace_wall_median": statistics.median(walls), "range": max(walls) - min(walls),
                     "sram_median": statistics.median(r["cases"][c]["sram_ms_per_token"] for r in rows),
                     "rdram_highwater_max": max(r["cases"][c]["rdram_highwater_bytes"] for r in rows)}
        pv["sched_minus_hold_per_session"] = [r["cases"]["p5_sd8_sched_steady"]["trace_wall_ms"]
                                              - r["cases"]["p5_sd8_hold_steady"]["trace_wall_ms"] for r in rows]
        out["per_variant"][var] = pv
        for c in ("p5_steady", "p5_sd8_hold_steady"):
            if (var, c) in FROZEN:
                point, band = FROZEN[(var, c)]
                med = pv[c]["trace_wall_median"]
                out["absolute"][f"{var}.{c}"] = {"measured_median": med, "sim_point": point, "sim_band": band,
                                                 "residual": med - point, "verdict": "HIT" if band[0] <= med <= band[1] else "MISS",
                                                 "per_session_hits": sum(band[0] <= r["cases"][c]["trace_wall_ms"] <= band[1] for r in rows)}
            if (var, c) in SECONDARY:
                point, band = SECONDARY[(var, c)]
                med = pv[c]["trace_wall_median"]
                out["absolute"][f"{var}.{c}.secondary_c6666c09"] = {
                    "measured_median": med, "sim_point": point, "sim_band": band, "residual": med - point,
                    "verdict": "HIT" if band[0] <= med <= band[1] else "MISS",
                    "per_session_hits": sum(band[0] <= r["cases"][c]["trace_wall_ms"] <= band[1] for r in rows)}
    rounds = sorted({s["round"] for s in sessions})
    for (x, y), sim in DELTAS.items():
        ds = []
        for rnd in rounds:
            xs = [s for s in sessions if s["variant"] == x and s["round"] == rnd]
            ys = [s for s in sessions if s["variant"] == y and s["round"] == rnd]
            if xs and ys:
                ds.append(xs[0]["cases"]["p5_sd8_hold_steady"]["trace_wall_ms"] - ys[0]["cases"]["p5_sd8_hold_steady"]["trace_wall_ms"])
        if ds:
            out["paired"][f"{x}-{y}"] = {"per_round": ds, "median": statistics.median(ds), "sim": sim,
                                         "residual": statistics.median(ds) - sim, "label": "ANALYTIC difference of MEASURED-PHYS"}
    text = json.dumps(out, indent=2)
    if a.out:
        a.out.write_text(text + "\n")
    for k, v in out["absolute"].items():
        print(f"{k:42s} median {v['measured_median']:.3f} SIM {v['sim_point']:.2f} {v['sim_band']} -> {v['verdict']} "
              f"(residual {v['residual']:+.3f}; {v['per_session_hits']} session hits)")
    for k, v in out["paired"].items():
        print(f"{k:6s} hold per round {[round(d, 3) for d in v['per_round']]} median {v['median']:+.3f} vs SIM {v['sim']:+.2f} "
              f"(residual {v['residual']:+.3f})")
    for var, pv in out["per_variant"].items():
        print(var, {c: (round(pv[c]["trace_wall_median"], 3), round(pv[c]["range"], 3), pv[c]["rdram_highwater_max"]) for c in CASES},
              "sched-hold", [round(d, 3) for d in pv["sched_minus_hold_per_session"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

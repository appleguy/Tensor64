"""Held-out check of the Tick SP-DMA term (SIM-TICK-PHYS-CALIBRATED).

Run from the repo root:
  python3 -m codesign.event_sim.sp_dma_heldout_v1            # table
  python3 -m codesign.event_sim.sp_dma_heldout_v1 --json     # same numbers as JSON
  python3 -m codesign.event_sim.sp_dma_heldout_v1 --rebuild-data   # re-extract sp_dma_phys_v1.json from the Private captures

Fits on pf8 / pf / pfact / pfhide / pfout8, predicts the held-out arms all / pfout / prod through the
Tick term (`sp_dma_term.price(..., prefer_measured=False)`), and prints each prediction against the PHYS
clk/tile with percent error. A secondary table applies the same fit to the older ROM (other host-buffer
addresses) as a placement/layout check. Reads only the committed JSON; the Private captures are needed
only for --rebuild-data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from . import sp_dma_term as t

PRIVATE = Path("/Volumes/NVM/Tensor64-Private/working")
SOURCES = {
    "hide": {"rom_sha256": "c842454fb36819531dcb865bb924608f27ba6dd4f9161b83d787b59492cf9779", "probe_commit": "0fbef07e",
             "dir": PRIVATE / "rsp_dma_hide_probe", "runs": ("run_20261024_192136", "run_20261024_192215")},
    "stopwatch": {"rom_sha256": "c256b6d11a0a89d2ea457b627e735c7c0438b5ea873250a45908732abe1f8531", "probe_commit": "f4d173f8",
                  "dir": PRIVATE / "rsp_dma_stopwatch_probe", "runs": ("run_20261024_1912", "run_20261024_1913")},
}


def rebuild_data(out: Path = t.DATA) -> dict:
    """Extract per-arm and per-cause PHYS summaries (RSP clk above nodma) from the Private analysis.json files."""
    table = {
        "label": "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED. Unit: RSP clk (nominal 62.5 MHz) per 2,048-MAC tile above the nodma control. "
                 "Summary numbers only; raw captures stay in Tensor64-Private (never staged).",
        "ticks_per_clk": t.TICKS_PER_CLK,
        "roms": {},
    }
    for key, src in SOURCES.items():
        sessions = {}
        for run in src["runs"]:
            path = src["dir"] / run / "capture.analysis.json"
            raw = path.read_bytes()
            a = json.loads(raw)
            if a["rom_sha256"] != src["rom_sha256"] or a["errors"] or a["dma_proof_failures"]:
                raise ValueError(f"{path}: ROM sha / errors / DMA proof mismatch")
            sessions[run] = {
                "analysis_sha256": hashlib.sha256(raw).hexdigest(),
                "samples": a["samples"],
                "nodma_slope_rsp_clk": a["slope_rsp_clk_equiv_per_tile_mean"]["nodma"],
                "arm_minus_nodma": {k: {"mean_rsp_clk": v["mean_rsp_clk"], "ci95_rsp_clk": v["ci95_rsp_clk"]}
                                    for k, v in a["arm_minus_nodma"].items()},
                "cause_deltas": {k: {"mean_rsp_clk": v["mean_rsp_clk"], "ci95_rsp_clk": v["ci95_rsp_clk"]}
                                 for k, v in a["cause_deltas"].items()},
            }
        table["roms"][key] = {"rom_sha256": src["rom_sha256"], "probe_commit": src["probe_commit"],
                              "source_dir_private": str(src["dir"]), "sessions": sessions}
    out.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    return table


def _row(arm: str, pred, phys: float, ci: float) -> dict:
    err = pred.clk_per_tile - phys
    return {"arm": arm, "tick_clk": round(pred.clk_per_tile, 2), "phys_clk": round(phys, 2), "phys_ci95": round(ci, 2),
            "error_clk": round(err, 2), "error_pct": round(100 * err / phys, 2), "status": pred.status,
            "tick_ci95": round(pred.ci95_clk, 2), "components": list(pred.components)}


def evaluate(table: dict | None = None) -> dict:
    table = table or t.load_table()
    p = t.fit(table)
    arms = t.rom_arms(table)
    out = {"label": t.LABEL, "calibration_source": p.source,
           "params_clk": {k: round(getattr(p, k), 3) for k in ("issue8", "xfer1k", "act_blocking", "issue128", "out_per8")},
           "params_ci95": {k: round(v, 3) for k, v in p.ci95.items()}}
    fit_rows = [_row(a, t.price(t.ARM_CONFIG[a], p, table=table, prefer_measured=False), arms[a]["mean"], arms[a]["ci95"])
                for a in t.FIT_ARMS]
    held = [_row(a, t.price(t.ARM_CONFIG[a], p, table=table, prefer_measured=False), arms[a]["mean"], arms[a]["ci95"])
            for a in t.HELD_OUT_ARMS]
    out["fit_arms"], out["held_out_arms"] = fit_rows, held
    out["held_out_summary"] = {"max_abs_error_pct": max(abs(r["error_pct"]) for r in held),
                               "mean_abs_error_pct": round(sum(abs(r["error_pct"]) for r in held) / len(held), 2),
                               "max_abs_error_clk": max(abs(r["error_clk"]) for r in held)}
    out["interaction_clk_phys"] = {
        "all (pf + blocking act + out/tile)": round(arms["all"]["mean"] - arms["pfact"]["mean"] - arms["pfout"]["mean"] + arms["pf"]["mean"], 2),
        "prod (pf + async act + out/8)": round(arms["prod"]["mean"] - arms["pfhide"]["mean"] - arms["pfout8"]["mean"] + arms["pf"]["mean"], 2)}
    # Secondary: the same hide-ROM fit against the older ROM (other host-buffer addresses). Out of sample in layout, not a held-out arm test.
    if "stopwatch" in table["roms"]:
        old = t.rom_arms(table, "stopwatch")
        out["cross_rom_layout_check"] = [
            _row(a, t.price(t.ARM_CONFIG[a], p, table=table, prefer_measured=False), old[a]["mean"], old[a]["ci95"])
            for a in ("pf8", "pf", "pfact", "pfout", "all")]
    return out


def render(res: dict) -> str:
    def block(title, rows):
        lines = [title, f"{'arm':<8}{'Tick clk':>10}{'PHYS clk':>10}{'PHYS ci95':>10}{'err clk':>9}{'err %':>8}  status"]
        lines += [f"{r['arm']:<8}{r['tick_clk']:>10.2f}{r['phys_clk']:>10.2f}{r['phys_ci95']:>10.2f}{r['error_clk']:>+9.2f}{r['error_pct']:>+8.2f}  {r['status']}"
                  for r in rows]
        return "\n".join(lines)

    s = res["held_out_summary"]
    return "\n\n".join([
        f"{res['label']}  (RSP clk per 2,048-MAC tile above the no-DMA control)\ncalibration: {res['calibration_source']}",
        "fitted components (clk): " + ", ".join(f"{k}={v}" for k, v in res["params_clk"].items()),
        block("FIT arms (reproduced by construction: 5 components, 5 arms, zero degrees of freedom)", res["fit_arms"]),
        block("HELD-OUT arms (Tick prediction from composition vs PHYS)", res["held_out_arms"]),
        f"held-out error: max {s['max_abs_error_pct']:.2f}% ({s['max_abs_error_clk']:.2f} clk), mean abs {s['mean_abs_error_pct']:.2f}%\n"
        f"PHYS interaction (not in the model, S2 additivity): {res['interaction_clk_phys']}",
        block("SECONDARY cross-ROM layout check (same fit vs the older ROM; PHYS there differs by placement)", res.get("cross_rom_layout_check", [])),
    ])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--rebuild-data", action="store_true", help="re-extract sp_dma_phys_v1.json from the Private captures")
    args = ap.parse_args(argv)
    table = rebuild_data() if args.rebuild_data else None
    res = evaluate(table)
    print(json.dumps(res, indent=1) if args.json else render(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

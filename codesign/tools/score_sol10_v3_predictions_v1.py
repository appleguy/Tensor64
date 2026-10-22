#!/usr/bin/env python3
"""Score SOL10 p5_sd8_sched_steady console captures against the frozen SOL10 v3 SIM (d6bc9b1, sha256 5cde59b6...)
and the 11:34 PDT 2026-10-21 SOL10 v2 predictions (zd 20261021-111515-4c6c, sha256 5a183e51...).

Wall = mean of TOKEN_BEG periods 1-2 per session (v2 rule), median of the strict-PASS sessions. Fence = mean of timed tokens 1-2.
SD job = mean of steady_sd tokens 1-2. HIT = measured median inside the 80% interval (inclusive). Host only; touches no hardware.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_x5v6_predictions_v1 import TPS, fence_wait_ms, read_trace, trace_wall_ms  # noqa: E402

CASES = ("p5_steady", "p5_sd8_hold_steady", "p5_sd8_sched_steady")
SCHED = "p5_sd8_sched_steady"


def intervals(rows, beg, end):
    out, t0 = [], None
    for r in rows:
        if r["type"] == beg:
            t0 = int(r["t_ticks"])
        elif r["type"] == end and t0 is not None:
            out.append((t0, int(r["t_ticks"])))
            t0 = None
    return out


def sd_pi_overlaps(rows) -> int:
    """SD reads that overlap a PI weight DMA in flight (PI_ISSUE -> PI_COMPLETE); max_in_flight is 1, so pairs are sequential."""
    pi = intervals(rows, "PI_ISSUE", "PI_COMPLETE")
    sd = intervals(rows, "SD_READ_BEG", "SD_READ_END")
    return sum(1 for a, b in sd if any(p < b and q > a for p, q in pi))


def session_metrics(cap: Path) -> dict:
    strict = json.loads((cap / "strict.json").read_text())
    if not strict.get("passed"):
        raise SystemExit(f"{cap}: strict verifier did not pass")
    receipt = json.loads((cap / "run_receipt.json").read_text())
    out = {"capture": str(cap), "rom_sha256": receipt["rom_sha256"], "cases": {}}
    for case in CASES:
        c, rows = strict["cases"][case], read_trace(cap / "trace" / f"{case}.csv")
        m = {"wall_ms": trace_wall_ms(rows), "steady_ms": c["steady"]["steady_ms"], "fence_ms": fence_wait_ms(rows),
             "rdram_highwater_bytes": c["rdram_highwater_bytes"]}
        toks = c.get("steady_sd", {}).get("tokens")
        if toks:
            m |= {"sd_job_ms": (toks[1]["job_ms"] + toks[2]["job_ms"]) / 2,
                  "deadline_hits": [t["deadline_hits"] for t in toks], "job_reasons": [t["job_reason"] for t in toks],
                  "sd_pi_wait_ms_max": max(t["sd_pi_wait_ms"] for t in toks), "sd_pi_overlaps": sd_pi_overlaps(rows),
                  "sd_read_p50_ms": c["sd"]["read_p50_ms"]}
        out["cases"][case] = m
    return out


def hit(x, iv):
    return iv[0] <= x <= iv[1]


def score(builds: dict[str, list[Path]], v3: dict, v2: dict) -> dict:
    res = {}
    for b, caps in builds.items():
        sess = [session_metrics(c) for c in caps]
        med = lambda case, k: statistics.median(s["cases"][case][k] for s in sess)  # noqa: E731
        spread = lambda case, k: (min(s["cases"][case][k] for s in sess), max(s["cases"][case][k] for s in sess))  # noqa: E731
        r = {"sessions": sess, "medians": {case: {k: med(case, k) for k in ("wall_ms", "steady_ms", "fence_ms")}
                                           for case in CASES},
             "spread": {case: {"wall_ms": spread(case, "wall_ms")} for case in CASES}}
        paired = [s["cases"][SCHED]["wall_ms"] - s["cases"]["p5_sd8_hold_steady"]["wall_ms"] for s in sess]
        exposed = [s["cases"][SCHED]["wall_ms"] - s["cases"]["p5_steady"]["wall_ms"] for s in sess]
        r["sched_minus_hold_ms"] = {"median": statistics.median(paired), "per_session": paired}
        r["sched_minus_nosd_ms"] = {"median": statistics.median(exposed), "per_session": exposed}
        r["sched_sd"] = {k: med(SCHED, k) for k in ("sd_job_ms", "sd_pi_wait_ms_max", "sd_read_p50_ms")}
        r["sched_sd"]["overlaps_total"] = sum(s["cases"][SCHED]["sd_pi_overlaps"] for s in sess)
        r["sched_sd"]["deadline_hits"] = [s["cases"][SCHED]["deadline_hits"] for s in sess]
        r["sched_sd"]["job_reasons"] = [s["cases"][SCHED]["job_reasons"] for s in sess]
        r["rdram_highwater_bytes_max"] = max(s["cases"][c]["rdram_highwater_bytes"] for s in sess for c in CASES)
        w, f, j = r["medians"][SCHED]["wall_ms"], r["medians"][SCHED]["fence_ms"], r["sched_sd"]["sd_job_ms"]
        p3 = v3["cases"][b]
        r["v3_sim"] = {
            "wall": {"point": p3["wall_ms_token"]["point"], "iv": p3["wall_ms_token"]["interval80"],
                     "err": w - p3["wall_ms_token"]["point"], "hit": hit(w, p3["wall_ms_token"]["interval80"])},
            "fence": {"point": p3["ring_fence_wait_ms"]["point"], "iv": p3["ring_fence_wait_ms"]["interval80"],
                      "err": f - p3["ring_fence_wait_ms"]["point"], "hit": hit(f, p3["ring_fence_wait_ms"]["interval80"])},
            "sd_job": {"point": p3["sd_read_job_ms"]["point"], "iv": p3["sd_read_job_ms"]["interval80"],
                       "err": j - p3["sd_read_job_ms"]["point"], "hit": hit(j, p3["sd_read_job_ms"]["interval80"])},
            "deadline_hits": all(h == p3["deadline_hits_timed"] for h in r["sched_sd"]["deadline_hits"]),
            "job_reasons": all(x == p3["sd_job_reasons_timed"] for x in r["sched_sd"]["job_reasons"]),
            "overlap_zero": r["sched_sd"]["overlaps_total"] == p3["sim_sd_pi_overlap_events"],
        }
        p2 = v2["predictions"][b]
        r["v2"] = {
            "wall": {"point": p2["wall_period_ms"]["point"], "iv": p2["wall_period_ms"]["interval80"],
                     "err": w - p2["wall_period_ms"]["point"], "hit": hit(w, p2["wall_period_ms"]["interval80"])},
            "fence": {"point": p2["fence_wait_ms_per_token"]["point"], "iv": p2["fence_wait_ms_per_token"]["interval80"],
                      "err": f - p2["fence_wait_ms_per_token"]["point"], "hit": hit(f, p2["fence_wait_ms_per_token"]["interval80"])},
            "sd_job": {"point": p2["sd_job_ms"]["point"], "iv": p2["sd_job_ms"]["interval80"],
                       "err": j - p2["sd_job_ms"]["point"], "hit": hit(j, p2["sd_job_ms"]["interval80"])},
            "deadline_hits": all(h == p2["deadline_hits"]["point"] for h in r["sched_sd"]["deadline_hits"]),
        }
        res[b] = r
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", type=Path, required=True)
    ap.add_argument("--v2", type=Path, required=True)
    ap.add_argument("--build", action="append", nargs="+", required=True, metavar=("BUILD", "CAPTURE"),
                    help="build name followed by its strict-PASS capture dirs")
    ap.add_argument("--json-out", type=Path)
    a = ap.parse_args()
    builds = {g[0]: [Path(p) for p in g[1:]] for g in a.build}
    res = score(builds, json.loads(a.v3.read_text()), json.loads(a.v2.read_text()))
    text = json.dumps(res, indent=1, default=str)
    if a.json_out:
        a.json_out.write_text(text + "\n")
    for b, r in res.items():
        print(b, "sched wall", round(r["medians"][SCHED]["wall_ms"], 3), "hold", round(r["medians"]["p5_sd8_hold_steady"]["wall_ms"], 3),
              "nosd", round(r["medians"]["p5_steady"]["wall_ms"], 3), "sched-hold", round(r["sched_minus_hold_ms"]["median"], 3),
              "v3", {k: (round(v["err"], 3), v["hit"]) if isinstance(v, dict) else v for k, v in r["v3_sim"].items()},
              "v2", {k: (round(v["err"], 3), v["hit"]) if isinstance(v, dict) else v for k, v in r["v2"].items()})


if __name__ == "__main__":
    main()

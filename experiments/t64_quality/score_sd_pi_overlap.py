#!/usr/bin/env python3
"""Score an sd_pi_overlap_probe capture against the frozen predictions
(docs/research_notes/2026-10-21_sd_pi_overlap_predictions_v1.json). Metric definitions live here and are frozen
with the predictions; ms/us from 46.875 MHz CP0 Count ticks.

Usage: score_sd_pi_overlap.py guest_usb.log [--predictions JSON] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify_sd_pi_overlap import TPS, parse_log, verify  # noqa: E402

ROOT = HERE.parents[1]
PRED = ROOT / "docs/research_notes/2026-10-21_sd_pi_overlap_predictions_v1.json"


def ms(ticks: float) -> float:
    return ticks * 1e3 / TPS


def col(rows: list[dict], key: str) -> list[int]:
    return [int(r[key]) for r in rows if key in r and r[key].lstrip("-").isdigit()]


def p50_ms(rows: list[dict], key: str) -> float:
    return ms(statistics.median(col(rows, key)))


def frac(rows: list[dict], key: str, value: str = "1") -> float:
    vals = [r.get(key) for r in rows if key in r]
    return sum(v == value for v in vals) / len(vals) if vals else float("nan")


def metrics(text: str) -> dict:
    t = parse_log(text)["trials"]
    m: dict[str, float] = {}
    m["c0_total_p50_ms"] = p50_ms(t["C0_BLOCK"], "total_ticks")
    m["c1_total_p50_ms"] = p50_ms(t["C1_ASYNC_ALONE"], "total_ticks")
    m["c1_over_c0"] = m["c1_total_p50_ms"] / m["c0_total_p50_ms"]
    m["c1_issue_all_p50_us"] = 1e3 * p50_ms(t["C1_ASYNC_ALONE"], "issue_all_ticks")
    m["c1_busy_p50_ms"] = p50_ms(t["C1_ASYNC_ALONE"], "busy_ticks")
    for size in ("4K", "16K", "64K"):
        c2 = t[f"C2_DMA_ALONE_{size}"]
        c3 = t[f"C3_OVERLAP_BRAM_{size}"]
        m[f"c2_{size}_dma_p50_ms"] = p50_ms(c2, "dma_ticks")
        m[f"c3_{size}_dma_p50_ms"] = p50_ms(c3, "dma_ticks")
        m[f"c3_{size}_dma_slowdown"] = m[f"c3_{size}_dma_p50_ms"] / m[f"c2_{size}_dma_p50_ms"] - 1.0
        m[f"c3_{size}_busy_at_first_poll_frac"] = frac(c3, "busy_at_first_poll")
        m[f"c3_{size}_total_p50_ms"] = p50_ms(c3, "total_ticks")
    # Fraction of a standalone async read (C1 total) that disappears under a 64 KiB weight DMA.
    m["c3_64K_hidden_frac"] = 1.0 - (m["c3_64K_total_p50_ms"] - m["c2_64K_dma_p50_ms"]) / m["c1_total_p50_ms"]
    m["c3_4K_total_over_c1"] = m["c3_4K_total_p50_ms"] / m["c1_total_p50_ms"]
    for kind in ("contig", "scatter"):
        rows = t[f"C4_TOKEN8_{kind}"]
        saved = [int(r["serial_ticks"]) - int(r["overlap_ticks"]) for r in rows]
        m[f"c4_{kind}_saved_p50_ms"] = ms(statistics.median(saved))
        m[f"c4_{kind}_serial_p50_ms"] = p50_ms(rows, "serial_ticks")
        m[f"c4_{kind}_overlap_p50_ms"] = p50_ms(rows, "overlap_ticks")
        m[f"c4_{kind}_issued8_frac"] = frac(rows, "overlap_issued_in_stream", "8")
        m[f"c4_{kind}_drain_p50_ms"] = p50_ms(rows, "overlap_drain_ticks")
    m["c4_saved_contig_minus_scatter_ms"] = abs(m["c4_contig_saved_p50_ms"] - m["c4_scatter_saved_p50_ms"])
    m["c4_overlap_scatter_over_contig"] = m["c4_scatter_overlap_p50_ms"] / m["c4_contig_overlap_p50_ms"]
    c5 = t["C5_COPY_TIMING"]
    m["c5_slow_over_fast"] = statistics.median(int(r["slow_ticks"]) / int(r["fast_ticks"]) for r in c5)
    a = t.get("C6_SDRAM_TARGET_ALONE", [])
    o = t.get("C6_SDRAM_TARGET_OVERLAP", [])
    m["c6_alone_n"] = len(a)
    m["c6_alone_landed"] = sum(r.get("landed") == "1" for r in a)
    done = [r for r in o if r.get("poll_rc") == "1"]
    m["c6_overlap_n"] = len(o)
    m["c6_overlap_completed"] = len(done)
    m["c6_overlap_first_poll_busy_frac"] = frac(done, "first_poll_busy")
    m["c6_overlap_landed"] = sum(r.get("landed") == "1" for r in o)
    # Hidden = completed, not busy at the first poll after the 64 KiB DMA, and bytes landed; errors count as not hidden.
    hidden = [r for r in done if r.get("first_poll_busy") == "0" and r.get("landed") == "1"]
    m["c6_overlap_hidden_frac"] = len(hidden) / len(o) if o else float("nan")
    return m


def score(m: dict, preds: list[dict]) -> list[dict]:
    out = []
    for p in preds:
        v = m.get(p["metric"])
        hit = v is not None and v == v and p["lo"] <= v <= p["hi"]
        point = p.get("point")
        out.append({"id": p["id"], "metric": p["metric"], "measured": v, "range": [p["lo"], p["hi"]],
                    "point": point, "residual": (v - point) if (v is not None and point is not None) else None,
                    "verdict": "HIT" if hit else "MISS"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path)
    ap.add_argument("--predictions", type=Path, default=PRED)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    text = a.log.read_text(errors="replace")
    ver = verify(text)
    m = metrics(text)
    preds = json.loads(a.predictions.read_text())["predictions"]
    rows = score(m, preds)
    rep = {"verify": ver["verdict"], "verify_reasons": ver["reasons"], "metrics": m, "scores": rows,
           "hits": sum(r["verdict"] == "HIT" for r in rows), "n": len(rows)}
    (a.json or a.log.with_name("score_summary.json")).write_text(json.dumps(rep, indent=2) + "\n")
    print(f"verify {ver['verdict']}")
    for r in rows:
        print(f"{r['id']:4s} {r['verdict']:4s} {r['metric']:34s} measured={r['measured']!r:.10} "
              f"range={r['range']} point={r['point']}")
    print(f"{rep['hits']}/{rep['n']} HIT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

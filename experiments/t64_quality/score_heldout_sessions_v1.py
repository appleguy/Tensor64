#!/usr/bin/env python3
"""Score held-out physical sessions against frozen predictions (W2 rule).

Each session dir holds a strict verifier report (strict.json, or strict_reverify.json when the
unchanged SRAM was re-verified by a fixed verifier). Per case: session value = mean of
ms_per_decoded_token over that session's reps; scored value = median over sessions.
Residual = (measured - predicted) / measured; W2 pass = |residual| <= 0.10.
"""
import argparse
import json
import statistics
from pathlib import Path


def load_report(session: Path) -> dict:
    for name in ("strict_reverify.json", "strict.json"):
        p = session / name
        if p.exists():
            r = json.loads(p.read_text())
            if not str(r.get("status", "")).startswith("accepted"):
                raise ValueError(f"{p}: status {r.get('status')!r} is not accepted")
            return {"path": str(p), "report": r}
    raise FileNotFoundError(f"no strict report in {session}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", type=Path, action="append", required=True)
    ap.add_argument("--sim", action="append", default=[], help="case=ms (frozen SIM median)")
    ap.add_argument("--prior", action="append", default=[], help="case=ms (frozen analytic prior)")
    a = ap.parse_args()
    sim = {k: float(v) for k, v in (s.split("=", 1) for s in a.sim)}
    prior = {k: float(v) for k, v in (s.split("=", 1) for s in a.prior)}
    per_case: dict[str, list[float]] = {}
    sources = []
    for s in a.session:
        rep = load_report(s)
        sources.append(rep["path"])
        for case, rows in rep["report"]["cases"].items():
            rows = rows if isinstance(rows, list) else [rows]
            per_case.setdefault(case, []).append(statistics.fmean(float(r["ms_per_decoded_token"]) for r in rows))
    out = {"schema": "t64-heldout-score-v1", "sessions": sources, "cases": {}}
    for case, vals in per_case.items():
        m = statistics.median(vals)
        row = {"session_means_ms": vals, "median_ms": m, "spread_ms": max(vals) - min(vals)}
        for label, table in (("sim", sim), ("prior", prior)):
            if case in table:
                row[f"{label}_ms"] = table[case]
                row[f"{label}_residual"] = (m - table[case]) / m
        if "sim_residual" in row:
            row["w2_pass"] = abs(row["sim_residual"]) <= 0.10
        out["cases"][case] = row
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

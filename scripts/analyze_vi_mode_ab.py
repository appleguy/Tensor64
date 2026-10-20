#!/usr/bin/env python3
"""Summarize the decoder VI-mode A/B (MEASURED-PHYS console ticks).

Reads run_r<round>_mode_<m>/strict.json under Tensor64-Private/working/vi_mode_ab_v1 (build receipt
2026-10-20_vi_mode_ab_build_receipt_v1.md) and scores the frozen predictions V1-V10 in
2026-10-20_vi_mode_ab_results_v1.md. Per-stage numbers are decode ms/token averaged over prompts;
T64VI lines come from the SRAM telemetry capture (they are not echoed to USB).
"""
import argparse
import json
import re
import statistics
from pathlib import Path

ROOT = Path("/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v1")
VI_RE = re.compile(rb"T64VI(?:_AFTER_DECODE)?,[^\n\x00]{0,120}")


def load(run: Path) -> dict:
    d = json.loads((run / "strict.json").read_text())
    prompts = d["prompts"]
    ok = d["status"] in ("PASS", "accepted_bit_exact") and all(
        p["tokens_bit_exact"] and p["logit_crc_bit_exact"] and p["first_mismatch"] is None for p in prompts)
    stages = {k: statistics.mean(p["stage_ms_per_decode_token"][k] for p in prompts)
              for k in prompts[0]["stage_ms_per_decode_token"]}
    vi = sorted({m.decode(errors="replace") for f in run.rglob("*") if f.is_file() and f.stat().st_size < 64 << 20
                 for m in VI_RE.findall(f.read_bytes())})
    return {"ok": ok, "status": d["status"], "total": statistics.mean(p["mean_ms_per_token"] for p in prompts),
            "stages": stages, "vi": vi, "rom": d["rom_sha256"][:12]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args()
    runs = {}
    for run in sorted(a.root.glob("run_r*_mode_*")):
        if run.is_dir() and (run / "strict.json").exists():
            r, m = re.match(r"run_r(\d+)_mode_(\d)", run.name).groups()
            runs[(int(r), int(m))] = load(run)
    if not runs:
        print("no runs")
        return 1
    print("session  ok  total_ms  gemv  head  act  asoft  rom  T64VI")
    for (r, m), x in sorted(runs.items()):
        s = x["stages"]
        print(f"r{r} m{m}  {int(x['ok'])}  {x['total']:.3f}  {s['gemv']:.3f}  {s['head']:.3f}  {s['act']:.3f}  "
              f"{s['asoft']:.3f}  {x['rom']}  {' | '.join(x['vi'])}")
    modes = sorted({m for _, m in runs})
    mean = {m: statistics.mean(x["total"] for (r, mm), x in runs.items() if mm == m) for m in modes}
    print("\nper-mode total ms/token: mean [min, max], spread %")
    for m in modes:
        xs = [x["total"] for (r, mm), x in runs.items() if mm == m]
        print(f"  mode {m}: {mean[m]:.3f} [{min(xs):.3f}, {max(xs):.3f}] spread {100 * (max(xs) - min(xs)) / mean[m]:.3f}%")
    if 1 in mean:
        print("\nper-stage delta vs mode 1 (ms/token, mean over rounds)")
        keys = list(next(iter(runs.values()))["stages"])
        st = {m: {k: statistics.mean(x["stages"][k] for (r, mm), x in runs.items() if mm == m) for k in keys} for m in modes}
        for m in modes:
            if m == 1:
                continue
            d = {k: st[m][k] - st[1][k] for k in keys}
            big = ", ".join(f"{k} {v:+.3f}" for k, v in sorted(d.items(), key=lambda kv: -abs(kv[1])) if abs(v) >= 0.01)
            print(f"  mode {m}: total {mean[m] - mean[1]:+.3f} ({100 * (mean[m] - mean[1]) / mean[1]:+.3f}%): {big}")
        if 2 in mean and 3 in mean and mean[2] != mean[1]:
            print(f"\nV6 ratio (m3-m1)/(m2-m1) = {(mean[3] - mean[1]) / (mean[2] - mean[1]):.2f}")
        for r in sorted({r for r, _ in runs}):
            seq = [runs[(r, m)]["total"] for m in (1, 2, 3) if (r, m) in runs]
            print(f"V5 round {r} ordering m1<m2<m3: {all(a < b for a, b in zip(seq, seq[1:])) if len(seq) == 3 else 'incomplete'}")
    print(f"\nV1 all bit-exact: {all(x['ok'] for x in runs.values())} ({len(runs)} sessions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

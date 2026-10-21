#!/usr/bin/env python3
"""Summarize the decoder VI-mode A/B (MEASURED-PHYS console ticks).

Reads run_r<round>_mode_<m>/strict.json under Tensor64-Private/working/vi_mode_ab_v1 (or --root vi_mode_ab_v2; build
receipt 2026-10-20_vi_mode_ab_build_receipt_v1.md) and scores the frozen predictions V1-V10 + V8b in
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
    if {0, 1, 2, 3} <= set(modes):
        frozen_verdicts(runs, mean)
    return 0


def vi_ctrl(x: dict) -> tuple:
    """(ctrl installed/inherited at ROM start, ctrl after decode) parsed from the SRAM T64VI lines."""
    start = after = None
    for line in x["vi"]:
        m = re.match(r"T64VI,mode=\d+,ctrl=0x([0-9a-f]{8})", line)
        if m:
            start = int(m.group(1), 16)
        m = re.match(r"T64VI_AFTER_DECODE,ctrl=0x([0-9a-f]{8})", line)
        if m:
            after = int(m.group(1), 16)
    return start, after


def frozen_verdicts(runs: dict, mean: dict) -> None:
    """Score V1-V10 + V8b exactly as frozen in 2c6185e (15:33) / re-frozen 077cac3 (15:49), before any v2 session."""
    def same(m):
        return [x for (r, mm), x in runs.items() if mm == m]

    def stage(m, k):
        return statistics.mean(x["stages"][k] for x in same(m))

    def verdict(vid, ok, text):
        print(f"  {vid:4s} {'PASS' if ok else 'MISS'}  {text}")

    d2, d3 = mean[2] - mean[1], mean[3] - mean[1]
    print("\nfrozen verdicts (2c6185e / 077cac3)")
    verdict("V1", all(x["ok"] for x in runs.values()), f"{sum(x['ok'] for x in runs.values())}/{len(runs)} sessions bit-exact")
    spread = max(100 * (max(t) - min(t)) / statistics.mean(t) for t in ([x["total"] for x in same(m)] for m in (0, 1, 2, 3)))
    verdict("V2", spread <= 0.05, f"max same-mode spread {spread:.3f}% (<= 0.05%)")
    verdict("V3", 0.3 <= d2 <= 5.0, f"mode2-mode1 {d2:+.3f} ms in [+0.3, +5.0], point +1.3")
    verdict("V4", 1.5 <= d3 <= 20.0, f"mode3-mode1 {d3:+.3f} ms in [+1.5, +20], point +5")
    rounds = sorted({r for r, _ in runs})
    order = all(runs[(r, 1)]["total"] < runs[(r, 2)]["total"] < runs[(r, 3)]["total"] for r in rounds)
    verdict("V5", order, f"mode 1 < 2 < 3 in all {len(rounds)} rounds")
    ratio = d3 / d2 if d2 else float("nan")
    verdict("V6", 2.0 <= ratio <= 8.0, f"ratio {ratio:.2f} in [2, 8]")
    g1, g3 = stage(1, "gemv"), stage(3, "gemv")
    dg, dh = g3 - g1, stage(3, "head") - stage(1, "head")
    gemv_ok = dg <= 0.02 * g1 and dg <= 4.2
    cpu_share = (d3 - dg - dh) / d3 if d3 else float("nan")
    verdict("V7a", gemv_ok, f"GEMV mode3-mode1 {dg:+.3f} ms ({100 * dg / g1:+.2f}%) <= +2% and <= 4.2 ms")
    verdict("V7b", cpu_share >= 0.5, f"CPU stages (total - GEMV - head) carry {100 * cpu_share:.1f}% of the mode 3 delta (>= 50%)")
    verdict("V8", 405 <= mean[1] <= 445, f"mode 1 total {mean[1]:.3f} vs [405, 445], point 429 ({mean[1] - 429:+.1f})")
    verdict("V8b", 424 <= mean[1] <= 436, f"mode 1 total {mean[1]:.3f} vs [424, 436], point 429.4 ({mean[1] - 429.4:+.1f})")
    want = {1: 0x0, 2: 0x3202, 3: 0x3243}
    after = {m: [vi_ctrl(x)[1] for x in same(m)] for m in want}
    verdict("V9", all(a == want[m] for m in want for a in after[m]),
            "after-decode ctrl " + ", ".join(f"m{m} {[hex(a) if a is not None else None for a in after[m]]}" for m in want))
    inh = [vi_ctrl(x)[0] for x in same(0)]
    if all(c == 0 for c in inh):
        rel = 100 * abs(mean[0] - mean[1]) / mean[1]
        verdict("V10", rel <= 0.05, f"inherited ctrl 0 in all mode 0 sessions (lean branch, p 0.7): |m0-m1| {rel:.3f}% (<= 0.05%)")
    else:
        verdict("V10", mean[1] <= mean[0] <= mean[3], f"inherited ctrl {[hex(c) if c is not None else None for c in inh]} != 0: "
                f"m0 {mean[0]:.3f} between m1 and m3 (other branch, p 0.3)")


if __name__ == "__main__":
    raise SystemExit(main())

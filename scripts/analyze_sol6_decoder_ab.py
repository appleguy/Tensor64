#!/usr/bin/env python3
"""Summarize the SOL5 vs SOL6 physical A/B (wide gate + full decoder).

Reads strict.json from ab2_{wide_gate,full_decoder}_{1..5}_{sol5,sol6} under
Tensor64-Private/working/sol6_gemv_eval/ab_runs and prints per-session numbers,
per-arm mean/min/max and the SOL6/SOL5 delta. MEASURED-PHYS (console ticks).

Body MACs per token = 12 passes x (2x512x512 + 2x1024x512 + 512x1024)
+ 3 layers x K/V 2x128x512 = 25,559,040 (sol5_analyze_new_decoder.py,
recalibrated_simulator_v2.py:221-225). Head = tied 8192x512 = 4,194,304.
"""
import argparse
import json
import statistics
from pathlib import Path

BODY_MACS = 12 * (2 * 512 * 512 + 2 * 1024 * 512 + 512 * 1024) + 3 * 2 * 128 * 512
HEAD_MACS = 8192 * 512
TICKS_PER_S = 46_875_000
assert BODY_MACS == 25_559_040


def spread(xs):
    return statistics.mean(xs), min(xs), max(xs)


def fmt(xs, nd=3):
    m, lo, hi = spread(xs)
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def decoder(run_dir: Path) -> dict:
    d = json.loads((run_dir / "strict.json").read_text())
    prompts = d["prompts"]
    ok = d["status"] in ("PASS", "accepted_bit_exact") and all(
        p["tokens_bit_exact"] and p["logit_crc_bit_exact"] and p["first_mismatch"] is None for p in prompts
    )
    # Prefill averages the body over every prompt token; decode adds the head.
    pre_gemv = [p["stage_ms_per_prefill_token"]["gemv"] for p in prompts]
    dec_gemv = [p["stage_ms_per_decode_token"]["gemv"] for p in prompts]
    head = [p["stage_ms_per_decode_token"]["head"] for p in prompts]
    total = [p["mean_ms_per_token"] for p in prompts]
    return {
        "ok": ok,
        "status": d["status"],
        "prefill_gemv_ms": statistics.mean(pre_gemv),
        "decode_gemv_ms": statistics.mean(dec_gemv),
        "head_ms": statistics.mean(head),
        "ms_per_token": statistics.mean(total),
        "file_mean_ms_per_token": d.get("mean_ms_per_decoded_token"),
        "prompts": len(prompts),
        "rom_sha256": d["rom_sha256"],
    }


def wide_gate(run_dir: Path) -> dict:
    d = json.loads((run_dir / "strict.json").read_text())
    by_case = {}
    for s in d["samples"]:
        by_case.setdefault((s["case"], s["mode"]), []).append(s)
    kn = {k: statistics.mean(int(s["kn_gemv_ticks"]) for s in v) for k, v in by_case.items()}
    res = {k: statistics.mean(int(s["resident_stage_ticks"]) for s in v) for k, v in by_case.items()}
    return {
        "ok": d.get("status") in ("PASS", "accepted_bit_exact"),
        "status": d.get("status"),
        "resident_control_ms": d["resident_control_ms"],
        "cases": {c["case"]: (c["serial_ms"], c["overlap_ms"]) for c in d["cases"]},
        "kn_gemv_ticks": kn,
        "resident_ticks": res,
        "rom_sha256": d["rom_sha256"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        default="/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/ab_runs",
    )
    ap.add_argument("--prefix", default="ab2")
    ap.add_argument("--json-out")
    a = ap.parse_args()
    root = Path(a.root)
    out = {"decoder": {}, "wide_gate": {}}

    print("== full decoder (5 prompts per session; MEASURED-PHYS) ==")
    for arm in ("sol5", "sol6"):
        rows = [decoder(root / f"{a.prefix}_full_decoder_{i}_{arm}") for i in range(1, 6)]
        out["decoder"][arm] = rows
        for i, r in enumerate(rows, 1):
            print(
                f"{arm} s{i} {r['status']} bitexact={r['ok']} body(prefill) {r['prefill_gemv_ms']:.3f} ms "
                f"decode-gemv {r['decode_gemv_ms']:.3f} head {r['head_ms']:.3f} total {r['ms_per_token']:.3f} ms/tok"
            )
        body = [BODY_MACS / (r["prefill_gemv_ms"] * 1e3) for r in rows]
        headm = [HEAD_MACS / (r["head_ms"] * 1e3) for r in rows]
        print(f"{arm} body MMAC/s {fmt(body)}  head MMAC/s {fmt(headm)}  ms/tok {fmt([r['ms_per_token'] for r in rows])}")
        print(f"{arm} roms {sorted(set(r['rom_sha256'][:12] for r in rows))}")

    s5, s6 = out["decoder"]["sol5"], out["decoder"]["sol6"]
    for key in ("prefill_gemv_ms", "decode_gemv_ms", "head_ms", "ms_per_token"):  # paired by session index
        m5 = statistics.mean(r[key] for r in s5)
        m6 = statistics.mean(r[key] for r in s6)
        paired = [(b[key] / a_[key] - 1) * 100 for a_, b in zip(s5, s6)]
        print(f"delta {key}: sol5 {m5:.3f} sol6 {m6:.3f} -> {100 * (m6 / m5 - 1):+.3f}% (paired {fmt(paired)} %)")

    print("\n== wide gate (3 reps per case per session; MEASURED-PHYS) ==")
    for arm in ("sol5", "sol6"):
        rows = [wide_gate(root / f"{a.prefix}_wide_gate_{i}_{arm}") for i in range(1, 6)]
        out["wide_gate"][arm] = rows
        print(f"{arm} status {[r['status'] for r in rows]} roms {sorted(set(r['rom_sha256'][:12] for r in rows))}")
        print(f"{arm} resident_control_ms {fmt([r['resident_control_ms'] for r in rows])}")
        for c in sorted(rows[0]["cases"]):
            print(
                f"{arm} case {c} serial_ms {fmt([r['cases'][c][0] for r in rows])} "
                f"overlap_ms {fmt([r['cases'][c][1] for r in rows])}"
            )
        for k in sorted(rows[0]["kn_gemv_ticks"]):
            if rows[0]["kn_gemv_ticks"][k]:
                print(f"{arm} kn_gemv_ticks case={k[0]} mode={k[1]} {fmt([r['kn_gemv_ticks'][k] for r in rows], 0)}")
    w5, w6 = out["wide_gate"]["sol5"], out["wide_gate"]["sol6"]
    m5 = statistics.mean(r["resident_control_ms"] for r in w5)
    m6 = statistics.mean(r["resident_control_ms"] for r in w6)
    print(f"delta resident_control_ms: {100 * (m6 / m5 - 1):+.3f}%")
    for k in sorted(w5[0]["kn_gemv_ticks"]):
        if w5[0]["kn_gemv_ticks"][k]:
            a5 = statistics.mean(r["kn_gemv_ticks"][k] for r in w5)
            a6 = statistics.mean(r["kn_gemv_ticks"][k] for r in w6)
            print(f"delta kn_gemv case={k[0]} mode={k[1]}: {100 * (a6 / a5 - 1):+.3f}%")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()

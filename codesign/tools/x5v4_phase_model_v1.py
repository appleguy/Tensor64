#!/usr/bin/env python3
"""ANALYTIC phase model of the X5 v4 ring schedule (P5 interrupt chain, 3 slots, 3 groups x 2 layers x 2 loops).

Purpose: freeze per-case predictions for the X5 v4 console run (2026-10-20_x5v4_predictions_v1.md) before it happens.
Calibration source (in-sample, MEASURED-PHYS): W7 ROM B v3 `p5_ring_irq`, capture
`w7_overlap_v1/captures/20261020-121858_bv3_s1/telemetry.txt` (decoded token 22,029,965 ticks; layer-boundary waits
0 / 0 / 0 / 451,741 / 0 / 894,803 ticks for loads L0..L5; per-load transfer ~3,594,000 ticks; stage ticks
embed 103,909, head 1,625,392, attention akey+asoft+aval 3,444,424). SD read cost from
`2026-10-19_sd_tail_probe_physical_results_v1.md` (8 reads with PI before: 7.11 ms p50). Everything this script prints
is ANALYTIC: a hand schedule model, not the SIM and not a measurement.

Model: the CPU runs the decoder step by step (127 untimed prefill steps without head, then one timed decoded token with
head). Each layer-pass costs `c_fixed + c_attn * ctx/128` ms; loop-0 passes add `kv_extra` (K/V GEMVs + KV store).
Pass k of a token needs load (6*token + layer) at its first loop. Loads go to slot k % 3 and may issue once the PI is
idle, the chain is not stopped/held, and load k-3 has finished its last pass (released at the next pass start or at the
token end). Completions re-issue from the ISR at once. SD policies follow `benchmarks/n64/heldout_x5_v4/x5v4_main.c`:
tokstart quiesces at step start (waits for the in-flight DMA), runs the 8 reads, resumes; deferred holds issue at step
start, runs the job inside the pass-0 fence wait loop only while no DMA is in flight, else at the layer-pass-1 deadline
(forced: waits for the in-flight DMA). The Engram stand-in runs on the CPU/RSP at layer-pass 1 in both SD policies.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pwd0  # noqa: E402

TICKS_PER_MS = 46_875.0
PI_BYTES_PER_MS = 1_131_008 / (3_594_000 / TICKS_PER_MS) if pwd0.replaying("pwd5") else pwd0.rate() / 1000   # old value: measured W7 v3 per-load transfer, 64 KiB chunks, DOM1 5/5/15/1
LAYERS = 6
PASSES = 12
# layer-pass order: group g (0..2), loop r (0..1), layer l (0..1) -> physical layer 2g+l
ORDER = [(g, r, l) for g in range(3) for r in range(2) for l in range(2)]


def last_pass_of_layer(layer: int) -> int:
    g, l = divmod(layer, 2)
    return ORDER.index((g, 1, l))


def run(cfg: dict) -> dict:
    L = cfg["layer_bytes"] / PI_BYTES_PER_MS
    steps = cfg["steps"]
    total_loads = steps * LAYERS
    pass_end: dict[int, float] = {}          # global pass id (token*12+p) -> release time
    complete: dict[int, float] = {}
    st = {"busy_until": 0.0, "inflight": None, "next": 0, "stopped": False, "hold": False, "pi_idle": 0.0}

    def slot_free(k: int, t: float) -> bool:
        if k < 3:
            return True
        prev = k - 3
        tok, layer = divmod(prev, LAYERS)
        gp = tok * PASSES + last_pass_of_layer(layer)
        return gp in pass_end and pass_end[gp] <= t

    def try_issue(t: float) -> None:
        if st["inflight"] is not None or st["stopped"] or st["hold"] or st["next"] >= total_loads:
            return
        k = st["next"]
        if not slot_free(k, t):
            return
        start = max(t, st["busy_until"])
        st["pi_idle"] += max(0.0, start - st["busy_until"]) if k > 0 else 0.0
        st["inflight"] = k
        st["busy_until"] = start + L
        st["next"] += 1

    def advance(t: float) -> None:
        """Process PI completions up to time t (ISR re-issue at each completion time)."""
        while st["inflight"] is not None and st["busy_until"] <= t:
            k = st["inflight"]
            tc = st["busy_until"]
            complete[k] = tc
            st["inflight"] = None
            try_issue(tc)
            # a slot may have been released between tc and t by the CPU; the pass-start poll covers that case

    def wait_load(k: int, t: float) -> float:
        while k not in complete:
            if st["inflight"] is None:
                raise RuntimeError(f"deadlock waiting for load {k} at {t:.3f}")
            advance(st["busy_until"])
        return max(t, complete[k])

    def wait_idle(t: float) -> float:
        if st["inflight"] is not None and st["busy_until"] > t:
            t = st["busy_until"]
        advance(t)
        return t

    def sd_job(t: float) -> float:
        # PI bus is busy with SD reads; no weight DMA may run (guaranteed by quiesce/hold)
        st["pi_idle"] += max(0.0, t - st["busy_until"])
        st["busy_until"] = t + cfg["sd_ms"]
        return t + cfg["sd_ms"]

    t = 0.0
    try_issue(t)
    out = {}
    for tok in range(steps):
        decode = tok == steps - 1
        ctx = tok + 1
        advance(t)
        t0 = t
        idle0 = st["pi_idle"]
        waits = [0.0] * LAYERS
        sd_wait = 0.0
        deadline_hit = 0
        sd_done = cfg["policy"] not in ("tokstart", "deferred")
        if cfg["policy"] == "tokstart":
            st["stopped"] = True
            t1 = wait_idle(t)
            sd_wait = t1 - t
            t = sd_job(t1)
            st["stopped"] = False
            advance(t)
            try_issue(t)
            sd_done = True
        elif cfg["policy"] == "deferred":
            st["hold"] = True
        t += cfg["embed_ms"]
        for p, (g, r, l) in enumerate(ORDER):
            advance(t)
            if p == 1 and cfg["policy"] in ("tokstart", "deferred"):
                if not sd_done:                                   # deadline at layer-pass 1: forced job
                    deadline_hit = 1
                    t1 = wait_idle(t)
                    sd_wait += t1 - t
                    t = sd_job(t1)
                    st["hold"] = False
                    advance(t)
                    try_issue(t)
                    sd_done = True
                t += cfg["standin_ms"]
                advance(t)
            gp = tok * PASSES + p
            if p > 0:
                pass_end[gp - 1] = t                              # chain_pass_start releases the previous pass
            elif tok > 0:
                pass  # previous token's last pass was released at its token end
            try_issue(t)
            layer = 2 * g + l
            if r == 0:
                k = tok * LAYERS + layer
                w0 = t
                while k not in complete:
                    if cfg["policy"] == "deferred" and not sd_done and st["inflight"] is None:
                        t = sd_job(t)                                 # sd_service(false) inside the fence wait loop
                        st["hold"] = False
                        advance(t)
                        try_issue(t)
                        sd_done = True
                        continue
                    if st["inflight"] is None:
                        raise RuntimeError(f"deadlock tok {tok} pass {p} load {k}")
                    advance(st["busy_until"])
                    if cfg["policy"] == "deferred" and not sd_done and st["inflight"] is None and k not in complete:
                        continue
                t = max(t, complete[k])
                waits[layer] = t - w0
            t += cfg["c_fixed"] + cfg["c_attn"] * (ctx / 128.0 if cfg["attn_scales"] else 1.0) + (cfg["kv_extra"] if r == 0 else -cfg["kv_extra"])
        # token end: release last pass, then head (decode only)
        pass_end[tok * PASSES + PASSES - 1] = t
        advance(t)
        try_issue(t)
        if decode:
            t += cfg["head_ms"]
            advance(t)
            out = {
                "ms_per_token": round(t - t0, 3),
                "waits_ms": [round(w, 2) for w in waits],
                "sd_pi_wait_ms": round(sd_wait, 2),
                "deadline_hits": deadline_hit,
                "pi_idle_ms_in_token": round(st["pi_idle"] - idle0, 2),
            }
        else:
            t += cfg["step_gap_ms"]
    return out


BASE = {
    "layer_bytes": 1_131_008, "steps": 128, "policy": "p5",
    "embed_ms": 103_909 / TICKS_PER_MS, "head_ms": 1_625_392 / TICKS_PER_MS,
    # decoded non-wait compute 20,682,960 ticks = 441.24 ms; minus embed and head -> 33.3 ms per layer-pass on average
    "c_attn": 3_444_424 / TICKS_PER_MS / PASSES, "kv_extra": 1.0, "attn_scales": True,
    "c_fixed": 33.3 - 3_444_424 / TICKS_PER_MS / PASSES - 0.5,
    "step_gap_ms": 0.0, "sd_ms": 7.2, "standin_ms": 3.0,
}
W7_P5_MS = 469.97


def calibrate_gap(cfg: dict) -> dict:
    """Fit the untimed per-step work outside e_step (sample_heap, aux poll, bookkeeping) to the measured W7 v3 p5 token."""
    lo, hi = 0.0, 60.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if run({**cfg, "policy": "p5", "step_gap_ms": mid})["ms_per_token"] > W7_P5_MS:
            lo = mid
        else:
            hi = mid
    return {**cfg, "step_gap_ms": round((lo + hi) / 2, 4)}


W7_P5_WAITS = [0.0, 0.0, 0.0, 451_741 / TICKS_PER_MS, 0.0, 894_803 / TICKS_PER_MS]
F1344_EXTRA = 5.0   # per layer-pass: FFN GEMV +491,520 MACs (+4.0 ms at the measured 123 MMAC/s) + SwiGLU/act x1.3125 (+0.9 ms)
WIDTHS = (("f1024", 0.0, 1_131_008), ("f1344", F1344_EXTRA, 1_378_688))
POLICIES = ("p5", "tokstart", "deferred")


def wait_error(cfg: dict) -> float:
    w = run({**cfg, "policy": "p5"})["waits_ms"]
    return sum(abs(a - b) for a, b in zip(w, W7_P5_WAITS))


def fitted_configs() -> list[tuple[float, dict]]:
    """Every structural variant, gap-calibrated to the measured token time, scored by its error on the measured waits."""
    out = []
    for attn_scales in (True, False):
        for kv in (0.3, 0.7, 1.5):
            for dc in (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
                c = calibrate_gap({**BASE, "attn_scales": attn_scales, "kv_extra": kv, "c_fixed": BASE["c_fixed"] + dc})
                if abs(run(c)["ms_per_token"] - W7_P5_MS) > 0.5:
                    continue
                out.append((round(wait_error(c), 2), c))
    out.sort(key=lambda x: x[0])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args()
    fits = fitted_configs()
    best_err, best = fits[0]
    plausible = [c for e, c in fits if e <= 5.0]
    res = {"label": "ANALYTIC (hand schedule model, in-sample fit to W7 v3 p5)",
           "best_fit": {"wait_error_ms": best_err, "step_gap_ms": best["step_gap_ms"], "c_fixed": round(best["c_fixed"], 3),
                        "kv_extra": best["kv_extra"], "attn_scales": best["attn_scales"], "p5_check": run(best),
                        "measured_w7_v3_p5": {"ms_per_token": W7_P5_MS, "waits_ms": [round(w, 2) for w in W7_P5_WAITS]}},
           "plausible_fits": len(plausible), "cases": {}, "range_ms": {}}
    for name, extra, nbytes in WIDTHS:
        for pol in POLICIES:
            key = f"{name}_{pol}"
            res["cases"][key] = run({**best, "layer_bytes": nbytes, "c_fixed": best["c_fixed"] + extra, "policy": pol})
            vals = []
            for c in plausible:
                for dx in ((0.0,) if name == "f1024" else (-1.5, 0.0, 1.5)):
                    for standin in (2.0, 5.0):
                        for sd in (7.1, 7.6):
                            vals.append(run({**c, "layer_bytes": nbytes, "c_fixed": c["c_fixed"] + extra + dx, "policy": pol,
                                             "standin_ms": standin, "sd_ms": sd})["ms_per_token"])
            res["range_ms"][key] = [round(min(vals), 1), round(max(vals), 1)]
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

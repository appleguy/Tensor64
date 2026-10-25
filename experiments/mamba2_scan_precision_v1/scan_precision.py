#!/usr/bin/env python3
"""HOST numerical oracle: how well does the repo's int16 Mamba2 scan arithmetic track a float64 scan?

Arithmetic under test is the update of benchmarks/n64/rsp/rsp_mamba_scan.S (Falcon overlay, Ares-only evidence so far):
    st' = clamp16((st*r_q15 + B_q15*c_q15 + 0x4000) >> 15)      (vmulf + vmacf, round half up, saturating)
    y   = sum_n C_q15[n] * st[n]                                   (exact int32 dot, dequantised per row)
Parameters are drawn from the generic Mamba2 initialisation prior, NOT from any trained checkpoint
(A ~ -U(1,16), dt ~ logU(1e-3, 1e-1) per head, per-token dt jitter lognormal sigma 0.3, x/B/C ~ N(0,1)).
Python because the question is numerical (numpy int64 emulation); no model, GPU or console is involved.

Usage: scan_precision.py [--out RESULT.json] [--seeds 5]
"""
import argparse, json, hashlib
import numpy as np

# decay classes by the head's mean per-token decay gap 1-r
BUCKETS = [(0.0, 0.003), (0.003, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 1.01)]
Q = 32768


def draw(rng, heads, P, N, T):
    dt_h = np.exp(rng.uniform(np.log(1e-3), np.log(1e-1), heads))
    A_h = rng.uniform(1.0, 16.0, heads)
    dt = dt_h[None, :] * np.exp(0.3 * rng.standard_normal((T, heads)))        # (T,H)
    r = np.exp(-dt * A_h[None, :])                                            # (T,H)
    x = rng.standard_normal((T, heads, P))
    B = rng.standard_normal((T, N))
    C = rng.standard_normal((T, N))
    return dt, r, x, B, C


def float_scan(r, c, B, C, heads, P, N, T):
    """Reference in float64. c: (T,H,P) = dt*x. Returns y (T,H,P) and max |state| per head."""
    h = np.zeros((heads, P, N))
    y = np.empty((T, heads, P))
    hmax = np.zeros(heads)
    for t in range(T):
        h = r[t][:, None, None] * h + c[t][:, :, None] * B[t][None, None, :]
        y[t] = h @ C[t]
        hmax = np.maximum(hmax, np.abs(h).reshape(heads, -1).max(axis=1))
    return y, hmax


def scales(c, B, C, hmax, mult, clip_sigma=None):
    """Per-head scales (oracle-calibrated on the float pass). State full scale = SB*Sc; mult is the float max|state|
    divided by the wanted full scale (0.5 = one bit of headroom, 1 = tight, 2 = saturates where the float state exceeds
    half scale). Sc is floored at the largest |c| of the head so the injection coefficient itself never clips: the
    overlay has no extra shift between B*c and the state, so state scale = SB*Sc is forced."""
    SB = np.abs(B).max(); SC = np.abs(C).max()
    if clip_sigma:                                          # intervention: B and C full scale at k*rms, outliers saturate
        SB = min(SB, clip_sigma * np.sqrt(np.mean(B ** 2))); SC = min(SC, clip_sigma * np.sqrt(np.mean(C ** 2)))
    cmax = np.abs(c).max(axis=(0, 2))                       # (H,)
    Sc = np.maximum(np.maximum(hmax / mult, 1e-30) / SB, cmax)
    return SB, SC, Sc, SB * Sc                              # last = full-scale state value per head


def overlay_step(st, r_q, B_q, c_q):
    """One vmulf+vmacf step before saturation: (st*r + B*c + 0x4000) >> 15, floor (arithmetic shift)."""
    return (st * r_q + B_q * c_q + 0x4000) >> 15


def fixed_scan(r, c, B, C, hmax, mult, bits, heads, P, N, T, clip_sigma=None, extra=0):
    """Emulate the overlay arithmetic exactly (see module docstring); bits < 16 rounds the state to a multiple of 2^(16-bits)."""
    SB, SC, Sc, rng_h = scales(c, B, C, hmax, mult, clip_sigma)
    r_q = np.minimum(np.rint(r * Q), Q - 1).astype(np.int64)                         # (T,H)
    c_q = np.clip(np.rint(c / Sc[None, :, None] * 32767), -32768, 32767).astype(np.int64)  # (T,H,P)
    B_q = np.clip(np.rint(B / SB * 32767), -32768, 32767).astype(np.int64)         # (T,N)
    C_q = np.clip(np.rint(C / SC * 32767), -32768, 32767).astype(np.int64)         # (T,N)
    step = 1 << (16 - bits)
    # extra > 0: hypothetical wider state (16+extra bits) with the same coefficients; B*c enters at 2^extra finer resolution
    hi = (32767 << extra) + ((1 << extra) - 1)
    st = np.zeros((heads, P, N), dtype=np.int64)
    y = np.empty((T, heads, P))
    clips = 0
    lsb = rng_h / 32766.0                                   # state value per LSB, (H,)
    for t in range(T):
        if extra:
            new = (st * r_q[t][:, None, None] + (B_q[t][None, None, :] * c_q[t][:, :, None] << extra) + 0x4000) >> 15
        else:
            new = overlay_step(st, r_q[t][:, None, None], B_q[t][None, None, :], c_q[t][:, :, None])
        if step > 1:
            new = ((new + step // 2) // step) * step        # coarser state: round half up to a multiple of step
        clips += int(((new > hi) | (new < -hi - 1)).sum())
        st = np.clip(new, -hi - 1, hi)
        dots = st @ C_q[t]                                  # (H,P) exact
        y[t] = dots * (lsb[:, None] / (1 << extra)) * (SC / 32767.0)
    return y, clips


def quantised_inputs_float(r, c, B, C, hmax, mult, heads, P, N, T):
    """Float64 state but with the same Q15 coefficient quantisation: separates coefficient from state error."""
    SB, SC, Sc, rng_h = scales(c, B, C, hmax, mult)
    rq = np.minimum(np.rint(r * Q), Q - 1) / Q
    cq = np.clip(np.rint(c / Sc[None, :, None] * 32767), -32768, 32767) / 32767 * Sc[None, :, None]
    Bq = np.clip(np.rint(B / SB * 32767), -32768, 32767) / 32767 * SB
    Cq = np.clip(np.rint(C / SC * 32767), -32768, 32767) / 32767 * SC
    y, _ = float_scan(rq, cq, Bq, Cq, heads, P, N, T)
    return y


def rel_rms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)))


def run(heads, P, N, T, bits, mult, seeds):
    per_bucket = {i: [] for i in range(len(BUCKETS))}
    per_bucket_coef = {i: [] for i in range(len(BUCKETS))}
    clip_rate = []
    for s in range(seeds):
        rng = np.random.default_rng(1000 + s)
        dt, r, x, B, C = draw(rng, heads, P, N, T)
        c = dt[:, :, None] * x
        yf, hmax = float_scan(r, c, B, C, heads, P, N, T)
        yx, clips = fixed_scan(r, c, B, C, hmax, mult, bits, heads, P, N, T)
        yc = quantised_inputs_float(r, c, B, C, hmax, mult, heads, P, N, T)
        gap = (1 - r).mean(axis=0)
        for h in range(heads):
            for i, (lo, hi) in enumerate(BUCKETS):
                if lo <= gap[h] < hi:
                    per_bucket[i].append(rel_rms(yx[:, h], yf[:, h]))
                    per_bucket_coef[i].append(rel_rms(yc[:, h], yf[:, h]))
        clip_rate.append(clips / (T * heads * P * N))
    out = []
    for i, (lo, hi) in enumerate(BUCKETS):
        v, w = per_bucket[i], per_bucket_coef[i]
        out.append({"gap_lo": lo, "gap_hi": hi, "n_heads": len(v),
                    "full_median": float(np.median(v)) if v else None, "full_max": float(np.max(v)) if v else None,
                    "coef_only_median": float(np.median(w)) if w else None})
    return {"heads": heads, "P": P, "N": N, "T": T, "bits": bits, "mult": mult, "seeds": seeds,
            "clip_fraction_of_state_updates": float(np.mean(clip_rate)), "by_decay_gap": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scan_precision_result.json")
    ap.add_argument("--seeds", type=int, default=24)
    a = ap.parse_args()
    geoms = [("t64_trunk_d512", 8, 64, 64), ("falcon_overlay_768rows", 24, 32, 64)]
    results = []
    for name, H, P, N in geoms:
        for T in (256, 1024):
            for bits in (16, 12, 8):
                for mult in (0.25, 0.5, 1.0, 2.0):
                    if bits != 16 and (T != 256 or mult != 1.0):
                        continue        # coarse-state sweep only at the main setting
                    res = run(H, P, N, T, bits, mult, a.seeds)
                    res["geometry"] = name
                    results.append(res)
                    print(f"{name} T={T} bits={bits} mult={mult} clip={res['clip_fraction_of_state_updates']:.2e}")
                    for b in res["by_decay_gap"]:
                        if b["n_heads"]:
                            print(f"   gap[{b['gap_lo']:.3f},{b['gap_hi']:.3f}) heads={b['n_heads']:3d} "
                                  f"full med {b['full_median']:.4f} max {b['full_max']:.4f} coef-only med {b['coef_only_median']:.4f}")
    with open(a.out, "w") as f:
        json.dump({"script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "results": results}, f, indent=1)


if __name__ == "__main__":
    main()

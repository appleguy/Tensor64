#!/usr/bin/env python3
"""CPU/NumPy P1 *student-space* soft-label truncation and precision audit.

Synthetic full-support distributions permit exact comparisons. Real top-32-only
sentinels permit measured coverage and stored-value quantization, NOT full KL.
No inference, GPU, network or writes outside the caller-selected output.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

KS = (16, 32, 64, 128)
MODES = ("drop", "uniform_residual", "single_residual_bucket", "renormalised")
QUANTS = ("fp16", "bf16", "int8_linear", "int8_log", "uint8_row")
EPS = 1e-300


def _prob(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 1 or not len(a) or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError("probability vector must be finite, nonnegative and one-dimensional")
    if not np.isclose(a.sum(), 1.0, atol=1e-9, rtol=0):
        raise ValueError("probabilities must sum to one")
    return a / a.sum()


def project_p1(teacher_probs, projection, student_vocab):
    """Scatter full teacher probabilities BEFORE top-k, retaining excluded mass."""
    p = _prob(teacher_probs)
    proj = np.asarray(projection)
    if proj.shape != p.shape or not np.issubdtype(proj.dtype, np.integer):
        raise ValueError("teacher projection shape/type mismatch")
    if student_vocab <= 0 or np.any(proj < -1) or np.any(proj >= student_vocab):
        raise ValueError("invalid P1 student IDs")
    keep = proj >= 0
    dense = np.bincount(proj[keep], weights=p[keep], minlength=student_vocab)
    mass = float(dense.sum())
    if mass < 1e-12:
        raise ValueError("no projectable teacher probability")
    return dense / mass, mass, float(p[~keep].sum())


def _bf16_round(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32).copy()
    bits = (bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return bits.view(np.float32).astype(np.float64)


def quantize_probs(probs, kind):
    """Quantize selected conditional probabilities, returning decoded p and per-row header bytes.

    int8_linear uses a FIXED [0,1] probability grid of 256 codes,
    stored as signed int8(code - 128).
    int8_log uses per-row affine [min(log p), max(log p)] over signed 8-bit.
    uint8_row uses per-row linear [0, max(p)] probability scale of 256 codes.
    """
    a = np.asarray(probs, np.float64)
    if np.any(a <= 0) or np.any(~np.isfinite(a)) or len(a) == 0:
        raise ValueError("selected probabilities must be positive finite")
    if kind == "fp16":
        out, overhead = np.exp(np.log(a).astype(np.float16).astype(np.float64)), 0
    elif kind == "bf16":
        out, overhead = np.exp(_bf16_round(np.log(a))), 0
    elif kind == "int8_linear":
        # All 256 signed int8 codes are used via an offset of -128.
        out, overhead = np.rint(a * 255).clip(0, 255) / 255, 0
    elif kind == "int8_log":
        x = np.log(a)
        # Two stored fp32 endpoints, not idealised fp64 header parameters.
        lo = float(np.float32(x.min()))
        hi = float(np.float32(x.max()))
        code = np.rint((x - lo) * 255 / max(hi - lo, 1e-30)).clip(0, 255)
        out = np.exp(lo + code * ((hi - lo) / 255))
        overhead = 8
    elif kind == "uint8_row":
        # One stored fp32 scale; simulate its actual roundtrip.
        hi = float(np.float32(a.max()))
        out, overhead = np.rint(a * 255 / hi).clip(0, 255) * (hi / 255), 4
    else:
        raise ValueError("unknown quantizer")
    return np.asarray(out, np.float64), overhead


def storage_bytes(k, quant, student_vocab=8192):
    """Core fixed-record bytes only; two float32 masses (M and conditional tail)."""
    if (type(k) is not int or type(student_vocab) is not int or
            k <= 0 or student_vocab <= 0 or k > student_vocab):
        raise ValueError("invalid dimensions: integral 1 <= k <= student_vocab required")
    if quant not in QUANTS:
        raise ValueError("unknown quantizer")
    value_width = 2 if quant in ("fp16", "bf16") else 1
    header = 8 if quant == "int8_log" else 4 if quant == "uint8_row" else 0
    return k * ((2 if student_vocab <= 65536 else 4) + value_width) + 8 + header


def make_record(p, k, quant, mode, *, space="student:p1:test", projectable_mass=1.0):
    p = _prob(p)
    if k < 1 or k >= len(p):
        raise ValueError("k must leave a nonempty complement for tail tests")
    if mode not in MODES or not isinstance(space, str) or not space.startswith("student:p1:"):
        raise ValueError("unknown tail mode or invalid target space")
    ids = np.argsort(-p, kind="stable")[:k]
    original = p[ids]
    vals, _ = quantize_probs(original, quant)
    # Preserve the measured scalar tail from the full-precision row, independently of quantization.
    tail = float(1.0 - original.sum())
    return dict(ids=ids, values=vals, tail=tail, projectable_mass=projectable_mass,
                mode=mode, quant=quant, space=space)


def reconstruct(record, student_probs):
    """Equivalent dense target for the cached *objective* at a fixed student softmax.

    For a residual bucket -tail*log(sum(s_outside)), equivalent omitted-token
    gradient target is STORED tail*s_j/s_outside, not (1 - rounded_top.sum()).
    This returns the actual, possibly slightly nonnormalised, decoded loss
    coefficients so gradient fidelity includes precision-induced mass drift.
    For 'drop', missing mass is deliberately unassigned.
    """
    s = _prob(student_probs)
    if np.any(s <= 0):
        raise ValueError("strictly positive student probabilities required; use logits for extreme softmax values")
    ids = np.asarray(record["ids"], np.int64)
    vals = np.asarray(record["values"], np.float64)
    if ids.ndim != 1 or vals.shape != ids.shape or len(set(ids.tolist())) != len(ids) or (ids < 0).any() or (ids >= len(s)).any():
        raise ValueError("invalid or duplicate student IDs")
    if not np.all(np.isfinite(vals)) or (vals < 0).any():
        raise ValueError("bad cached values")
    mode = record["mode"]
    mask = np.ones(len(s), dtype=bool)
    mask[ids] = False
    if not mask.any():
        raise ValueError("no tail complement")
    q = np.zeros(len(s), dtype=np.float64)
    if mode == "renormalised":
        if vals.sum() <= 0:
            raise ValueError("empty renormalized top-k")
        q[ids] = vals / vals.sum()
    elif mode == "drop":
        q[ids] = vals
    elif mode in ("single_residual_bucket", "uniform_residual"):
        tail = float(record["tail"])
        if not np.isfinite(tail) or not 0 <= tail <= 1:
            raise ValueError("invalid stored conditional tail")
        q[ids] = vals
        q[mask] = (tail * s[mask] / s[mask].sum() if mode == "single_residual_bucket"
                   else tail / int(mask.sum()))
    else:
        raise ValueError("unknown mode")
    return q


def kl_divergence(p, q, *, exact_space, approx_space):
    """Never apply teacher token IDs as student IDs, even if shapes match."""
    if exact_space != approx_space or not str(exact_space).startswith("student:p1:"):
        raise ValueError("mismatched token-ID spaces: project teacher distribution to student P1 first")
    a = _prob(p)
    b = np.asarray(q, np.float64)
    if a.shape != b.shape or np.any(b < 0) or not np.all(np.isfinite(b)):
        raise ValueError("bad reconstructed distribution")
    if np.any((a > 0) & (b <= 0)):
        return math.inf
    nz = a > 0
    return float(np.sum(a[nz] * np.log(a[nz] / b[nz])))


def metrics(p, record, student_probs):
    p, s = _prob(p), _prob(student_probs)
    if len(p) != len(s):
        raise ValueError("student shape mismatch")
    q = reconstruct(record, s)
    space = record["space"]
    # A drop target is subnormalized: KL is not a distribution KL, report undefined.
    total_q = float(q.sum())
    # KL and ordinary TV require probability distributions. Normalise a
    # *diagnostic surrogate* for these metrics only. CE and gradients below
    # always use the actual unnormalised decoded loss coefficients.
    kl = (None if record["mode"] == "drop" else kl_divergence(
        p, q / total_q, exact_space=space, approx_space=space))
    if record["mode"] == "drop":
        # TV on augmented space with missing mass placed in an explicit sink.
        tv = .5 * (float(np.abs(p - q).sum()) + abs(1.0 - total_q))
    else:
        tv = .5 * float(np.abs(p - q / total_q).sum())
    # Signed cached KD-objective gap vs exact CE under the SAME student logits.
    # Bucket CE must use -tail*log(sum(s_outside)); the gradient-equivalent
    # dense q is NOT itself the bucket loss and cannot price its objective.
    exact_ce = float(-np.dot(p, np.log(s)))
    if record["mode"] == "single_residual_bucket":
        mask = np.ones(len(s), dtype=bool)
        mask[record["ids"]] = False
        cached_ce = float(-np.dot(q[record["ids"]], np.log(s[record["ids"]]))
                          - q[mask].sum() * np.log(s[mask].sum()))
    else:
        cached_ce = float(-np.dot(q, np.log(s)))
    ce_gap = cached_ce - exact_ce
    grad_ref = s - p
    grad = float(q.sum()) * s - q  # drop objective has sum(q)<1
    denom = np.linalg.norm(grad) * np.linalg.norm(grad_ref)
    cosine = float(np.dot(grad, grad_ref) / denom) if denom > 1e-14 else None
    return dict(kl=kl, ce_gap=ce_gap, tv=tv, gradient_cosine=cosine,
                decoded_target_mass=total_q,
                top_abs_error=float(np.max(np.abs(record["values"] - p[record["ids"]]))),
                decoded_closure_error=float(abs(record["values"].sum() + record["tail"] - 1.0)))


def verify_record(record, *, reference, student_probs, closure_tol=1e-3, max_tv=0.05,
                  max_top_error=0.002, expected_space=None,
                  teacher_probs=None, projection=None):
    """Verify conditional target; with full teacher row + map also verify M.

    Without full teacher probabilities, projectable_mass is only range-checked,
    never empirically validated. Neither a top-k cache nor token occurrences
    can prove the full-softmax excluded/projectable mass.
    """
    p = _prob(reference)
    if expected_space is None or record.get("space") != expected_space or not expected_space.startswith("student:p1:"):
        raise ValueError("mismatched or missing student-P1 ID space")
    if (teacher_probs is None) != (projection is None):
        raise ValueError("both full teacher probabilities and P1 projection are required")
    expected_m = None
    if teacher_probs is not None:
        computed_p, expected_m, excluded = project_p1(teacher_probs, projection, len(p))
        if np.max(np.abs(computed_p - p)) > min(closure_tol, max_top_error):
            raise ValueError("full teacher-P1 projection differs from supplied reference")
    ids = np.asarray(record["ids"])
    if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= len(p)):
        raise ValueError("invalid student IDs")
    if record.get("quant") not in QUANTS or record.get("mode") not in MODES:
        raise ValueError("invalid quantization or tail semantics")
    order = np.argsort(-p, kind="stable")[:len(ids)]
    if not np.array_equal(ids, order):
        raise ValueError("cache IDs are not sorted projected student top-k")
    m = float(record["projectable_mass"])
    tail = float(record["tail"])
    if not (0 < m <= 1 + closure_tol) or not (0 <= tail <= 1 + closure_tol):
        raise ValueError("invalid mass or tail")
    if expected_m is not None and abs(expected_m - m) > closure_tol:
        raise ValueError("cache projectable mass differs from full teacher-P1 reference")
    if np.any(np.asarray(record["values"]) < 0) or not np.all(np.isfinite(record["values"])):
        raise ValueError("invalid cache probabilities")
    if float(np.sum(record["values"])) <= 0 and float(p[ids].sum()) > 0:
        raise ValueError("zero retained top-k mass after quantization")
    # Tail in all formats is a FULL-PRECISION diagnostic, so the quantized sum
    # should close approximately. Also check against the reference unquantized tail.
    met = metrics(p, record, student_probs)
    if abs(tail - (1.0 - float(p[ids].sum()))) > closure_tol:
        raise ValueError("conditional tail disagrees with reference")
    if met["decoded_closure_error"] > closure_tol:
        raise ValueError("cache closure exceeds tolerance")
    if met["top_abs_error"] > max_top_error:
        raise ValueError("top-k reconstruction exceeds tolerance")
    if met["tv"] > max_tv:
        raise ValueError("total variation exceeds tolerance")
    met["projectable_mass_verified"] = expected_m is not None
    if expected_m is not None:
        met["reference_projectable_mass"] = expected_m
        met["reference_excluded_mass"] = excluded
    return met


def _zipf_beta_for_top32(coverage, vocab):
    """Fit a *synthetic* Zipf exponent to an observed top-32 mass statistic."""
    lo, hi = 0.0, 4.0
    ranks = np.arange(1, vocab + 1, dtype=np.float64)
    for _ in range(32):
        b = (lo + hi) / 2
        z = ranks ** -b
        top_mass = float(z[:32].sum() / z.sum())
        if top_mass < coverage:
            lo = b
        else:
            hi = b
    return (lo + hi) / 2


def synthetic_teacher(coverage, vocab=8192, excluded_mass=0.0001, *, seed=22):
    """Full-support Zipf synthetic teacher, extra P1 collision IDs + excluded IDs."""
    beta = _zipf_beta_for_top32(coverage, vocab)
    ranks = np.arange(1, vocab + 1, dtype=np.float64)
    weights = ranks ** -beta
    weights /= weights.sum()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(vocab)
    p = np.zeros(vocab + 32, dtype=np.float64)
    p[:vocab] = weights[perm] * (1 - excluded_mass)
    proj = np.concatenate([np.arange(vocab), perm[:16], np.full(16, -1)]).astype(np.int64)
    # Split 16 ranked student targets among two teacher tokens: projects back exactly.
    for j, target in enumerate(proj[vocab:vocab + 16]):
        moved = p[target] * 0.27
        p[target] -= moved
        p[vocab + j] = moved
    p[vocab + 16:] = excluded_mass / 16
    return p, proj, beta


def topk_extension_bounds(top_values, residual, vocab_size, k):
    """Rigorous conditional top-k mass bounds from sorted top32 ONLY.

    No distributional assumption: every omitted student bin is nonnegative
    and bounded by the last observed top32 value. Bounds are mathematically
    sharp, up to ties and floating-point rounding.
    """
    top = np.asarray(top_values, np.float64)
    if top.shape != (32,) or not np.all(np.isfinite(top)) or (top < 0).any():
        raise ValueError("expected 32 finite nonnegative probabilities")
    if np.any(np.diff(top) > 1e-8):
        raise ValueError("top32 must be sorted descending")
    remain = vocab_size - len(top)
    t = float(residual)
    if remain < 1 or k < 32 or k > vocab_size or not np.isfinite(t) or t < 0:
        raise ValueError("invalid omitted complement or k")
    if ((top[-1] <= 0 and t > 0) or
            abs(float(top.sum()) + t - 1) > 2e-5 or t > remain * top[-1] + 2e-5):
        raise ValueError("observed top32 and tail are infeasible")
    extra = min(k-32, remain)
    lower = float(top.sum()) + extra * t / remain
    upper = float(top.sum()) + min(t, extra * float(top[-1]))
    return min(1.0, lower), min(1.0, upper)


def complete_top32_tail(top_values, residual, vocab_size, shape):
    """Construct explicitly SYNTHETIC full student targets consistent with a stored top32.

    Shapes: flat is the lowest possible top64 mass, frontloaded maximizes it,
    and capped-Zipf (1/r rank) supplies an intermediate nonparametric stress
    family. This is not a reconstruction of any real teacher's unseen tail.
    """
    observed = np.asarray(top_values, np.float64)
    if shape not in ("flat", "frontloaded", "capped_zipf"):
        raise ValueError("unknown synthetic omitted-tail shape")
    topk_extension_bounds(observed, residual, vocab_size, 32)
    n = vocab_size - 32
    tail = float(residual)
    if shape == "flat":
        unseen = np.full(n, tail/n, dtype=np.float64)
    elif shape == "frontloaded":
        # Tiny nonzero floor allows log-prob encoding even if most of the
        # unseen distribution is concentrated in <=96 additional bins.
        floor = min(tail / (n*1e6), observed[-1] * 1e-9)
        unseen = np.full(n, floor, dtype=np.float64)
        left = max(0.0, tail - n*floor)
        capacity = max(0.0, float(observed[-1]) - floor)
        if capacity == 0 and left > 1e-12:
            raise ValueError("no tail capacity")
        full = min(n, int(left / capacity)) if capacity else 0
        unseen[:full] = float(observed[-1])
        left -= full * capacity
        if full < n:
            unseen[full] += left
    else:
        ranks = np.arange(1, n+1, dtype=np.float64)
        cap = float(observed[-1])
        lo, hi = 0.0, max(tail, cap * n)
        for _ in range(64):
            mid = (lo+hi)*0.5
            if np.minimum(cap, mid/ranks).sum() < tail:
                lo = mid
            else:
                hi = mid
        unseen = np.minimum(cap, hi/ranks)
        unseen *= tail/unseen.sum()
    if np.any(unseen < 0) or np.any(np.diff(unseen) > 1e-10) or (unseen > observed[-1]+1e-10).any():
        raise ValueError("bad synthetic tail construction")
    result = np.concatenate((observed, unseen))
    result /= result.sum()  # correct <=float32 stored-row mass drift only
    return _prob(result)


def _student_control(p):
    # Fixed, independent student probability predictor. Can be calibrated later.
    n = len(p)
    rng = np.random.default_rng(2026)
    z = rng.standard_normal(n) * 1.6
    z -= z.max()
    s = np.exp(z)
    return s / s.sum()


def audit(sample_npz=None, *, vocab=8192):
    host = None
    if sample_npz is not None:
        with np.load(sample_npz, allow_pickle=False) as data:
            for key in ("ids", "vals", "tail", "mass"):
                if key not in data:
                    raise ValueError("host sample missing " + key)
            v, ids, tail, mass = (np.asarray(data[k]) for k in ("vals", "ids", "tail", "mass"))
            if v.ndim != 2 or v.shape[1] != 32 or ids.shape != v.shape or mass.shape != tail.shape or mass.shape != (len(v),):
                raise ValueError("host data is not top32 P1 sentinel")
            if not np.all(np.isfinite(v)) or np.any(v < 0) or np.any(tail < 0) or np.max(abs(v.sum(1) + tail - 1)) > 1e-5:
                raise ValueError("corrupt real sentinel")
            host = dict(rows=int(len(v)), top32_coverage_quantiles=[float(x) for x in np.quantile(1-tail, [.1, .5, .9])],
                        projectable_mass_quantiles=[float(x) for x in np.quantile(mass, [.1, .5, .9])],
                        top32_mean=float(np.mean(1-tail)), source=str(sample_npz),
                        caveat="HOST-MEASURED projected top32 only; NO full-logit tail, entropy, exact KL or exact gradient")
            # Top16 can be recovered *exactly* from these ordered top32
            # student IDs; top64/top128 cannot be measured from a top32-only file.
            if np.any(ids < 0) or np.any(ids >= vocab) or np.any(np.diff(v, axis=1) > 1e-6):
                raise ValueError("real sentinel has out-of-range or non-descending student top32")
            if any(len(set(row)) != 32 for row in ids):
                raise ValueError("real sentinel repeats student IDs within a top32 row")
            host["measured_coverage_by_k"] = {}
            for kk in (16, 32):
                c = v[:, :kk].sum(axis=1, dtype=np.float64)
                host["measured_coverage_by_k"][str(kk)] = dict(
                    mean=float(c.mean()), p10=float(np.quantile(c, .1)),
                    median=float(np.median(c)), p90=float(np.quantile(c, .9)),
                    min=float(c.min()), max=float(c.max()))
            if "s" in data and np.asarray(data["s"]).shape == (len(v),):
                pos = np.asarray(data["s"])
                host["coverage_by_student_position"] = {}
                for key, mask in (("0-31", pos < 32), ("32-127", (pos >= 32) & (pos < 128)),
                                  ("128+", pos >= 128)):
                    if mask.any():
                        c = v[mask, :32].sum(axis=1, dtype=np.float64)
                        host["coverage_by_student_position"][key] = dict(
                            rows=int(mask.sum()), top32_median=float(np.median(c)),
                            top32_p10=float(np.quantile(c, .1)))
            # Rigorous, distribution-free k64/k128 bounds from the host
            # top32 boundary probability and omitted mass. These are bounded
            # extrapolations, emphatically NOT measured k64/k128.
            host["topk_mass_bounds_from_top32"] = {}
            full_top = v.sum(axis=1, dtype=np.float64)
            for kk in (64, 128):
                # Stored float32 top32+tail closure may slightly exceed 1.
                # Clip mathematical bounds to the probability simplex.
                lo = np.clip(full_top + (kk-32)*tail/(vocab-32), 0.0, 1.0)
                hi = np.clip(full_top + np.minimum(tail, (kk-32)*v[:, -1]), 0.0, 1.0)
                if np.any(lo > hi + 2e-5):
                    raise ValueError("impossible measured top32 tail bounds")
                host["topk_mass_bounds_from_top32"][str(kk)] = {
                    "evidence": "BOUNDED, not measured at this k",
                    "lower_quantiles_p10_p50_p90": [float(x) for x in np.quantile(lo, (.1, .5, .9))],
                    "upper_quantiles_p10_p50_p90": [float(x) for x in np.quantile(hi, (.1, .5, .9))],
                    "max_bound_width": float(np.max(hi-lo)),
                    "median_bound_width": float(np.median(hi-lo))}
            host["synthetic_tail_completion_stress"] = []
            for label, frac in (("p10", .1), ("p50", .5), ("p90", .9)):
                ix = int(np.argmin(np.abs(full_top - np.quantile(full_top, frac))))
                for shape in ("flat", "capped_zipf", "frontloaded"):
                    complete = complete_top32_tail(v[ix], float(tail[ix]), vocab, shape)
                    sp = _student_control(complete)
                    for kk in (32, 64, 128):
                        rec = make_record(complete, kk, "fp16", "single_residual_bucket",
                                          space="student:p1:synthetic-tail-only")
                        met = metrics(complete, rec, sp)
                        host["synthetic_tail_completion_stress"].append({
                            "evidence": "SYNTHETIC-TAIL-COMPLETION, not measured full distribution",
                            "observed_top32_quantile": label,
                            "shape": shape, "k": kk,
                            "retained_conditional_mass": float(1-rec["tail"]),
                            "tv": met["tv"], "kl": met["kl"],
                            "gradient_cosine": met["gradient_cosine"]})
            host["quantization_top32"] = {}
            for quant in QUANTS:
                errors, closure = [], []
                for row, t in zip(v, tail):
                    dec, _ = quantize_probs(row, quant)
                    errors.append(np.max(np.abs(dec-row)))
                    closure.append(abs(dec.sum() + t - 1))
                host["quantization_top32"][quant] = dict(max_top_error_p50=float(np.median(errors)),
                    max_top_error_p90=float(np.quantile(errors,.9)), closure_error_p90=float(np.quantile(closure,.9)))
    coverage_levels = (host["top32_coverage_quantiles"] if host else [.74, .95, .998])
    rows, families = [], []
    for j, mass32 in enumerate(coverage_levels):
        tp, proj, beta = synthetic_teacher(mass32, vocab=vocab, seed=22+j)
        p, m, excluded = project_p1(tp, proj, vocab)
        s = _student_control(p)
        families.append(dict(name=("low", "median", "high")[j], source="SYNTHETIC", beta=beta,
                             entropy_nats=float(-np.dot(p, np.log(p))), full_projectable_mass=m,
                             excluded_mass=excluded, calibrated_top32_mass=float(np.sort(p)[-32:].sum())))
        for k in KS:
            for mode in MODES:
                for quant in QUANTS:
                    record = make_record(p, k, quant, mode, projectable_mass=m)
                    met = metrics(p, record, s)
                    near = metrics(p, record, 0.90*p + 0.10/len(p))
                    uniform = metrics(p, record, np.ones(len(p))/len(p))
                    met["grad_cosine_near"] = near["gradient_cosine"]
                    met["grad_cosine_uniform"] = uniform["gradient_cosine"]
                    met["grad_cosine_worst"] = min(
                        x for x in (met["gradient_cosine"], near["gradient_cosine"],
                                    uniform["gradient_cosine"]) if x is not None)
                    if isinstance(met["kl"], float) and math.isinf(met["kl"]):
                        met["kl"] = "INF"  # strict JSON, not a finite KL
                    rows.append(dict(family=("low", "median", "high")[j], k=k, tail_mode=mode,
                                     quant=quant, bytes_per_position=storage_bytes(k, quant, vocab),
                                     size_41m_bytes=storage_bytes(k, quant, vocab)*41600000,
                                     size_650m_bytes=storage_bytes(k, quant, vocab)*650000000,
                                     original_top_mass=float(1-record["tail"]), **met))
    return dict(method="P1 project FULL teacher distribution, normalize projectable mass, THEN topk",
                caveat="SYNTHETIC KL/gradient metrics are deterministic simulations only, no student training quality claims",
                host=host, families=families, rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--sample-npz", type=Path)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--vocab", type=int, default=8192)
    v = sub.add_parser("verify")
    v.add_argument("record", type=Path, help="NPZ with ids, values, tail, projectable_mass, reference, student_probs, space, mode")
    v.add_argument("--space", required=True, help="expected pinned student:p1:<hash>")
    v.add_argument("--closure-tol", type=float, default=1e-3)
    v.add_argument("--max-tv", type=float, default=0.05)
    v.add_argument("--max-top-error", type=float, default=0.002)
    args = parser.parse_args(argv)
    try:
        if args.cmd == "audit":
            result = audit(args.sample_npz, vocab=args.vocab)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
            print(f"SYNTHETIC audit {len(result['rows'])} settings; HOST-MEASURED rows {result['host']['rows'] if result['host'] else 0}; {args.out}")
        else:
            with np.load(args.record, allow_pickle=False) as z:
                rec = {key: z[key].item() if z[key].ndim == 0 else z[key]
                       for key in z.files}
            result = verify_record(rec, reference=rec["reference"], student_probs=rec["student_probs"],
                                   closure_tol=args.closure_tol, max_tv=args.max_tv,
                                   max_top_error=args.max_top_error, expected_space=args.space,
                                   teacher_probs=rec.get("teacher_probs"), projection=rec.get("projection"))
            if isinstance(result["kl"], float) and math.isinf(result["kl"]):
                result["kl"] = "INF"  # a valid support-truncated result, strict JSON
            print(json.dumps(result, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.exit(status=2, message=f"FAIL: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())

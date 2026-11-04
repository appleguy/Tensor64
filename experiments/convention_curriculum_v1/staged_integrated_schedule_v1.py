#!/usr/bin/env python3
"""Deterministic staged-vs-integrated mixture scheduler for SCO-302 (issue SCO-632).

Turns one pool of training examples into two arm orderings with identical
content (each arm is a permutation of the pool), measured in supervised
(loss-masked) target positions:

- control (integrated/blended): the whole run targets 45% prose / 45%
  grounded dialogue / 10% persona, checked within +/-0.5 percentage points
  in every 10% window of supervised positions.
- challenger (staged): first 20% of supervised positions at 70/25/5,
  middle 60% at 45/45/10, final 20% at 20/65/15; each phase checked within
  +/-0.5 pp in supervised positions. The cumulative mixture over the whole
  run is identical to the control (both equal the pool's own mixture, which
  feasibility requires to be 45/45/10 within tolerance).

Everything here is pure: same (pool, seeds) => byte-identical manifest.
Evidence class: ANALYTIC/HOST (deterministic CPU accounting only). No GPU,
no N64, no training, no inference. This module only fixes ordering and
accounting; it does not start training and does not touch SCO-302 status.

Public API (pure functions):
  validate_examples(examples)
  pool_totals(examples)
  check_feasibility(examples, arm)      -> raises InfeasiblePoolError
  schedule_arm(examples, arm, seed)     -> (ordering, realized stats)
  realized_span_shares(examples, ordering, spans)
  verify_ordering(examples, ordering, arm)  -> raises ScheduleToleranceError
  build_synthetic_pool(example_count, seed)
  build_manifest(examples, init_seeds)
  render_manifest_bytes(manifest) / manifest_sha256(manifest)
  verify_manifest(manifest, examples)

CLI (frozen example manifest, synthetic pool, no real data):
  uv run --offline --no-project python -B staged_integrated_schedule_v1.py \
      --synthetic-count 3200 --synthetic-seed 20261103 \
      --init-seeds 1,2 --out /path/to/manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys

SCHEMA = "staged-integrated-schedule-v1"
FORMATS = ("prose", "dialogue", "persona")
CONTROL_TARGETS = {"prose": 0.45, "dialogue": 0.45, "persona": 0.10}
CHALLENGER_PHASES = (
    {"name": "phase1", "lo": 0.0, "hi": 0.2,
     "targets": {"prose": 0.70, "dialogue": 0.25, "persona": 0.05}},
    {"name": "phase2", "lo": 0.2, "hi": 0.8,
     "targets": {"prose": 0.45, "dialogue": 0.45, "persona": 0.10}},
    {"name": "phase3", "lo": 0.8, "hi": 1.0,
     "targets": {"prose": 0.20, "dialogue": 0.65, "persona": 0.15}},
)
TOLERANCE = 0.005  # +/-0.5 percentage points, supervised positions
_EPS = 1e-9


class InfeasiblePoolError(ValueError):
    """The pool cannot satisfy the required mixture (clear, specific reasons)."""


class ScheduleToleranceError(RuntimeError):
    """A produced ordering drifted more than TOLERANCE from a target span."""


# ---------------------------------------------------------------------------
# Pool validation and totals
# ---------------------------------------------------------------------------

def validate_examples(examples):
    """Validate the pool; return {id: (format, supervised_positions)}."""
    if not isinstance(examples, (list, tuple)) or not examples:
        raise ValueError("pool must be a non-empty list of examples")
    by_id = {}
    for ex in examples:
        if not isinstance(ex, dict):
            raise ValueError("each example must be a dict")
        eid = ex.get("id")
        fmt = ex.get("format")
        pos = ex.get("supervised_positions")
        if not isinstance(eid, str) or not eid:
            raise ValueError("example id must be a non-empty string")
        if fmt not in FORMATS:
            raise ValueError(f"example {eid!r}: format must be one of {FORMATS}")
        if isinstance(pos, bool) or not isinstance(pos, int) or pos <= 0:
            raise ValueError(
                f"example {eid!r}: supervised_positions must be a positive int")
        if eid in by_id:
            raise ValueError(f"duplicate example id {eid!r}")
        by_id[eid] = (fmt, pos)
    return by_id


def pool_totals(by_id=None, examples=None):
    """Return (total_positions, {format: positions})."""
    if by_id is None:
        by_id = validate_examples(examples)
    per_fmt = {f: 0 for f in FORMATS}
    for fmt, pos in by_id.values():
        per_fmt[fmt] += pos
    return sum(per_fmt.values()), per_fmt


# ---------------------------------------------------------------------------
# Feasibility (analytic screen before any scheduling)
# ---------------------------------------------------------------------------

def check_feasibility(examples, arm):
    """Raise InfeasiblePoolError with all specific violations, else pass.

    - Both arms end at the pool's own mixture, so the pool must be within
      TOLERANCE of the required cumulative 45/45/10.
    - challenger additionally needs each phase's per-format requirement and
      every prefix of phases to be coverable by the pool's positions.
    """
    if arm not in ("control", "challenger"):
        raise ValueError(f"unknown arm {arm!r}")
    by_id = validate_examples(examples)
    total, per_fmt = pool_totals(by_id=by_id)
    violations = []
    for f in FORMATS:
        share = per_fmt[f] / total
        if abs(share - CONTROL_TARGETS[f]) > TOLERANCE + _EPS:
            violations.append(
                f"pool mixture: {f} is {share:.4%} of supervised positions but "
                f"the required cumulative mixture is {CONTROL_TARGETS[f]:.0%} "
                f"(allowed +/-{TOLERANCE:.1%})")
    if arm == "challenger":
        slack = 1.0  # integer positions: allow 1-position rounding slack
        running = {f: 0.0 for f in FORMATS}
        for ph in CHALLENGER_PHASES:
            for f in FORMATS:
                running[f] += ph["targets"][f] * (ph["hi"] - ph["lo"]) * total
                need_phase = ph["targets"][f] * (ph["hi"] - ph["lo"]) * total
                if need_phase > per_fmt[f] + slack:
                    label = "final" if ph["hi"] >= 1.0 else ph["name"]
                    violations.append(
                        f"{label} phase ({ph['lo']:.0%}-{ph['hi']:.0%} of run) "
                        f"requires {need_phase:.0f} {f} positions "
                        f"({ph['targets'][f]:.0%} of the phase) but the pool "
                        f"has only {per_fmt[f]} {f} positions")
                if running[f] > per_fmt[f] + slack:
                    violations.append(
                        f"cumulative requirement through {ph['name']} "
                        f"({ph['hi']:.0%} of run) needs {running[f]:.0f} "
                        f"{f} positions but the pool has only {per_fmt[f]}")
    if violations:
        raise InfeasiblePoolError(
            f"pool is infeasible for the {arm} arm:\n  - "
            + "\n  - ".join(violations))
    return total, per_fmt


# ---------------------------------------------------------------------------
# Scheduling (deterministic cumulative-profile-tracking greedy)
# ---------------------------------------------------------------------------

_JITTER = 2.0  # seeded tie-break scale, in supervised positions


# Cumulative target profile: (t_frac, cumulative share per format). The
# challenger's staged slopes (70/25/5, 45/45/10, 20/65/15 over 20/60/20 of
# the run) integrate to the same 45/45/10 endpoint as the control's flat
# line, so both arms share the endpoint and only the path differs.
_PROFILES = {
    "control": ((0.0, (0.0, 0.0, 0.0)), (1.0, (0.45, 0.45, 0.10))),
    "challenger": ((0.0, (0.0, 0.0, 0.0)), (0.2, (0.14, 0.05, 0.01)),
                   (0.8, (0.41, 0.32, 0.07)), (1.0, (0.45, 0.45, 0.10))),
}


def _profile_value(arm, frac):
    """(cumulative share per format, slope per format) at t_frac of the run."""
    pts = _PROFILES[arm]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if frac <= t1 or (t1, v1) == pts[-1]:
            if t1 > t0:
                w = 0.0 if frac <= t0 else min(1.0, (frac - t0) / (t1 - t0))
            else:
                w = 0.0
            val = tuple(v0[i] + w * (v1[i] - v0[i]) for i in range(3))
            slope = tuple((v1[i] - v0[i]) / (t1 - t0) for i in range(3))
            return val, slope
    raise AssertionError("unreachable")


def schedule_arm(examples, arm, seed):
    """Deterministically order the pool for one arm.

    The scheduler tracks the cumulative target profile C_f(t) (staged for
    the challenger, flat 45/45/10 for the control, corrected so the profile
    ends exactly at the pool's per-format totals). At each step it places
    the example (any format) that minimizes the maximum resulting deviation
    |cum_f - C_f(t)| of any format from the profile, plus a seeded jitter
    (at most _JITTER positions) that breaks near ties. Because a span's
    realized share deviation equals the profile error difference across the
    span endpoints divided by the span width, keeping the profile error
    small everywhere keeps every window/phase within tolerance. Different
    seeds change the order among near-tied candidates without changing the
    multiset. Returns (ordering, realized_stats).
    """
    total, per_fmt = check_feasibility(examples, arm)
    by_id = validate_examples(examples)
    final = tuple(per_fmt[f] / total for f in FORMATS)
    remaining = {f: [] for f in FORMATS}
    for eid, (fmt, pos) in by_id.items():
        remaining[fmt].append((eid, pos))
    for f in FORMATS:
        remaining[f].sort(key=lambda e: (e[1], e[0]))
    rng = random.Random(seed)
    cum = {f: 0.0 for f in FORMATS}
    t_now = 0
    ordering = []
    for _ in range(len(by_id)):
        val, slope = _profile_value(arm, t_now / total)
        corr = tuple((t_now / total) * (final[i] - _PROFILES[arm][-1][1][i])
                     for i in range(3))
        e = {f: cum[f] - (val[i] + corr[i]) * total
             for i, f in enumerate(FORMATS)}
        best = None
        for f in FORMATS:
            if not remaining[f]:
                continue
            grow = 1 - slope[FORMATS.index(f)]
            for eid, size in remaining[f]:
                dev = [abs(e[g] - (0 if g == f else slope[FORMATS.index(g)]) * size)
                       for g in FORMATS]
                dev[FORMATS.index(f)] = abs(e[f] + grow * size)
                score = max(dev) + rng.random() * _JITTER
                key = (score, FORMATS.index(f), eid)
                if best is None or key < best[0]:
                    best = (key, f, eid, size)
        _, fmt, eid, size = best
        remaining[fmt].remove((eid, size))
        cum[fmt] += size
        t_now += size
        ordering.append(eid)
    if t_now != total:
        raise RuntimeError("internal: scheduling lost positions")
    return ordering, {"total_supervised_positions": t_now}


def realized_span_shares(by_id, ordering, spans):
    """Format shares of supervised positions inside each named span.

    spans: iterable of (name, lo_frac, hi_frac). Positions of an example
    straddling a boundary count for each span it touches, so shares are
    measured in supervised positions, not example counts.
    """
    total = sum(pos for _, pos in by_id.values())
    spans = list(spans)
    counts = {name: {f: 0 for f in FORMATS} for name, _, _ in spans}
    start = 0
    for eid in ordering:
        fmt, pos = by_id[eid]
        end = start + pos
        for name, lo, hi in spans:
            ov = max(0, min(end, hi * total) - max(start, lo * total))
            counts[name][fmt] += ov
        start = end
    out = {}
    for name, lo, hi in spans:
        width = (hi - lo) * total
        out[name] = {f: counts[name][f] / width for f in FORMATS}
    return out


def control_spans():
    return [(f"w{int(i*10):02d}-{int((i+1)*10):02d}", i / 10.0, (i + 1) / 10.0)
            for i in range(10)]


def challenger_spans():
    return [(ph["name"], ph["lo"], ph["hi"]) for ph in CHALLENGER_PHASES]


def verify_ordering(examples, ordering, arm):
    """Re-check a produced ordering against its span targets.

    Raises ScheduleToleranceError with the worst offenders otherwise returns
    the realized shares.
    """
    by_id = validate_examples(examples)
    if sorted(ordering) != sorted(by_id):
        raise ScheduleToleranceError(
            "ordering is not a permutation of the pool")
    if arm == "control":
        spans = control_spans()
        targets_for = lambda name: CONTROL_TARGETS  # noqa: E731
    else:
        spans = challenger_spans()
        targets_for = lambda name: next(  # noqa: E731
            ph["targets"] for ph in CHALLENGER_PHASES if ph["name"] == name)
    shares = realized_span_shares(by_id, ordering, spans)
    offenders = []
    for name, _, _ in spans:
        for f in FORMATS:
            dev = shares[name][f] - targets_for(name)[f]
            if abs(dev) > TOLERANCE + _EPS:
                offenders.append(
                    f"{name} {f}: {shares[name][f]:.4f} vs target "
                    f"{targets_for(name)[f]:.2f} (dev {dev:+.4f})")
    if offenders:
        raise ScheduleToleranceError(
            f"{arm} ordering outside +/-{TOLERANCE:.1%}:\n  - "
            + "\n  - ".join(offenders))
    return shares


# ---------------------------------------------------------------------------
# Synthetic pool (frozen example only; no real data)
# ---------------------------------------------------------------------------

def build_synthetic_pool(example_count=4800, seed=20261109,
                         size_min=20, size_max=1500):
    """Deterministic synthetic pool with (near-)exact 45/45/10 shares.

    Sizes are log-uniform in [size_min, size_max] supervised positions
    (varied lengths); per-format totals are adjusted to land on the target
    shares (integer rounding) so both arms are feasible by construction.
    The defaults (4800 examples, seed 20261109, 20..1500 positions) were
    measured to keep every 10% window and every phase within +/-0.5 pp
    (observed worst <= 0.30 pp) for manifest seeds 1, 2, 7 and 8.
    Pure function of its arguments; no real data.
    """
    if example_count < 3:
        raise ValueError("need at least 3 examples")
    if not (1 <= size_min < size_max):
        raise ValueError("need 1 <= size_min < size_max")
    rng = random.Random(f"synthetic-pool-v1|{seed}")
    n_prose = int(round(0.45 * example_count))
    n_persona = int(round(0.10 * example_count))
    n_dialogue = example_count - n_prose - n_persona
    counts = {"prose": n_prose, "dialogue": n_dialogue, "persona": n_persona}
    lo, hi = size_min, size_max
    raw = {f: [math.exp(rng.uniform(math.log(lo), math.log(hi)))
               for _ in range(counts[f])] for f in FORMATS}
    grand = int(round(sum(sum(v) for v in raw.values())))
    targets = {
        "prose": int(round(0.45 * grand)),
        "persona": int(round(0.10 * grand)),
        "dialogue": 0,
    }
    targets["dialogue"] = grand - targets["prose"] - targets["persona"]
    sizes = {}
    for f in FORMATS:
        # Floor/clamp, then fix the residual with +/-1 increments spread in
        # seeded-random order so the format total lands exactly on target.
        scaled = [int(math.floor(s)) for s in raw[f]]
        scaled = [max(lo, min(hi, s)) for s in scaled]
        resid = targets[f] - sum(scaled)
        idxs = list(range(len(scaled)))
        rng.shuffle(idxs)
        i = 0
        while resid != 0:
            j = idxs[i % len(idxs)]
            step = 1 if resid > 0 else -1
            if lo <= scaled[j] + step <= hi:
                scaled[j] += step
                resid -= step
            i += 1
            if i > 100 * len(scaled):
                raise RuntimeError("synthetic pool adjustment failed")
        sizes[f] = scaled
    total = sum(sum(v) for v in sizes.values())
    out = []
    for f in FORMATS:
        for s in sizes[f]:
            out.append({"id": f"syn-{seed}-{len(out)+1:05d}",
                        "format": f, "supervised_positions": s})
    # Sanity: shares land on the targets up to integer rounding (analytic).
    tot, per = pool_totals(examples=out)
    for f in FORMATS:
        if abs(per[f] / tot - CONTROL_TARGETS[f]) > 1e-5:
            raise RuntimeError("synthetic pool construction drifted")
    return out


# ---------------------------------------------------------------------------
# Manifest (canonical bytes, paired seeds)
# ---------------------------------------------------------------------------

def canonical_pool_bytes(examples):
    by_id = validate_examples(examples)
    rows = [{"id": eid, "format": fmt, "supervised_positions": pos}
            for eid, (fmt, pos) in sorted(by_id.items())]
    return json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()


def pool_fingerprint(examples):
    return hashlib.sha256(canonical_pool_bytes(examples)).hexdigest()


def derive_schedule_seed(arm, init_seed):
    h = hashlib.sha256(
        f"{SCHEMA}|arm={arm}|init-seed={init_seed}".encode()).hexdigest()
    return int(h[:16], 16)


def _arm_block(examples, arm, ordering, shares):
    by_id = validate_examples(examples)
    total = sum(pos for _, pos in by_id.values())
    block = {
        "targets": {k: CONTROL_TARGETS[k] for k in FORMATS} if arm == "control"
        else {f"{ph['name']}": ph["targets"] for ph in CHALLENGER_PHASES},
        "ordering": list(ordering),
        "span_shares": {k: {f: round(v, 9) for f, v in s.items()}
                        for k, s in shares.items()},
        "total_supervised_positions": total,
    }
    if arm == "challenger":
        cum = {f: 0 for f in FORMATS}
        t = 0
        marks = {}
        for eid in ordering:
            fmt, pos = by_id[eid]
            t += pos
            cum[fmt] += pos
            for b in (0.2, 0.8):
                if b * 100 not in marks and t >= b * total:
                    marks[b * 100] = {
                        "cumulative_positions": t,
                        "cumulative_share_by_format": {
                            f: round(cum[f] / (b * total), 9) for f in FORMATS},
                    }
        block["cumulative_at_phase_boundaries"] = {
            "after_phase1_20pct": marks.get(20),
            "after_phase2_80pct": marks.get(80),
        }
    return block


def build_manifest(examples, init_seeds=(1, 2)):
    """Build the frozen manifest: both arms, one ordering per seed pair.

    Every ordering is verified against its span targets before being
    recorded (raises on infeasible pools or tolerance drift). Paired seed k
    means arm A and arm B both use init seed k (shared initialization
    metadata) with per-arm derived schedule seeds.
    """
    examples = list(examples)
    by_id = validate_examples(examples)
    total, per_fmt = pool_totals(by_id=by_id)
    for arm in ("control", "challenger"):
        check_feasibility(examples, arm)
    pairs = []
    for k in init_seeds:
        pair = {"pair_index": k, "init_seed": k, "shared_init": True,
                "arms": {}}
        for arm in ("control", "challenger"):
            sched_seed = derive_schedule_seed(arm, k)
            ordering, _ = schedule_arm(examples, arm, sched_seed)
            shares = verify_ordering(examples, ordering, arm)
            pair["arms"][arm] = {
                "schedule_seed": sched_seed,
                **_arm_block(examples, arm, ordering, shares),
            }
        pairs.append(pair)
    manifest = {
        "schema": SCHEMA,
        "evidence_class": "ANALYTIC/HOST (deterministic CPU accounting; "
                          "no GPU, no N64, no training, no inference)",
        "tolerance": TOLERANCE,
        "pool": {
            "example_count": len(by_id),
            "total_supervised_positions": total,
            "positions_by_format": per_fmt,
            "share_by_format": {f: round(per_fmt[f] / total, 9)
                                for f in FORMATS},
            "fingerprint_sha256": pool_fingerprint(examples),
        },
        "multiset": {
            "sorted_ids_sha256": hashlib.sha256(
                json.dumps(sorted(by_id), separators=(",", ":")).encode()
            ).hexdigest(),
            "example_count": len(by_id),
            "total_supervised_positions": total,
        },
        "seed_pairs": pairs,
    }
    body = render_manifest_bytes(manifest)
    manifest["manifest_sha256"] = hashlib.sha256(body).hexdigest()
    return manifest


def render_manifest_bytes(manifest):
    m = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return json.dumps(m, sort_keys=True, separators=(",", ":")).encode()


def manifest_sha256(manifest):
    return hashlib.sha256(render_manifest_bytes(manifest)).hexdigest()


def verify_manifest(manifest, examples):
    """Re-derive every ordering from recorded seeds and re-check all spans.

    Returns True when the manifest is internally consistent and matches the
    pool; raises otherwise.
    """
    if manifest.get("schema") != SCHEMA:
        raise ValueError("not a staged-integrated-schedule-v1 manifest")
    by_id = validate_examples(examples)
    total, per_fmt = pool_totals(by_id=by_id)
    if manifest["pool"]["total_supervised_positions"] != total:
        raise ValueError("manifest pool total mismatch")
    if manifest["pool"]["positions_by_format"] != per_fmt:
        raise ValueError("manifest pool per-format mismatch")
    if manifest["pool"]["fingerprint_sha256"] != pool_fingerprint(examples):
        raise ValueError("manifest pool fingerprint mismatch")
    expected_sha = manifest_sha256(manifest)
    if manifest.get("manifest_sha256") != expected_sha:
        raise ValueError("manifest_sha256 mismatch")
    for pair in manifest["seed_pairs"]:
        for arm in ("control", "challenger"):
            blk = pair["arms"][arm]
            if blk["schedule_seed"] != derive_schedule_seed(arm, pair["init_seed"]):
                raise ValueError("recorded schedule seed does not re-derive")
            ordering, _ = schedule_arm(examples, arm, blk["schedule_seed"])
            if ordering != blk["ordering"]:
                raise ValueError(f"{arm} pair {pair['pair_index']}: "
                                 "recorded ordering is not reproducible")
            verify_ordering(examples, ordering, arm)
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Build a frozen staged-vs-integrated arm manifest.")
    ap.add_argument("--synthetic-count", type=int, default=3200)
    ap.add_argument("--synthetic-seed", type=int, default=20261109)
    ap.add_argument("--pool-json",
                    help="optional real pool JSON list (overrides synthetic)")
    ap.add_argument("--init-seeds", default="1,2",
                    help="comma list of paired init seeds")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.pool_json:
        with open(args.pool_json, "r", encoding="utf-8") as fh:
            examples = json.load(fh)
    else:
        examples = build_synthetic_pool(args.synthetic_count,
                                        args.synthetic_seed)
    seeds = [int(s) for s in args.init_seeds.split(",") if s]
    manifest = build_manifest(examples, seeds)
    verify_manifest(manifest, examples)
    blob = render_manifest_bytes(manifest)
    import pathlib
    pathlib.Path(args.out).write_bytes(blob)
    print(json.dumps({
        "out": args.out,
        "file_sha256": hashlib.sha256(blob).hexdigest(),
        "manifest_sha256": manifest["manifest_sha256"],
        "pool_fingerprint_sha256": manifest["pool"]["fingerprint_sha256"],
        "examples": manifest["pool"]["example_count"],
        "total_supervised_positions":
            manifest["pool"]["total_supervised_positions"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

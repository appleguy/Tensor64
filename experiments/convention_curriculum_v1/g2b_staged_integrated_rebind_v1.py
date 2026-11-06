"""G2-B re-bound staged-vs-integrated schedule builder (deterministic).

Re-binds the SCO-632 two-arm ordering scheduler (staged_integrated_schedule_v1)
to the G2-B plan (SCO-864 reroute; g2b_sft_design/PREREG.md), for the
staged-vs-blended student comparison.  This module is planning/analytic only:
it emits a byte-stable schedule manifest and a dry-run receipt.  It launches
nothing, touches no corpus, and performs no GPU work.

Reference design (SCO-864 reroute, G2-B mix/exposure plan)
----------------------------------------------------------
Formats are ("general", "chat").

Control arm (staged):
    stable [0, 0.85]      general 95% / chat 5%
    decay  [0.85, 1.00]   general 77.5% / chat 22.5%

Challenger arm (blended / phase-integrated):
    phase1 [0, 0.425]     general 97.5% / chat 2.5%
    phase2 [0.425, 0.85]  general 92.5% / chat 7.5%
    decay  [0.85, 1.00]   general 77.5% / chat 22.5%  (identical to control)

The decay segment is intentionally identical between arms; only the stable
path ordering differs.  Both cumulative profiles integrate exactly to the
G2-B endpoint (general 0.92375 / chat 0.07625) and meet exactly at the
0.85 stable/decay boundary (0.8075 / 0.0425).  0.425 is the midpoint of the
stable path, which is what makes the challenger a true phase-integrated
variant rather than a different endpoint.

Placement mechanism (ported from staged_integrated_schedule_v1, 2-format form)
--------------------------------------------------------------------------------
At each step the scheduler places the remaining example whose post-placement
maximum deviation |cumulative_f - profile_f(t)| (any format) from the
cumulative target profile is smallest, plus a seeded jitter (at most 1% of
the mean example size, in position units) that breaks near ties.  Keeping the
profile error small everywhere bounds every span's realized share deviation
by the profile-error swing across the span endpoints, which is what keeps
every phase/segment within +/-0.5 pp on the bounded synthetic pool (worst
observed span deviation on the default pool and seeds: see tests).  Different
seeds change the order among near-tied candidates without changing the
multiset.  Whole examples are placed (no splitting); every arm block is a
permutation of the pool.

Boundary semantics: 0.85 is expressed in *supervised-position* fractions.
Because every update in the G2-B plan is fully supervised (no unsupervised
padding within a scheduled position), the supervised-position fraction equals
the update fraction exactly.  The realized optimizer-step offset still
depends on the per-update supervised fraction, which is unknown until the
T-26/T-39/T-40 phase manifests freeze; the schedule therefore carries
supervised-position fractions, not step indices.

Milestone (PREREG line 26): track distinct accepted supervised labels
(assistant/EOS tokens in chat examples).  The 5,000,000-distinct milestone
saves at the first optimizer boundary (multiple of `stride` supervised
positions) where >= milestone distinct labels have actually been consumed;
overshoot (distinct_at_save - milestone) and total chat exposures up to the
save are reported separately.  Distinct labels are deduplicated globally
across all accepted chat examples in the arm's acceptance order.  This
module models the milestone analytically from the scheduled acceptance order.

Feasibility (PREREG line 28): general has a 4-epoch cap and chat Q&A pairs
have <= 4 total exposures across stable/decay/SFT within one run.  The
schedule feasibility checks verify:
  * endpoint mix is within +/-0.5 pp of the pool's actual endpoint mix
    (the effective gate; per-span chat coverage always holds because the
    stable chat fraction 0.0425 < endpoint 0.07625 - tolerance);
  * a distinct-label upper bound (sum of per-chat-example unique label
    counts, deduplicated where explicit label sets are given) can reach
    the milestone before the run ends.
build_manifest raises ValueError naming the failing check for infeasible
pools instead of silently drifting.

Example labels: chat examples may carry either an explicit `labels` list
(exact-set semantics, deduplicated globally) or a `unique_label_count`
int (disjoint-range fast path; the counts are assumed to cover disjoint
label ranges).  The two fields are mutually exclusive.  General examples
carry no labels: next-token positions in general text do not count toward
the 5M distinct-label milestone (only supervised assistant/EOS chat tokens
do, per PREREG line 26).

Synthetic pool: 4000 log-uniform examples bounded to [100k, 400k] positions
(the bound keeps one example small relative to the narrowest span, the 15%
decay, so the minimax profile error cannot push a span outside tolerance),
scaled to sum exactly to 1e9 positions; formats are assigned by draining
general/chat position budgets (floor/residual) so the pool's actual mix
equals the G2-B endpoint exactly.  Chat examples carry unique_label_count in
24..64 to match PREREG answer lengths.

Dry-run: `python -m ...g2b_staged_integrated_rebind_v1 --dry-run` builds the
synthetic pool, generates both arm manifests with a scaled reachable
milestone (min(requested, distinct-label upper bound)), and writes an
ANALYTIC/HOST receipt with `nothing_launched: true`.  The production
milestone default remains 5,000,000; the dry-run scales it down to a value
the synthetic pool can actually reach.

Unclean label: every artifact this module emits is UNCLEAN.  No lockbox
role is trained or scored by anything in this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Any

SCHEMA = "g2b-staged-integrated-rebind-v1"
FORMATS = ("general", "chat")

# Reference mix points (general, chat)
STABLE_END = (0.8075, 0.0425)  # cumulative positions consumed by 0.85 (sums to 0.85)
ENDPOINT = (0.92375, 0.07625)  # full-run mix (sums to 1.0)
BOUNDARY = 0.85

CONTROL_STABLE = (0.95, 0.05)
CONTROL_DECAY = (0.775, 0.225)
CHALLENGER_PHASE1 = (0.975, 0.025)
CHALLENGER_PHASE2 = (0.925, 0.075)
CHALLENGER_DECAY = CONTROL_DECAY  # identical decay by design
CHALLENGER_MID = 0.425

SPAN_TOL = 0.005  # +/-0.5 pp span-level tolerance

DEFAULT_MILESTONE = 5_000_000
DEFAULT_STRIDE = 131_072  # G2-B positions per optimizer update (slots/update)

_JITTER_FRACTION = 0.01  # seeded tie-break scale, 1% of mean example size


@dataclass(frozen=True)
class ProfilePoint:
    fraction: float
    shares: tuple[float, float]


@dataclass(frozen=True)
class ArmProfile:
    name: str
    points: tuple[ProfilePoint, ...]
    stable_end: tuple[float, float]

    def cumulative(self, fraction: float) -> tuple[float, float]:
        """Cumulative (general, chat) positions consumed up to `fraction`."""
        if not 0.0 <= fraction <= 1.0:
            raise ValueError(f"fraction out of range: {fraction}")
        total_g = 0.0
        total_c = 0.0
        prev = 0.0
        for p in self.points:
            lo, hi = prev, p.fraction
            if fraction <= lo:
                break
            hi_eff = min(hi, fraction)
            seg_len = hi_eff - lo
            total_g += p.shares[0] * seg_len
            total_c += p.shares[1] * seg_len
            prev = hi
        return (total_g, total_c)

    def integrated_endpoint(self) -> tuple[float, float]:
        return self.cumulative(1.0)

    def slope(self, fraction: float) -> tuple[float, float]:
        """Instantaneous (general, chat) shares in the segment at `fraction`."""
        for p in self.points:
            if fraction < p.fraction:
                return p.shares
        return self.points[-1].shares


def _check_shares(shares: tuple[float, float]) -> None:
    if abs(sum(shares) - 1.0) > 1e-9:
        raise ValueError(f"shares must sum to 1: {shares}")
    if any(s < 0.0 for s in shares):
        raise ValueError(f"shares must be nonnegative: {shares}")


# ENDPOINT is a full mix (sums to 1); STABLE_END is a cumulative position
# total consumed by the 0.85 boundary, so it intentionally sums to 0.85.
_check_shares(ENDPOINT)
_check_shares(CONTROL_STABLE)
_check_shares(CONTROL_DECAY)
_check_shares(CHALLENGER_PHASE1)
_check_shares(CHALLENGER_PHASE2)


def control_profile() -> ArmProfile:
    pts = (
        ProfilePoint(BOUNDARY, CONTROL_STABLE),
        ProfilePoint(1.0, CONTROL_DECAY),
    )
    return ArmProfile("control_staged", pts, STABLE_END)


def challenger_profile() -> ArmProfile:
    pts = (
        ProfilePoint(CHALLENGER_MID, CHALLENGER_PHASE1),
        ProfilePoint(BOUNDARY, CHALLENGER_PHASE2),
        ProfilePoint(1.0, CHALLENGER_DECAY),
    )
    return ArmProfile("challenger_blended", pts, STABLE_END)


def profile_integrated_endpoint(profile: ArmProfile) -> tuple[float, float]:
    return profile.integrated_endpoint()


@dataclass
class Example:
    idx: int
    format: str
    positions: int
    labels: frozenset[str] | None = None
    unique_label_count: int | None = None


def validate_example(ex: Example) -> None:
    if ex.format not in FORMATS:
        raise ValueError(f"unknown format: {ex.format!r}")
    if ex.positions <= 0:
        raise ValueError(f"example {ex.idx}: positions must be positive")
    if ex.labels is not None and ex.unique_label_count is not None:
        raise ValueError(
            f"example {ex.idx}: labels and unique_label_count are mutually exclusive"
        )
    if ex.unique_label_count is not None and ex.unique_label_count < 0:
        raise ValueError(f"example {ex.idx}: unique_label_count must be >= 0")
    if ex.format == "general" and (ex.labels is not None or ex.unique_label_count is not None):
        raise ValueError(f"example {ex.idx}: general examples carry no labels")


def pool_actual_mix(examples: list[Example]) -> tuple[float, float]:
    if not examples:
        raise ValueError("pool is empty")
    total = sum(e.positions for e in examples)
    if total == 0:
        raise ValueError("pool has no positions")
    g = sum(e.positions for e in examples if e.format == "general")
    c = total - g
    return (g / total, c / total)


def distinct_label_upper_bound(examples: list[Example]) -> int:
    seen: set[str] = set()
    total = 0
    for e in examples:
        if e.labels is not None:
            new = len(e.labels - seen)
            seen |= e.labels
            total += new
        elif e.unique_label_count is not None:
            # disjoint-range fast path: all counts add
            total += e.unique_label_count
    return total


def check_feasibility(
    examples: list[Example],
    milestone: int,
    stride: int,
) -> dict[str, Any]:
    actual = pool_actual_mix(examples)
    endpoint_ok = (
        abs(actual[0] - ENDPOINT[0]) <= SPAN_TOL
        and abs(actual[1] - ENDPOINT[1]) <= SPAN_TOL
    )
    label_bound = distinct_label_upper_bound(examples)
    feasible = endpoint_ok and label_bound >= milestone
    return {
        "actual_mix": {"general": actual[0], "chat": actual[1]},
        "endpoint_target": {"general": ENDPOINT[0], "chat": ENDPOINT[1]},
        "endpoint_within_tolerance": endpoint_ok,
        "distinct_label_upper_bound": label_bound,
        "milestone": milestone,
        "milestone_reachable": label_bound >= milestone,
        "feasible": feasible,
    }


def feasibility_problems(feas: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if not feas["endpoint_within_tolerance"]:
        problems.append(
            "endpoint mix "
            + json.dumps(feas["actual_mix"])
            + f" not within {SPAN_TOL * 100:.1f} pp of target "
            + json.dumps(feas["endpoint_target"])
        )
    if not feas["milestone_reachable"]:
        problems.append(
            f"distinct-label upper bound {feas['distinct_label_upper_bound']} "
            f"cannot reach milestone {feas['milestone']}"
        )
    return problems


# ---------------------------------------------------------------------------
# Schedule generation (minimax cumulative-profile placement, from v1)
# ---------------------------------------------------------------------------


@dataclass
class ScheduleEntry:
    seq: int
    example_idx: int
    format: str
    positions: int
    arm: str
    seed: int
    running_general: float = 0.0
    running_chat: float = 0.0
    accepted_labels: int = 0
    distinct_labels_running: int = 0


def _arm_block(
    profile: ArmProfile,
    examples: list[Example],
    seed: int,
    arm: str,
    total_positions: int,
) -> list[ScheduleEntry]:
    """Minimax cumulative-profile placement (2-format form of v1).

    At each step place the remaining example whose post-placement maximum
    |cumulative_f - profile_f(t)| deviation is smallest, plus a seeded
    jitter (<= _JITTER_FRACTION of the mean example size) that breaks near
    ties.  Because the pool's actual endpoint mix equals the profile
    endpoint (enforced by feasibility), the running totals land on the
    endpoint exactly when the pool is exhausted.
    """
    n = len(examples)
    rng = random.Random(f"{seed}:{arm}")
    sizes = [e.positions for e in examples]
    is_general = [e.format == "general" for e in examples]
    jitter_scale = _JITTER_FRACTION * (sum(sizes) / n)
    rem = [True] * n
    left = n
    cum_g = 0.0
    cum_c = 0.0
    t_now = 0
    entries: list[ScheduleEntry] = []
    seen_labels: set[str] = set()
    distinct_running = 0
    seq = 0
    while left:
        frac = t_now / total_positions
        target_g, target_c = profile.cumulative(frac)
        e_g = cum_g - target_g * total_positions
        e_c = cum_c - target_c * total_positions
        sg, sc = profile.slope(frac)
        best_key: tuple[float, int] | None = None
        best_i = -1
        for i in range(n):
            if not rem[i]:
                continue
            s = sizes[i]
            if is_general[i]:
                dev = max(abs(e_g + (1.0 - sg) * s), abs(e_c - sc * s))
            else:
                dev = max(abs(e_c + (1.0 - sc) * s), abs(e_g - sg * s))
            score = dev + rng.random() * jitter_scale
            key = (score, i)
            if best_key is None or key < best_key:
                best_key = key
                best_i = i
        ex = examples[best_i]
        rem[best_i] = False
        left -= 1
        s = sizes[best_i]
        t_now += s
        if is_general[best_i]:
            cum_g += s
        else:
            cum_c += s
        n_new = 0
        if ex.labels is not None:
            n_new = len(ex.labels - seen_labels)
            seen_labels |= ex.labels
        elif ex.unique_label_count is not None:
            # disjoint-range fast path: every acceptance adds the full count
            n_new = ex.unique_label_count
        distinct_running += n_new
        seq += 1
        entries.append(
            ScheduleEntry(
                seq=seq,
                example_idx=ex.idx,
                format=ex.format,
                positions=s,
                arm=arm,
                seed=seed,
                running_general=cum_g / total_positions,
                running_chat=cum_c / total_positions,
                accepted_labels=n_new,
                distinct_labels_running=distinct_running,
            )
        )
    if t_now != total_positions:
        raise RuntimeError("internal: scheduling lost positions")
    return entries


def arm_span_targets(arm_name: str) -> tuple[tuple[str, float, float, tuple[float, float]], ...]:
    """(name, lo, hi, (general, chat) target shares) segments for an arm."""
    if arm_name == "control":
        return (
            ("stable", 0.0, BOUNDARY, CONTROL_STABLE),
            ("decay", BOUNDARY, 1.0, CONTROL_DECAY),
        )
    if arm_name == "challenger":
        return (
            ("phase1", 0.0, CHALLENGER_MID, CHALLENGER_PHASE1),
            ("phase2", CHALLENGER_MID, BOUNDARY, CHALLENGER_PHASE2),
            ("decay", BOUNDARY, 1.0, CHALLENGER_DECAY),
        )
    raise ValueError(f"unknown arm {arm_name!r}")


def realized_span_shares(
    entries: list[dict[str, Any]],
    total: int,
    spans: tuple[tuple[str, float, float], ...],
) -> dict[str, dict[str, float]]:
    """Format shares of positions inside each (name, lo, hi) span.

    Entries straddling a boundary count for each span they touch, so shares
    are measured in positions, not entry counts (mirrors v1)."""
    counts = {name: [0, 0] for name, _, _ in spans}
    start = 0
    for e in entries:
        end = start + e["positions"]
        for name, lo, hi in spans:
            ov = max(0, min(end, int(round(hi * total))) - max(start, int(round(lo * total))))
            if ov:
                counts[name][0 if e["format"] == "general" else 1] += ov
        start = end
    return {
        name: {
            "general": counts[name][0] / (int(round(hi * total)) - int(round(lo * total))),
            "chat": counts[name][1] / (int(round(hi * total)) - int(round(lo * total))),
        }
        for name, lo, hi in spans
    }


def milestone_state(
    entries: list[ScheduleEntry],
    milestone: int,
    stride: int,
) -> dict[str, Any]:
    """First optimizer boundary (multiple of stride positions) at which the
    running distinct-label count reaches `milestone`.  Reports the save
    boundary, the distinct count and overshoot at save, cumulative positions
    at the crossing, and total chat label exposures accepted up to the save
    (duplicates counted, since exposures include repeats)."""
    out: dict[str, Any] = {
        "milestone": milestone,
        "reached": False,
        "save_boundary": None,
        "cumulative_positions_at_crossing": None,
        "distinct_at_save": None,
        "overshoot": None,
        "total_chat_exposures_at_save": None,
    }
    cum_pos = 0
    cum_exp = 0
    for e in entries:
        cum_pos += e.positions
        cum_exp += e.accepted_labels
        if not out["reached"] and e.distinct_labels_running >= milestone:
            out.update(
                reached=True,
                save_boundary=math.ceil(cum_pos / stride) * stride if stride else None,
                cumulative_positions_at_crossing=cum_pos,
                distinct_at_save=e.distinct_labels_running,
                overshoot=e.distinct_labels_running - milestone,
                total_chat_exposures_at_save=cum_exp,
            )
    return out


def build_manifest(
    examples: list[Example],
    seeds: tuple[int, int] = (1996, 1997),
    milestone: int = DEFAULT_MILESTONE,
    stride: int = DEFAULT_STRIDE,
) -> dict[str, Any]:
    for ex in examples:
        validate_example(ex)
    feasibility = check_feasibility(examples, milestone, stride)
    problems = feasibility_problems(feasibility)
    if problems:
        raise ValueError("infeasible pool: " + "; ".join(problems))
    total_positions = sum(e.positions for e in examples)
    arms = {
        "control": control_profile(),
        "challenger": challenger_profile(),
    }
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "formats": list(FORMATS),
        "endpoint": {"general": ENDPOINT[0], "chat": ENDPOINT[1]},
        "stable_end": {"general": STABLE_END[0], "chat": STABLE_END[1]},
        "boundary": BOUNDARY,
        "span_tolerance_pp": SPAN_TOL * 100,
        "milestone": milestone,
        "stride": stride,
        "total_positions": total_positions,
        "feasibility": feasibility,
        "arms": {},
    }
    for arm_name, prof in arms.items():
        spans = arm_span_targets(arm_name)
        for seed in seeds:
            key = f"{arm_name}:seed{seed}"
            ents = _arm_block(prof, examples, seed, arm_name, total_positions)
            ms = milestone_state(ents, milestone, stride)
            entry_dicts = [
                {
                    "seq": e.seq,
                    "example_idx": e.example_idx,
                    "format": e.format,
                    "positions": e.positions,
                    "running_general": e.running_general,
                    "running_chat": e.running_chat,
                    "accepted_labels": e.accepted_labels,
                    "distinct_labels_running": e.distinct_labels_running,
                }
                for e in ents
            ]
            shares = realized_span_shares(
                entry_dicts, total_positions,
                tuple((nm, lo, hi) for nm, lo, hi, _ in spans),
            )
            manifest["arms"][key] = {
                "entries": entry_dicts,
                "span_shares": {
                    nm: {"general": round(v["general"], 9), "chat": round(v["chat"], 9)}
                    for nm, v in shares.items()
                },
                "milestone": ms,
                "final_running": {
                    "general": ents[-1].running_general if ents else 0.0,
                    "chat": ents[-1].running_chat if ents else 0.0,
                },
            }
    return manifest


def manifest_bytes(manifest: dict[str, Any]) -> bytes:
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


def manifest_sha256(manifest: dict[str, Any]) -> str:
    return hashlib.sha256(manifest_bytes(manifest)).hexdigest()


def verify_manifest(manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if manifest.get("schema") != SCHEMA:
        errors.append("schema mismatch")
    for key, block in manifest.get("arms", {}).items():
        entries = block.get("entries", [])
        rg = 0.0
        rc = 0.0
        total = 0
        for e in entries:
            share = e["positions"] / manifest["total_positions"]
            if e["format"] == "general":
                rg += share
            else:
                rc += share
            total += e["positions"]
        if abs(rg + rc - 1.0) > 1e-6:
            errors.append(f"{key}: running totals do not reach 1.0 ({rg}+{rc})")
        if total != manifest["total_positions"]:
            errors.append(f"{key}: position total {total} != {manifest['total_positions']}")
        # span fidelity: recompute realized shares and check the arm targets
        arm_name = key.split(":")[0]
        try:
            spans = arm_span_targets(arm_name)
        except ValueError as exc:
            errors.append(f"{key}: {exc}")
            continue
        shares = realized_span_shares(
            entries, manifest["total_positions"],
            tuple((nm, lo, hi) for nm, lo, hi, _ in spans),
        )
        for nm, _, _, target in spans:
            for f in FORMATS:
                dev = shares[nm][f] - target[FORMATS.index(f)]
                if abs(dev) > SPAN_TOL + 1e-9:
                    errors.append(
                        f"{key} {nm} {f}: {shares[nm][f]:.5f} vs target "
                        f"{target[FORMATS.index(f)]:.4f} (dev {dev:+.5f})"
                    )
        ms = block.get("milestone", {})
        if ms.get("reached") and ms.get("save_boundary") is not None:
            if ms["save_boundary"] % manifest["stride"] != 0:
                errors.append(f"{key}: save boundary not on stride")
            if ms.get("overshoot", 0) < 0:
                errors.append(f"{key}: negative overshoot")
    return errors


# ---------------------------------------------------------------------------
# Synthetic pool (deterministic)
# ---------------------------------------------------------------------------

_POOL_BASE_POSITIONS = 1_000_000_000
_POOL_SIZE_MIN = 100_000
_POOL_SIZE_MAX = 400_000


def build_synthetic_pool_g2b(
    n_examples: int = 4000,
    seed: int = 20261106,
) -> list[Example]:
    """Deterministic synthetic pool whose actual mix equals ENDPOINT exactly.

    Log-uniform example sizes in [100k, 400k] positions (bounded so one
    example is small relative to the narrowest span, the 15% decay), scaled
    to sum exactly to 1e9 positions; formats assigned by draining
    general/chat position budgets (floor/residual) so the pool's actual mix
    matches the G2-B endpoint exactly.  Chat examples carry
    unique_label_count in 24..64 to match PREREG answer lengths.
    """
    if n_examples < 3:
        raise ValueError("need at least 3 examples")
    rng = random.Random(seed)
    g_total = int(_POOL_BASE_POSITIONS * ENDPOINT[0])
    c_total = _POOL_BASE_POSITIONS - g_total
    lo, hi = _POOL_SIZE_MIN, _POOL_SIZE_MAX
    raw = [math.exp(rng.uniform(math.log(lo), math.log(hi))) for _ in range(n_examples)]
    rsum = sum(raw)
    sizes = [int(math.floor(s * _POOL_BASE_POSITIONS / rsum)) for s in raw]
    diff = _POOL_BASE_POSITIONS - sum(sizes)
    idxs = list(range(n_examples))
    rng.shuffle(idxs)
    i = 0
    while diff != 0:
        j = idxs[i % n_examples]
        step = 1 if diff > 0 else -1
        sizes[j] += step
        diff -= step
        i += 1
        if i > 100 * n_examples:
            raise RuntimeError("synthetic pool adjustment failed")
    g_remaining = g_total
    c_remaining = c_total
    examples: list[Example] = []
    for i, size in enumerate(sizes):
        if g_remaining >= size:
            fmt = "general"
            g_remaining -= size
        elif c_remaining >= size:
            fmt = "chat"
            c_remaining -= size
        elif g_remaining >= c_remaining:
            fmt = "general"
            size = g_remaining
            g_remaining = 0
        else:
            fmt = "chat"
            size = c_remaining
            c_remaining = 0
        if size <= 0:
            continue
        ex = Example(idx=i, format=fmt, positions=size)
        if fmt == "chat":
            ex.unique_label_count = rng.randint(24, 64)
        examples.append(ex)
    # Drain any residual budget with explicit tail examples so the mix is
    # exact (clamping above can leave positions unassigned).
    tail_idx = n_examples
    if g_remaining > 0:
        examples.append(Example(idx=tail_idx, format="general", positions=g_remaining))
        tail_idx += 1
    if c_remaining > 0:
        ex = Example(idx=tail_idx, format="chat", positions=c_remaining)
        ex.unique_label_count = rng.randint(24, 64)
        examples.append(ex)
    actual = pool_actual_mix(examples)
    if abs(actual[0] - ENDPOINT[0]) > 1e-9 or abs(actual[1] - ENDPOINT[1]) > 1e-9:
        raise AssertionError(f"synthetic pool shares off: {actual}")
    return examples


# ---------------------------------------------------------------------------
# Dry-run receipt
# ---------------------------------------------------------------------------


def dry_run_receipt(
    manifest: dict[str, Any],
    milestone_override: int,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA + "-receipt",
        "date": "2026-11-06",
        "kind": "ANALYTIC/HOST",
        "clean": False,
        "label": "UNCLEAN",
        "nothing_launched": True,
        "milestone_default": DEFAULT_MILESTONE,
        "milestone_used": milestone_override,
        "stride": manifest["stride"],
        "total_positions": manifest["total_positions"],
        "feasibility": manifest["feasibility"],
        "arms_summary": {
            k: {
                "n_entries": len(v["entries"]),
                "span_shares": v["span_shares"],
                "milestone": v["milestone"],
                "final_running": v["final_running"],
            }
            for k, v in manifest["arms"].items()
        },
        "manifest_sha256": manifest_sha256(manifest),
        "notes": [
            "dry-run only; no GPU, no corpus, no launch",
            "milestone scaled to reachable value for synthetic pool",
            "production milestone remains 5,000,000",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="G2-B staged-vs-integrated rebind builder")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--milestone", type=int, default=DEFAULT_MILESTONE)
    ap.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args(argv)
    if args.dry_run:
        examples = build_synthetic_pool_g2b()
        bound = distinct_label_upper_bound(examples)
        scaled = min(args.milestone, bound)
        manifest = build_manifest(examples, milestone=scaled, stride=args.stride)
        receipt = dry_run_receipt(manifest, scaled)
        blob = json.dumps({"manifest": manifest, "receipt": receipt}, sort_keys=True, indent=1)
        if args.out:
            with open(args.out, "w") as f:
                f.write(blob + "\n")
            print(f"wrote {args.out}")
        else:
            print(blob)
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

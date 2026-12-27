"""Opt-in Tick costing for selective native FP32 activation head rescoring."""

import argparse
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean

from .projection_tick import TICK_HZ
from .q8_head_band import BLOCK, COLUMNS, LANES, ROWS
from .q8_head_reduce import Reducer, compare

VOCAB = 32_000
BANDS = VOCAB // ROWS
BLOCKS = COLUMNS // BLOCK
GROUP_CODES = COLUMNS * LANES
GROUP_SCALES = BLOCKS * LANES * 2
SECTOR = 512
THRESHOLDS = (0.05, 0.1, 0.25, 0.5)


def _sd_extents(groups, group_bytes):
    """Dense sector-aligned plane, with consecutive sectors coalesced."""
    sectors = sorted({
        sector
        for group in groups
        for sector in range(group * group_bytes // SECTOR,
                            ceil((group + 1) * group_bytes / SECTOR))
    })
    runs = sum(index == 0 or sector != sectors[index - 1] + 1
               for index, sector in enumerate(sectors))
    return len(sectors), runs


def _head_schedule(band_count, pi, prep, k):
    # Same band-local winner budget as .6 for k=1. A sorted top-k list can
    # reject at its last slot or compare and insert through the whole list.
    # These are explicit instruction-budget scenarios, without a linked kernel.
    local = (635, 635 + ceil(6 * ROWS * (k - 1) / 2))
    merge = (ceil(BANDS * k * 10 / 2), ceil(BANDS * k * (10 + 6 * (k - 1)) / 2))
    resident = tuple(base - 635 + cost for base, cost in zip(band_count, local))
    return {
        "band_selection_count": local,
        "merge_count": merge,
        "serial_count": tuple(prep + BANDS * (pi + c) + m
                              for c, m in zip(resident, merge)),
        "ideal_overlap_count": tuple(prep + pi + c + (BANDS - 1) * max(pi, c) + m
                                     for c, m in zip(resident, merge)),
    }


def _tail(ids, embedding_pi, placement, threshold):
    groups = sorted({token // LANES for token in ids})
    rows = len(ids)
    weights_sd, weights_reads = _sd_extents(groups, GROUP_CODES)
    scales_sd, scales_reads = _sd_extents(groups, GROUP_SCALES)
    # Fused gather: one strided signed byte per term and one half per block.
    gather = (ceil(rows * (COLUMNS + BLOCKS) / 2),
              ceil(rows * (2 * COLUMNS + 3 * BLOCKS) / 2))
    # Native dot: four FP32 lanes per block, then three horizontal adds,
    # one scale multiply and one block-to-total add. Separate rounding.
    mul = rows * (COLUMNS + BLOCKS)
    add = rows * (COLUMNS + 4 * BLOCKS)
    cvt = rows * COLUMNS
    issue = (ceil(rows * (5 * COLUMNS + 8 * BLOCKS) / 2),
             ceil(rows * (8 * COLUMNS + 16 * BLOCKS) / 2))
    occupancy = (4 * mul + 2 * add + 4 * cvt) // 2
    dot = (issue[0], issue[1] + occupancy + ceil(cvt / 2))
    winner = ceil(10 * max(0, rows - 1) / 2)
    pi = 0 if placement == "retained" else embedding_pi * len(groups)
    return {
        "rescored_rows": rows,
        "groups": groups,
        "group_payload_bytes": len(groups) * (GROUP_CODES + GROUP_SCALES),
        "pi_requests": 0 if placement == "retained" else 2 * len(groups),
        "pi_count": pi,
        "sd_sectors": weights_sd + scales_sd if placement == "sd" else 0,
        "sd_requests": weights_reads + scales_reads if placement == "sd" else 0,
        "sd_wall_count": None if placement == "sd" and groups else 0,
        "gather_count": gather,
        "native_dot_ops": {"mul_s": mul, "add_s": add, "cvt_s_w": cvt},
        "native_dot_count": dot,
        "new_winner_count": winner,
        "threshold_count": threshold,
        "known_tail_count": tuple(pi + g + d + winner + t
                                  for g, d, t in zip(gather, dot, threshold)),
    }


def estimate(steps, *, gap_threshold=0.1, placement="cart", rsp_cycles=(517, 517)):
    """Cost ranked Q8 top four IDs and the absolute top1–top2 gap per step.

    Cart and SD stage grouped fallback reads after selection. Retained means
    the selected groups are already in RDRAM; initial residency is external.
    """
    if placement not in ("cart", "sd", "retained"):
        raise ValueError("expected cart, sd, or retained placement")
    if not isfinite(gap_threshold) or gap_threshold < 0:
        raise ValueError("expected finite nonnegative gap threshold")
    base = compare(Reducer(2, 52608), rsp_cycles, bands=BANDS,
                   activation_quantize=22272, activation_writeback=198,
                   winner_count=635, adjacent_cvt_s_w=0)
    band_count = base["scenarios"]["blocking_fpu_with_cvt_interlock"]["resident_band_count"]
    prep = base["vector_quantize_count"] + base["vector_writeback_count"]
    schedules = {k: _head_schedule(band_count, base["pi_count_per_band"], prep, k)
                 for k in (1, 2, 4)}
    policies = {"top2": [], "top4": [], "gap_top2": []}
    baseline_matches = []
    for step in steps:
        ids, gap = tuple(step["ids"]), step["gap"]
        if (len(ids) != 4 or any(type(token) is not int or not 0 <= token < VOCAB for token in ids)
                or len(set(ids)) != 4 or not isfinite(gap) or gap < 0):
            raise ValueError("expected four distinct in-vocabulary ranked IDs and a valid gap")
        native = step.get("native_id")
        if native is not None and (type(native) is not int or not 0 <= native < VOCAB):
            raise ValueError("expected an in-vocabulary native ID")
        if native is not None:
            baseline_matches.append(ids[0] == native)
        rescored2, rescored4 = step.get("rescore2_id"), step.get("rescore4_id")
        for winner, shortlist in ((rescored2, ids[:2]), (rescored4, ids)):
            if winner is not None and (type(winner) is not int or winner not in shortlist):
                raise ValueError("rescored winner must belong to its ranked shortlist")
        trigger = gap <= gap_threshold
        for name, kept, chosen, threshold in (
            ("top2", ids[:2], rescored2, (0, 0)),
            ("top4", ids, rescored4, (0, 0)),
            ("gap_top2", ids[:2] if trigger else (), rescored2 if trigger else ids[0], (2, 3)),
        ):
            tail = _tail(kept, base["embedding_pi_count"], placement, threshold)
            tail.update(
                name=step.get("name"), step=step.get("step"), selected_id=chosen,
                baseline_match=None if native is None else ids[0] == native,
                selected_match=None if native is None or chosen is None else chosen == native,
                native_id_covered=None if native is None else native in (kept or ids[:1]),
            )
            policies[name].append(tail)
    baseline = schedules[1]
    arms = {}
    for name, records in policies.items():
        schedule = schedules[4 if name == "top4" else 2]
        average = tuple(mean(row["known_tail_count"][index] for row in records) if records else 0
                        for index in range(2))
        coverage = [row["native_id_covered"] for row in records if row["native_id_covered"] is not None]
        paired = [row for row in records if row["selected_match"] is not None]
        arms[name] = {
            **schedule,
            "matched_winners": sum(row["selected_match"] for row in paired),
            "winner_labeled": len(paired),
            "fixes": sum(not row["baseline_match"] and row["selected_match"] for row in paired),
            "regressions": sum(row["baseline_match"] and not row["selected_match"] for row in paired),
            "triggered": sum(bool(row["rescored_rows"]) for row in records),
            "native_covered": sum(coverage),
            "native_labeled": len(coverage),
            "known_tail_mean_count": average,
            "mean_group_payload_bytes": mean(row["group_payload_bytes"] for row in records) if records else 0,
            "max_group_payload_bytes": max((row["group_payload_bytes"] for row in records), default=0),
            "total_pi_requests": sum(row["pi_requests"] for row in records),
            "total_sd_sectors": sum(row["sd_sectors"] for row in records),
            "total_sd_requests": sum(row["sd_requests"] for row in records),
            "serial_increment_mean_count": tuple(c - b + t for c, b, t in zip(
                schedule["serial_count"], baseline["serial_count"], average)),
            "overlap_increment_mean_count": tuple(c - b + t for c, b, t in zip(
                schedule["ideal_overlap_count"], baseline["ideal_overlap_count"], average)),
            "steps": records,
        }
    return {
        "evidence": "SIM-UNVALIDATED", "count_hz": TICK_HZ, "placement": placement,
        "gap_threshold": gap_threshold, "vector_prep_count": prep,
        "scan_pi_bytes": base["total_head_pi_bytes"],
        "baseline": {**baseline, "matched_winners": sum(baseline_matches),
                     "winner_labeled": len(baseline_matches)},
        "arms": arms,
        "unpriced": base["unpriced"] + ["selection/linking stalls and runtime wrapper",
                                      "short PI calibration, cold cache and residency",
                                      "SD service and overlap for SD placement"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", type=Path)
    parser.add_argument("--gap", type=float, nargs="+", default=THRESHOLDS)
    parser.add_argument("--placement", choices=("cart", "retained", "sd"), default="cart")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    steps = json.loads(args.steps.read_text())
    result = [estimate(steps, gap_threshold=gap, placement=args.placement) for gap in args.gap]
    if not args.details:
        for scenario in result:
            for arm in scenario["arms"].values():
                del arm["steps"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

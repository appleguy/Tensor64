"""Compare linked CPU reducers with the same serial Q8 RSP band."""

import argparse
import json
from dataclasses import dataclass
from math import ceil

from .projection_tick import PI_MB_S, PI_SETUP_US, TICK_HZ
from .q8_head_band import (
    BLOCK, CALLS, COLUMNS, LANES, PI_LIMIT, ROWS, TARGET_TICKS, WEIGHT_BYTES,
    linked_cpu_issue_floors, predict,
)

CONTRIBUTIONS = ROWS * COLUMNS // BLOCK


@dataclass(frozen=True)
class Reducer:
    """Executed instruction counts for an entire band, including delay slots."""

    scale_width: int
    instructions: int
    mul_s: int = 2 * CONTRIBUTIONS
    add_s: int = CONTRIBUTIONS

    def __post_init__(self):
        if self.scale_width not in (2, 4):
            raise ValueError("expected compact FP16 or widened FP32 scales")
        if any(type(n) is not int or n < 0 for n in (self.instructions, self.mul_s, self.add_s)):
            raise ValueError("expected nonnegative instruction counts")
        if self.instructions < self.mul_s + self.add_s:
            raise ValueError("FP instructions exceed issued instructions")

    @property
    def issue_count_floor(self):
        return self.instructions // 2

    def blocking_fpu_count(self, *, fast_muls=0):
        # One issue cycle is already charged. Use the measured 5/3-cycle
        # normal MUL.S/ADD.S occupancy as a blocking sensitivity. Bypass,
        # CVT.S.W, denormals, cache and interrupt costs are outside it.
        if type(fast_muls) is not int or not 0 <= fast_muls <= self.mul_s:
            raise ValueError("fast multiplies must be a subset of issued MUL.S")
        return ceil((self.instructions + 4 * self.mul_s + 2 * self.add_s - 3 * fast_muls) / 2)


def compare(reducer, rsp_cycles=(517, 517), *, bands=1, separate_planes=True,
            activation_quantize=None, activation_writeback=None, winner_count=None,
            adjacent_cvt_s_w=None):
    """Compare modeled subtotal ranges in Count, with omitted work explicit.

    PI fills the next band once, before that band's consumers. The overlapped
    case assumes two staging buffers and no contention; the serial case
    assumes no PI overlap. Neither overlaps CPU reduction with the synchronous
    RSP invocation. Embedding traffic is reported outside both schedules.
    Activation quantization and writeback prices apply once per vector.
    An explicit adjacency count enables the manual's ordinary CVT.S.W
    occupancy and immediate consumer sensitivity for one conversion per dot.
    """
    if type(bands) is not int or bands < 1:
        raise ValueError("expected a positive band count")
    for cost in (activation_quantize, activation_writeback, winner_count):
        if cost is not None and (type(cost) is not int or cost < 0):
            raise ValueError("expected nonnegative CPU service Count")
    if adjacent_cvt_s_w is not None and (
        type(adjacent_cvt_s_w) is not int or not 0 <= adjacent_cvt_s_w <= CONTRIBUTIONS
    ):
        raise ValueError("expected adjacent conversions within the band contribution count")
    quantize = (linked_cpu_issue_floors()["quantize"][0]
                if activation_quantize is None else activation_quantize)
    vector = quantize + (activation_writeback or 0)
    cpu = linked_cpu_issue_floors()
    cpu["quantize"] = (0, 0)
    cpu["activation_writeback"] = (0, 0)
    if winner_count is not None:
        cpu["winner"] = (winner_count, winner_count)
    band = predict(rsp_cycles, cpu | {"scale_and_reduce": (0, 0)})
    scale_bytes = CONTRIBUTIONS * reducer.scale_width
    weight_bytes = WEIGHT_BYTES * CALLS
    band_bytes = weight_bytes + scale_bytes
    requests = (ceil(weight_bytes / PI_LIMIT) + ceil(scale_bytes / PI_LIMIT)
                if separate_planes else ceil(band_bytes / PI_LIMIT))

    def pi_ticks(size, count):
        return ceil((size / PI_MB_S + count * PI_SETUP_US) * TICK_HZ / 1e6)

    pi = pi_ticks(band_bytes, requests)
    embedding_bytes = COLUMNS * LANES + COLUMNS // BLOCK * LANES * reducer.scale_width
    # Contiguous slabs for one 8-row group in each plane; gather is CPU work.
    embedding_requests = 2
    scenarios = {}
    reductions = {"issue_floor": reducer.issue_count_floor,
                  "blocking_fpu": reducer.blocking_fpu_count()}
    if reducer.mul_s == 2 * CONTRIBUTIONS:
        reductions["fixture_pow2_first_mul"] = reducer.blocking_fpu_count(fast_muls=CONTRIBUTIONS)
    if adjacent_cvt_s_w is not None:
        # NEC VR4300 User's Manual, Table 7-14. Single issue already
        # accounts for the first of five clocks per ordinary conversion.
        conversion_cycles = 4 * CONTRIBUTIONS
        blocking_cycles = reducer.instructions + 4 * reducer.mul_s + 2 * reducer.add_s
        reductions["blocking_fpu_with_cvt"] = (blocking_cycles + conversion_cycles + 1) // 2
        reductions["blocking_fpu_with_cvt_interlock"] = (
            blocking_cycles + conversion_cycles + adjacent_cvt_s_w + 1) // 2
    for name, reduction in reductions.items():
        resident = tuple(t + reduction for t in band["resident_subtotal_ticks"])
        scenarios[name] = {
            "reduction_count": reduction, "resident_band_count": resident,
            "serial_band_with_pi_count": tuple(pi + t for t in resident),
            "target_slack_count": tuple(TARGET_TICKS - t for t in reversed(resident)),
            "serial_count": tuple(vector + bands * (pi + t) for t in resident),
            "ideal_double_buffer_count": tuple(
                vector + pi + t + (bands - 1) * max(pi, t) for t in resident),
        }

    return {
        "evidence": "SIM-UNVALIDATED", "bands": bands,
        "vector_quantize_count": quantize,
        "vector_writeback_count": activation_writeback,
        "winner_count": cpu["winner"][0],
        "scale_bytes_per_band": scale_bytes, "band_bytes": band_bytes,
        "pi_requests_per_band": requests, "pi_count_per_band": pi,
        "total_head_pi_bytes": bands * band_bytes, "total_head_pi_requests": bands * requests,
        "embedding_bytes": embedding_bytes, "embedding_pi_requests": embedding_requests,
        "embedding_pi_count": pi_ticks(embedding_bytes, embedding_requests),
        "scenarios": scenarios,
        "unpriced": band["unpriced_cpu"] + [
            "activation writeback cache service", "vector quantization FP stalls",
            "FP interlocks beyond the selected scenario", "band setup and loop overhead",
            "PI contention", "embedding gather", "cross-band winner merge",
        ] + (["FP conversion occupancy"] if adjacent_cvt_s_w is None else [])
        + (["activation_writeback"] if activation_writeback is None else []),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-instructions", type=int, default=32 * CONTRIBUTIONS)
    parser.add_argument("--compact-instructions", type=int, required=True)
    parser.add_argument("--positive-normal-instructions", type=int)
    parser.add_argument("--widened-instructions", type=int, required=True)
    parser.add_argument("--bands", type=int, default=1)
    parser.add_argument("--activation-quantize", type=int)
    parser.add_argument("--activation-writeback", type=int)
    parser.add_argument(
        "--winner-count", type=int, nargs="+", metavar="COUNT",
        help="winner Count for all arms, or one count each for baseline, compact, widened, positive-normal",
    )
    parser.add_argument("--rsp-cycles", type=int, nargs=2, default=(517, 517),
                        metavar=("LOW", "HIGH"))
    parser.add_argument("--contiguous-planes", action="store_true")
    parser.add_argument(
        "--adjacent-cvt-s-w", type=int, nargs="+", metavar="COUNT",
        help="adjacent conversion consumers for all arms, or one count each for baseline, compact, widened, positive-normal",
    )
    args = parser.parse_args()
    arms = {
        "baseline_fp16": Reducer(2, args.baseline_instructions),
        "compact_fp16": Reducer(2, args.compact_instructions),
        "export_fp32": Reducer(4, args.widened_instructions),
    }
    if args.positive_normal_instructions is not None:
        arms["positive_normal_fp16"] = Reducer(2, args.positive_normal_instructions)
    per_arm_values = []
    for flag, values in (("--winner-count", args.winner_count),
                         ("--adjacent-cvt-s-w", args.adjacent_cvt_s_w)):
        values = values or [None]
        if len(values) == 1:
            values = values * len(arms)
        elif len(values) != len(arms):
            parser.error(f"{flag} expects one count or one per selected arm")
        per_arm_values.append(values)
    winners, adjacency = per_arm_values
    print(json.dumps({
        name: compare(reducer, args.rsp_cycles, bands=args.bands,
                      separate_planes=not args.contiguous_planes,
                      activation_quantize=args.activation_quantize,
                      activation_writeback=args.activation_writeback,
                      winner_count=winner,
                      adjacent_cvt_s_w=adjacent)
        for (name, reducer), winner, adjacent in zip(arms.items(), winners, adjacency)
    }, indent=2))


if __name__ == "__main__":
    main()

"""Opt-in warm instruction-fetch placement sensitivity for VR4300 KSEG0 code."""

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path

LINE_BYTES = 32
CACHE_LINES = 16 * 1024 // LINE_BYTES


def replace_activation_count(costs, *, workload, reference_link, candidate_link, measured):
    """Replace the reference CPU activation leaf with a matched measured Count.

    The producer supplies only verified measurements with the same workload
    and exclusive activation boundary, keyed by (workload, executable link).
    Instruction-cache sensitivity estimates do not belong in that mapping.
    """
    reference = measured[(workload, reference_link)]
    candidate = measured[(workload, candidate_link)]
    if any(type(count) is not int or count < 0 for count in (reference, candidate)):
        raise ValueError("activation prices must be nonnegative integer Count")
    if costs["activation"] != reference:
        raise ValueError("activation leaf differs from the matched reference")
    return {**costs, "activation": candidate}


def price_placement(spans, calls, *, issue_cycles_per_call=0, refill_count=(8, 16, 24, 32)):
    """Price an ordered, repeating tile trace of named half-open instruction spans.

    Include call/return splits and executed delay slots in fetch order. Repeated
    reads of an SP status register in the same loop do not add instruction lines.
    The first traversal seeds the cache; only repeating misses enter the price.
    """
    if (not isinstance(calls, int) or isinstance(calls, bool) or calls < 1
            or not isfinite(issue_cycles_per_call) or issue_cycles_per_call < 0
            or any(not isfinite(x) or x < 0 for x in refill_count)):
        raise ValueError("expected positive calls and nonnegative finite prices")
    program = []
    for label, start, end in spans:
        if not (0x80000000 <= start < end <= 0xA0000000 and start % 4 == end % 4 == 0):
            raise ValueError("expected aligned, nonempty cached KSEG0 span")
        program.extend((label, line) for line in range(start // LINE_BYTES, (end - 1) // LINE_BYTES + 1))
    if not program:
        raise ValueError("at least one instruction span is required")

    cache = {}

    def walk():
        cold, conflict = Counter(), Counter()
        for label, line in program:
            index = line % CACHE_LINES
            prior = cache.get(index)
            if prior != line:
                (cold if prior is None else conflict)[label] += 1
                cache[index] = line
        return cold, conflict

    first_cold, first_conflict = walk()
    _, steady = walk()
    misses = sum(steady.values())
    issue_count = calls * issue_cycles_per_call / 2
    return {
        "calls": calls,
        "first_empty_index_fills": dict(first_cold),
        "first_replacements": dict(first_conflict),
        "warm_misses_per_call": dict(steady),
        "warm_misses": calls * misses,
        "fixed_issue_count": issue_count,
        "sensitivities": [
            {"refill_count": price, "warm_refill_count": calls * misses * price,
             "issue_plus_refill_count": issue_count + calls * misses * price}
            for price in refill_count
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="JSON mapping of named placement scenarios to trace inputs")
    args = parser.parse_args()
    result = {}
    for name, scenario in json.loads(args.trace.read_text()).items():
        spans = [(label, int(start, 0), int(end, 0)) for label, start, end in scenario["spans"]]
        result[name] = price_placement(
            spans, scenario["calls"], issue_cycles_per_call=scenario.get("issue_cycles_per_call", 0),
            refill_count=scenario.get("refill_count", (8, 16, 24, 32)))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Validate compact READY telemetry and compare measured fanout strata."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import re
from runpy import run_path

try:
    from tinybrain_plan_observation_log import validate as validate_base
except ModuleNotFoundError:
    validate_base = run_path(str(Path(__file__).with_name("plan_observation.py")))["validate"]


PREFIXES = ("TBDS,READYTOTALS,", "TBDS,READYBIN,")
BANDS = ("gate first", "gate later", "down first", "down later")
METRICS = ("extra_busy_ticks", "other_head_ticks", "outside_head_ticks")
PATTERN = re.compile(r"TBDS,READYBIN,fan=(\d+),band=(\d+),future=(\d+),calls=(\d+),"
                     r"busy=(\d+),ready=(\d+),head=(\d+),extra=(\d+)")


def validate(raw, *, physical, fixture, rom_zhash):
    lines = raw.splitlines() if isinstance(raw, str) else list(raw)
    summaries = [line for line in lines if line.startswith(PREFIXES)]
    if not summaries or summaries[0] != "TBDS,READYTOTALS,i=1,hz=46875000,credits=4":
        raise ValueError("missing phase-1 four-credit READY totals")
    plain = [line for line in lines if not line.startswith(PREFIXES)]
    result = validate_base(plain, physical=physical, fixture=fixture, rom_zhash=rom_zhash)
    wave_fanout = Counter(fan for wave in result["waves"] if wave["phase"] == 1
                          for expert, fan in enumerate(wave["fanout"])
                          if wave["bypass"] >> expert & 1)
    wanted = {(fan, band, band % 2): groups * per_group
              for fan, groups in wave_fanout.items()
              for band, per_group in enumerate((1, 15, 1, 11))}
    cells = {}
    for line in summaries[1:]:
        match = PATTERN.fullmatch(line)
        if not match:
            raise ValueError("malformed READY bin")
        fan, band, future, calls, busy, ready, head, extra = map(int, match.groups())
        key = fan, band, future
        if key in cells or wanted.get(key) != calls:
            raise ValueError("READY count disagrees with physical fanout and linked ordinal classes")
        if not (0 <= busy <= calls and 0 <= extra <= head <= ready and (busy or extra == 0)):
            raise ValueError("invalid nested READY accounting")
        cells[key] = dict(fanout=fan, band=BANDS[band], future=bool(future),
                          calls=calls, busy_calls=busy, first_ready_calls=calls - busy,
                          ready_ticks=ready, head_ticks=head, extra_busy_ticks=extra,
                          other_head_ticks=head - extra, outside_head_ticks=ready - head)
    if cells.keys() != wanted.keys():
        raise ValueError("missing READY bin for a physical fanout cohort")

    phase, = [p for p in result["phases"] if p["i"] == 1]
    totals = Counter()
    for cell in cells.values():
        for field in ("calls", "busy_calls", "first_ready_calls", "ready_ticks", "head_ticks", *METRICS):
            totals[field] += cell[field]
    future_ticks = sum(cell["ready_ticks"] for cell in cells.values() if cell["future"])
    if (totals["calls"], totals["ready_ticks"], future_ticks) != (
            phase["ring"]["ready"], phase["ring"]["wait"], phase["rpi"]["ready_before_use"]):
        raise ValueError("READY bins do not reconcile to RING and RPI phase counters")
    result["ready_totals"] = dict(clock_hz=46875000, credits=4, phase=1,
                                  future_ticks=future_ticks, totals=dict(totals),
                                  bins=[cells[key] for key in sorted(cells)])
    return result


def compare(active, reference, *, plain_future_gap_ticks=51900940):
    """Separate observed costs and standardize common strata to word32 rates."""
    key = lambda b: (b["fanout"], b["band"], b["future"])
    active_bins = {key(b): b for b in active["bins"] if b["future"]}
    reference_bins = {key(b): b for b in reference["bins"] if b["future"]}
    metric_totals = {}
    for metric in METRICS:
        shift = within = Fraction(0)
        unsupported = 0
        for identity, row in active_bins.items():
            other = reference_bins.get(identity)
            if other is None:
                unsupported += row[metric]
            else:
                rate = Fraction(other[metric], other["calls"])
                shift += (row["calls"] - other["calls"]) * rate
                within += row[metric] - row["calls"] * rate
        shift -= sum(row[metric] for identity, row in reference_bins.items()
                     if identity not in active_bins)
        metric_totals[metric] = {
            "observed_delta": float(shift + within + unsupported),
            "reference_rate_count_and_mix": float(shift),
            "within_shared_bins": float(within),
            "no_reference_bin_active_ticks": unsupported,
        }
    observed = active["future_ticks"] - reference["future_ticks"]
    active_calls = sum(b["calls"] for b in active_bins.values())
    reference_calls = sum(b["calls"] for b in reference_bins.values())
    raw_rate = Fraction(reference["future_ticks"], reference_calls)
    return dict(clock_hz=active["clock_hz"], metrics_ticks=metric_totals,
                observed_future_delta_ticks=observed,
                observed_after_reference_global_count_ticks=float(
                    observed - (active_calls - reference_calls) * raw_rate),
                plain_future_delta_ticks=plain_future_gap_ticks,
                plain_minus_observer_future_delta_ticks=plain_future_gap_ticks - observed)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("word16_capture", type=Path)
    parser.add_argument("word32_capture", type=Path)
    args = parser.parse_args()
    active, reference = (json.loads(path.read_text())["result"]["ready_totals"]
                         for path in (args.word16_capture, args.word32_capture))
    print(json.dumps(compare(active, reference), indent=2))


if __name__ == "__main__":
    main()

# Author · tensor64-profiler · Codex GPT-6 · 01a2c64b-e054-7cf0-b0d1-e5e052904cbd

"""Opt-in image C 128-byte PI group law for the matched Q8 weights/scale pair."""

import argparse
import json
from dataclasses import dataclass, replace
from math import floor, isfinite
from pathlib import Path
from statistics import mean

from .projection_tick import PI_MB_S, PI_SETUP_US, TICK_HZ

GROUP_BYTES = 128
PAIR_BYTES = (98_304, 6_144)
TIMING = (40, 0, 15, 0)
# Apparent cadence from the matched Count/VI brackets, rounded for a scenario.
HALF_LINE_COUNT = 1490
# Median unpriced difference between raw weights-end and scales-start stamps.
INTER_REQUEST_COUNT = 584


@dataclass(frozen=True)
class GroupRate:
    setup: float
    count_per_group: float


@dataclass(frozen=True)
class PhasePI:
    active: GroupRate
    blank: GroupRate
    start: float
    end: float
    period: int

    def with_effective_delay(self, count, *, half_line_count=HALF_LINE_COUNT):
        """Shift both service transitions while retaining the calibrated rates."""
        if (not isfinite(count) or count < 0
                or not isfinite(half_line_count) or half_line_count <= 0):
            raise ValueError("expected nonnegative delay and positive VI cadence")
        delay = count / half_line_count
        if self.end + delay >= self.period:
            raise ValueError("effective service edge must stay within the field")
        return replace(self, start=self.start + delay, end=self.end + delay)

    def request(self, position, size, *, half_line_count=HALF_LINE_COUNT):
        """Price one aligned, compatible request within the two calibrated lengths."""
        if (type(size) is not int or not min(PAIR_BYTES) <= size <= max(PAIR_BYTES)
                or size % GROUP_BYTES):
            raise ValueError("expected 48 to 768 contiguous 128-byte groups")
        if (not isfinite(position) or not 0 <= position < self.period
                or not isfinite(half_line_count) or half_line_count <= 0):
            raise ValueError("expected an in-field half-line and a positive cadence")
        offset = position * half_line_count
        clock = offset
        period = self.period * half_line_count
        boundaries = self.start * half_line_count, self.end * half_line_count

        def rate_at(clock):
            phase = clock % period
            return self.active if boundaries[0] <= phase < boundaries[1] else self.blank

        # Charge one request-entry intercept. Progress across VI boundaries
        # is a continuous approximation to the mean 128-byte group cadence.
        setup = rate_at(clock).setup
        clock += setup
        remaining = size / GROUP_BYTES
        pieces = []
        while remaining > 1e-9:
            frame = floor(clock / period) * period
            rate = rate_at(clock)
            next_boundary = next(frame + b for b in (*boundaries, period, period + boundaries[0])
                                 if frame + b > clock)
            work = remaining * rate.count_per_group
            interval = min(next_boundary - clock, work)
            groups = interval / rate.count_per_group
            pieces.append(dict(phase="active" if rate is self.active else "blank",
                               groups=groups, count=interval))
            remaining -= groups
            clock = next_boundary if interval < work else clock + interval
        return dict(count=clock-offset, end_half_line=(clock % period) / half_line_count,
                    setup_count=setup, data_segments=pieces)

    def pair(self, position, *, half_line_count=HALF_LINE_COUNT,
             inter_request_count=INTER_REQUEST_COUNT):
        """The literal two-request shape, with the guest gap separate from PI."""
        if not isfinite(inter_request_count) or inter_request_count < 0:
            raise ValueError("expected nonnegative inter-request gap")
        weights = self.request(position, PAIR_BYTES[0], half_line_count=half_line_count)
        scales_start = (weights["end_half_line"] + inter_request_count / half_line_count) % self.period
        scales = self.request(scales_start, PAIR_BYTES[1], half_line_count=half_line_count)
        total = weights["count"] + scales["count"]
        return dict(pi_count=total, elapsed_count=total+inter_request_count,
                    weights=weights, scales=scales)

    def placement(self, position, **kwargs):
        """Compare issuing now with issuing at the first eligible blank point."""
        now = self.pair(position, **kwargs)
        half_line_count = kwargs.get("half_line_count", HALF_LINE_COUNT)
        blank_at = self.end if self.start <= position < self.end else position
        wait = (blank_at-position)*half_line_count
        delayed = self.pair(blank_at, **kwargs)
        return dict(start_half_line=position, immediate=now, wait_count=wait,
                    delayed=delayed,
                    extra_count_to_wait=wait+delayed["elapsed_count"]-now["elapsed_count"])


def from_capture(result, *, recorder_on=False):
    """Use the two validated whole-phase plane means in each video state."""
    if result.get("mode") != "image_c" or not result.get("timing_usable"):
        raise ValueError("expected a verified physical image C phase result")
    vi = result["vi_config"]
    if (vi["start"], vi["end"], vi["v_sync"]) != (146, 402, 525):
        raise ValueError("expected the measured VI configuration")
    selected = slice(1, 3) if recorder_on else slice(None, None, 3)

    def rate(phase):
        planes = result["by_phase"][phase]["planes"]
        if any(len(planes[plane]) != 4 for plane in ("weights", "scales")):
            raise ValueError("expected all four matched observations per phase")
        weights, scales = (mean(planes[p][selected]) for p in ("weights", "scales"))
        slope = (weights-scales) / ((PAIR_BYTES[0]-PAIR_BYTES[1])/GROUP_BYTES)
        setup = scales-slope*(PAIR_BYTES[1]/GROUP_BYTES)
        if not (isfinite(slope) and isfinite(setup) and slope > 0 and setup >= 0):
            raise ValueError("invalid paired calibration")
        return GroupRate(setup, slope)

    return PhasePI(rate("active"), rate("blank"), vi["start"], vi["end"], vi["v_sync"])


def forecast(result, starts=(370, 112), *, effective_delays=()):
    primary = from_capture(result)
    recorder = from_capture(result, recorder_on=True)
    placements = []
    for position in starts:
        nominal = primary.placement(position)
        # Raw VI_CURRENT masks the field bit. Sweep the stagger within the
        # two-half-line read bucket, approximate cadence and measured gap.
        bounds = [
            law.placement((position+offset) % law.period, half_line_count=cadence,
                          inter_request_count=gap)
            for law in (primary, recorder) for offset in (0, 2)
            for cadence in (1450, 1530) for gap in (581, 688)
        ]
        nominal["pi_count_sensitivity"] = [
            bound(s["immediate"]["pi_count"] for s in bounds) for bound in (min, max)
        ]
        if effective_delays:
            nominal["effective_vi_service"] = [
                dict(delay_count=delay, **primary.with_effective_delay(delay).placement(position))
                for delay in effective_delays
            ]
        placements.append(nominal)
    return dict(
        evidence="SIM-MIXED-PHASE-FROM-MATCHED-IMAGE-C", count_hz=TICK_HZ,
        bytes=PAIR_BYTES, data_timing=TIMING, half_line_count=HALF_LINE_COUNT,
        inter_request_count=INTER_REQUEST_COUNT,
        nominal_pi_count=(sum(PAIR_BYTES)/PI_MB_S+2*PI_SETUP_US)*TICK_HZ/1e6,
        recorder_off_same_phase={state: result["by_phase"][state]["off_count"]
                                 for state in ("active", "blank")},
        recorder_on_same_phase={state: result["by_phase"][state]["on_count"]
                                for state in ("active", "blank")},
        placements=placements,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="verified phase capture envelope or result")
    parser.add_argument("--start", type=float, nargs="+", default=(370, 112),
                        help="position in half-lines at the first PI request")
    parser.add_argument("--effective-edge-delay-count", type=float, nargs="+", default=(),
                        help="report alternate service forecasts for these shared edge delays")
    args = parser.parse_args()
    payload = json.loads(args.capture.read_text())
    print(json.dumps(forecast(payload.get("result", payload), args.start,
                              effective_delays=args.effective_edge_delay_count), indent=2))


if __name__ == "__main__":
    main()

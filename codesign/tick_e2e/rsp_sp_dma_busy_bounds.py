"""Observation semantics for the proposed sparse SP DMA BUSY/idle stamp.

This is a host-side arithmetic contract, not an instrumented guest, hardware
fixture or service-price importer. Bounds apply to issue-to-idle wall (possibly
including queue/front-end delay), not exclusive bus or RSP engine occupancy.
"""
from dataclasses import dataclass
from fractions import Fraction

DP_MODULUS = 1 << 24


def _integer(x):
    return type(x) is int


@dataclass(frozen=True)
class Capture:
    # Stamp pair around the length-register write; the write lies between them.
    issue_before: int
    issue_after: int
    # Clock before the last observation of BUSY=1 (same request).
    last_busy_before: int | None
    # Pair around the first ordered BUSY=0 read after that observation.
    idle_before: int
    idle_after: int
    # A CPU wall envelope enclosing issue_before through idle_after.
    cpu_count_envelope: int


def bound(capture: Capture, *, dp_per_cpu_upper: Fraction, clock_slack_dp: int,
          isolated_request: bool, ordered_terminal_idle: bool) -> dict:
    """Return conservative integer DP-tick bounds, or reject ambiguous samples.

    The CPU envelope is an independently bounded, unwrapped duration. The
    upper rate and slack must enclose true elapsed DP ticks, including bridge
    and aperture uncertainty. Caller must separately prove isolation (empty
    SP queue before issue, no other issuer through idle) and ordered terminal
    idle for this specific request. Seeing BUSY=0 once does not prove either.
    """
    if isolated_request is not True or ordered_terminal_idle is not True:
        raise ValueError("unproven request ownership or terminal idle ordering")
    if (not _integer(capture.cpu_count_envelope) or capture.cpu_count_envelope <= 0
            or not isinstance(dp_per_cpu_upper, Fraction) or dp_per_cpu_upper <= 0
            or not _integer(clock_slack_dp) or clock_slack_dp < 0):
        raise ValueError("invalid CPU envelope or bridge")
    rate_product = dp_per_cpu_upper * capture.cpu_count_envelope
    ceil_product = -(-rate_product.numerator // rate_product.denominator)
    max_dp = ceil_product + clock_slack_dp
    # A small observed modulo delta alone is NOT an upper bound on elapsed time.
    if max_dp >= DP_MODULUS:
        raise ValueError("CPU envelope cannot exclude a full DP clock wrap")
    stamps = [capture.issue_before, capture.issue_after]
    if capture.last_busy_before is not None:
        stamps.append(capture.last_busy_before)
    stamps.extend((capture.idle_before, capture.idle_after))
    if any(not _integer(x) or not 0 <= x < DP_MODULUS for x in stamps):
        raise ValueError("invalid DP24 stamp")
    d = [(x - stamps[0]) % DP_MODULUS for x in stamps]
    if d != sorted(d) or d[-1] > max_dp:
        raise ValueError("unordered DP stamps or not inside CPU envelope")

    # True issue lies in [0, d[1]]. True completion is no earlier than
    # the clock read before BUSY=1 (if present) and no later than the clock
    # read after ordered BUSY=0. idle_before is NOT a lower bound.
    saw_busy = capture.last_busy_before is not None
    return {
        "scope": "ISSUE_TO_IDLE_WALL_NOT_EXCLUSIVE_OCCUPANCY",
        "completion_after_issue_lower_dp": max(0, d[2] - d[1]) if saw_busy else 0,
        "completion_after_issue_upper_dp": d[-1],
        "saw_busy": saw_busy,
        "cpu_envelope_upper_dp": max_dp,
        "sp_dma_device_exclusive_dp": None,
        "rsp_command_exclusive_dp": None,
        "certificate_valid": False,
    }

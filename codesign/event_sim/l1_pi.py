"""L1 PI profile identity and receipt check. Host only. Never programs hardware.

Authority for E3fix: docs/research_notes/2026-12-08_sc64_e3_boot_bisect_plan.md
(E3fix JED ceea59df, clean adopted soak H, failed stock PWD3 and E3fix PWD2).
Stock fit: docs/research_notes/2026-11-10_pi_timing_v2_physical_results.md.
See l1_tick.md for provenance and scope of the profile check.
"""
from dataclasses import dataclass
from math import ceil

COUNT_HZ = 46_875_000


@dataclass(frozen=True)
class Profile:
    gateware: str
    dom1: tuple[int, int, int, int]  # LAT, PWD, PGS, RLS
    ticks_per_byte: float
    intercept: float

    def service(self, size: int) -> int:
        if type(size) is not int or size <= 0 or size % 8:
            raise ValueError("PI payload must be positive and 8-byte aligned")
        return ceil(self.intercept + size * self.ticks_per_byte)


DEFAULT = "e3fix"
PROFILES = {
    # E3fix rates include the transfer stream's overhead. No additional stock intercept.
    "e3fix": Profile("E3fix-ceea59df", (5, 3, 15, 0), COUNT_HZ / 22_860_000, 0),
    "e3fix_sweep": Profile("E3fix-ceea59df", (5, 3, 15, 0), 68_845_637 / 2**25, 0),
    "stock": Profile("stock", (5, 4, 15, 0), 2.407765, 57.967),
    "control": Profile("stock", (5, 5, 15, 1), 3.162714, 54.429),
}


def check_readbacks(receipt: dict, profile: str = DEFAULT) -> None:
    """Require explicit identity, decoded fields, transfer parity and throughput.

    Caller must provide an isolated aligned 64 KiB test plus the actual register
    observations. This checks an input record, not its authenticity or the board.
    """
    target = PROFILES[profile]
    if receipt.get("gateware") != target.gateware:
        raise ValueError("gateware mismatch or missing identity")
    for site in ("entry", "after_sd", "timed_start", "timed_end"):
        values = receipt.get(site)
        if (not isinstance(values, (list, tuple)) or
                any(type(x) is not int for x in values) or tuple(values) != target.dom1):
            raise ValueError(f"missing or changed PI Domain 1 fields at {site}")
    if receipt.get("exact_compare") is not True or receipt.get("pi_error") is not False:
        raise ValueError("missing integrity proof or PI error")
    ticks = receipt.get("median_ticks_64k_idle")
    if type(ticks) is not int or ticks <= 0 or abs(ticks / target.service(65536) - 1) > 0.08:
        raise ValueError("64 KiB timing outside diagnostic tolerance, check clock and profile")

"""Host arithmetic and summary oracle for the SCO-225 capture."""

from __future__ import annotations

import json
import statistics
import zlib
from pathlib import Path

COUNT_HZ = 46_875_000
BOOT_RAW = 0x040A1C10
CANDIDATE_RAW = 0x08080810
PHASES = ("stock", "candidate", "restored")
READBACK_STABLE = (
    "ri_mode", "ri_config", "ri_select", "ri_refresh", "ri_latency", "ri_rerror",
    "pi_lat", "pi_pwd", "pi_pgs", "pi_rls",
)
RDRAM_FIELDS = ("delay", "mode", "ref_interval", "ref_row", "ras_interval", "addr_select", "manuf")
RDRAM_CHIPS = (0, 2, 4, 6)
RDRAM_IDS = (0, 2, 4, 4)
MODE_CURRENT_MASK = 0x00C0C0C0
RI_REFRESH_DYNAMIC_MASK = 0x00010000  # SCO-188: moving bank bit only
U32_MASK = 0xFFFFFFFF


def bswap32(value: int) -> int:
    """Convert a logged readback word to the register/as-read byte order."""
    value &= U32_MASK
    return int.from_bytes(value.to_bytes(4, "big"), "little")


def mode_current_changed(before: int, after: int) -> bool:
    """Test the six current-control bits in register/as-read bit positions."""
    return bool(bswap32(before ^ after) & MODE_CURRENT_MASK)


def bitswap5(value: int) -> int:
    return (((value & 1) << 4) | ((value & 2) << 2) | (value & 4) |
            ((value & 8) >> 2) | ((value & 16) >> 4))


def ras_raw(fields: tuple[int, int, int, int]) -> int:
    """Mirror the existing firmware field encoder for a host-side arithmetic check."""
    return sum(bitswap5(value) << (8 * index) for index, value in enumerate(fields))


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def init_word(phys: int) -> int:
    return (0x13570000 ^ (phys * 0x9E3779B9)) & 0xFFFFFFFF


def store_word(operation: int) -> int:
    return (0xA5000000 ^ (operation * 0x9E3779B9)) & 0xFFFFFFFF


def expected_digest(case: dict, role: str) -> int:
    """Compute the data digest using plain integer/byte arithmetic."""
    if role == "null":
        a, b = 0x10203040, 0x10203040 ^ (16 * 0x01010101)
    elif role == "target":
        a, b = init_word(case["address"]), init_word(case["aux"])
    else:
        raise ValueError(f"unknown sample role {role!r}")
    if case["mode"] == "load":
        crc = 0
        for i in range(case["operations"]):
            crc = zlib.crc32((b if i & 1 else a).to_bytes(4, "big"), crc)
        return crc & 0xFFFFFFFF
    if case["mode"] != "store":
        raise ValueError(f"unknown case mode {case['mode']!r}")
    crc = zlib.crc32(store_word(case["operations"] - 2).to_bytes(4, "big"))
    return zlib.crc32(store_word(case["operations"] - 1).to_bytes(4, "big"), crc) & 0xFFFFFFFF


def order_for_rep(case_list: dict, rep: int) -> list[str]:
    return case_list["orders"][str(rep)]


def control_first_for_rep(case_list: dict, rep: int, name: str) -> bool:
    return case_list["control_first"][str(rep)][name]


def phase_penalties(samples: list[dict], case_list: dict) -> dict:
    """Return each repetition's and the phase mean's paired load penalty."""
    by_key = {(s["rep"], s["case"], s["role"]): s for s in samples}
    cases = {case["name"]: case for case in case_list["cases"]}
    pair_names = (
        ("stock_same_row_64_load", "stock_row_conflict_2k_load"),
        ("geometry_same_row_8_load", "geometry_row_conflict_2k_load"),
    )
    repetitions = []
    for rep in range(case_list["reps"]):
        pair_penalties = []
        for hit_name, conflict_name in pair_names:
            def net(name: str) -> int:
                target = by_key[(rep, name, "target")]["ticks"]
                null = by_key[(rep, name, "null")]["ticks"]
                return target - null
            if cases[hit_name]["operations"] != cases[conflict_name]["operations"]:
                raise ValueError("matched row-pair cases have different operation counts")
            pair_penalties.append(
                (net(conflict_name) - net(hit_name)) / cases[hit_name]["operations"]
            )
        repetitions.append({"rep": rep, "stock_pair": pair_penalties[0],
                            "geometry_pair": pair_penalties[1],
                            "mean": statistics.fmean(pair_penalties)})
    return {"per_repetition": repetitions,
            "mean_ticks_per_load": statistics.fmean(row["mean"] for row in repetitions),
            "median_ticks_per_load": statistics.median(row["mean"] for row in repetitions)}


def outcome_band(delta: float) -> str:
    magnitude = abs(delta)
    if magnitude <= 0.50:
        return "H-null"
    if magnitude >= 1.00:
        return "H-effect"
    return "H-coupling"

#!/usr/bin/env python3
"""SOL9 effective RDRAM cost model, grounded in 2026-10-20 physical captures.

NOT a packet-level or cycle-accurate RI emulator. All input anchors are
MEASURED-PHYS on one N64; combinations/extrapolations are ANALYTIC.
Source / scope: docs/research_notes/manual_sol_20261020/sol9_source_model.md.
No hardware access. Python standard library only.
"""
from dataclasses import dataclass, field
import argparse
import json

COUNT_HZ = 46_875_000  # physical capture nominal calibration
CHANNEL_CYCLE_NS = 4.0  # ANALYTIC, nominal 250 MHz Rambus command clock
NOMINAL_PAYLOAD_MBPS = 500.0  # ANALYTIC 500 MT/s x 8 payload bits
SLICE_BYTES = 2 << 20
BANK_BYTES = 1 << 20
ROW_BYTES = 2 << 10

# B-P2 v2, VI-off, 20261020-0137-bp2v2, single-console captures.
CPU_UNCACHED_READ_HIT_NS = 344.0
CPU_UNCACHED_ROW_MISS_NS = 80.2
CPU_CACHE_FILL_16B_NS = 413.5
# VI-on measured line-fill effect; transfer to VI-off is an assumption.
CPU_CACHE_FILL_ROW_MISS_NS_PROVISIONAL = 74.7
SP_DMA_1K_TICKS = 157.8
SP_DMA_4K_TICKS = 547.0
SP_DMA_TICKS_PER_BYTE = (SP_DMA_4K_TICKS - SP_DMA_1K_TICKS) / 3072
SP_DMA_SETUP_TICKS = SP_DMA_1K_TICKS - 1024 * SP_DMA_TICKS_PER_BYTE

# All VI multipliers below are observed *for the named cases*, not universal.
VI_LW_GENERIC = 350.9 / 344.2
VI_LW_FB_BANK = 371.6 / 344.0
VI_FILL_GENERIC = 427.3 / 413.5
VI_FILL_FB_BANK = 441.5 / 413.5
VI_SP_GENERIC = 165.9 / 157.8
VI_SP_FB_BANK = 172.2 / 157.9

# B-P2 s1 PI+SP contention was measured with VI active.
PI_SP_OTHER_DEVICE = 1.04  # ~1.038-1.042, rounded
PI_SP_SAME_DEVICE_BANK = 1.06  # ~1.058-1.060, rounded
PI_256K_MBPS = 14.77
PI_256K_BYTES = 262_144

@dataclass(frozen=True)
class Address:
    device: int
    bank: int
    row: int
    column: int

def decode_address(physical_addr: int) -> Address:
    """Observed four independent 2MiB devices, two 1MiB banks, 2KiB rows."""
    if not 0 <= physical_addr < 8 * 1024 * 1024:
        raise ValueError("physical RDRAM address must be within 8 MiB")
    return Address(physical_addr // SLICE_BYTES,
                   (physical_addr // BANK_BYTES) & 1,
                   (physical_addr // ROW_BYTES) & 0x1ff,
                   physical_addr & (ROW_BYTES - 1))

@dataclass
class RowState:
    """Tracks one open row per device/bank; reset state before a new run."""
    open_rows: dict[tuple[int, int], int] = field(default_factory=dict)

    def access(self, physical_addr: int) -> bool | None:
        """True=hit, False=miss, None=first/unknown (not charged as miss)."""
        a = decode_address(physical_addr)
        key = (a.device, a.bank)
        previous = self.open_rows.get(key)
        self.open_rows[key] = a.row
        if previous is None:
            return None
        return previous == a.row

def uncached_lw_ns(*, row_miss: bool = False, vi_on: bool = False,
                   framebuffer_bank: bool = False) -> float:
    ns = CPU_UNCACHED_READ_HIT_NS + (CPU_UNCACHED_ROW_MISS_NS if row_miss else 0)
    if vi_on:
        ns *= VI_LW_FB_BANK if framebuffer_bank else VI_LW_GENERIC
    return ns

def cpu_linefill_16b_ns(*, row_miss: bool = False, vi_on: bool = False,
                        framebuffer_bank: bool = False) -> float:
    ns = CPU_CACHE_FILL_16B_NS
    if row_miss:
        ns += CPU_CACHE_FILL_ROW_MISS_NS_PROVISIONAL
    if vi_on:
        ns *= VI_FILL_FB_BANK if framebuffer_bank else VI_FILL_GENERIC
    return ns

def sp_dma_count_ticks(nbytes: int, *, vi_on: bool = False,
                       framebuffer_bank: bool = False,
                       pi_concurrent: str = "none") -> float:
    """Calibrated at 1KiB/4KiB; other lengths are unvalidated extrapolations.

    pi_concurrent: none, other_device, same_device_bank.
    Concurrent PI factors are empirical VI-on only; applying with VI-off is
    not validated. This function makes that cross-condition choice explicit.
    """
    if nbytes <= 0 or nbytes % 8:
        raise ValueError("positive transfer size must be 8-byte aligned")
    if pi_concurrent not in ("none", "other_device", "same_device_bank"):
        raise ValueError("invalid PI contention classification")
    ticks = SP_DMA_SETUP_TICKS + SP_DMA_TICKS_PER_BYTE * nbytes
    if vi_on:
        ticks *= VI_SP_FB_BANK if framebuffer_bank else VI_SP_GENERIC
    if pi_concurrent == "other_device":
        ticks *= PI_SP_OTHER_DEVICE
    elif pi_concurrent == "same_device_bank":
        ticks *= PI_SP_SAME_DEVICE_BANK
    return ticks

def ticks_to_ns(ticks: float) -> float:
    return ticks * 1e9 / COUNT_HZ

def effective_channel_cycles(ns: float) -> float:
    """Equivalent 4-ns channel cycles, not individually observed packets."""
    return ns / CHANNEL_CYCLE_NS

def report() -> dict:
    examples = {}
    for n in (1024, 4096):
        ticks = sp_dma_count_ticks(n)
        s = ticks_to_ns(ticks)
        examples[str(n)] = {
            "count_ticks": round(ticks, 3),
            "ns": round(s, 3),
            "observed_effective_MBps": round(n * 1000 / s, 3),
            "nominal_ideal_ns": round(n * 1000 / NOMINAL_PAYLOAD_MBPS, 3),
            "equivalent_channel_cycles": round(effective_channel_cycles(s), 2),
        }
    return {
        "evidence": "MEASURED-PHYS anchors; ANALYTIC interpolation only",
        "source": "20261020-0137-bp2v2; 20261020-0114-bp2 s1",
        "nominal_count_hz": COUNT_HZ,
        "uncached_lw_hit_ns": CPU_UNCACHED_READ_HIT_NS,
        "uncached_lw_row_miss_ns": CPU_UNCACHED_ROW_MISS_NS,
        "uncached_lw_hit_equivalent_channel_cycles": effective_channel_cycles(CPU_UNCACHED_READ_HIT_NS),
        "uncached_lw_row_miss_equivalent_channel_cycles": effective_channel_cycles(CPU_UNCACHED_ROW_MISS_NS),
        "cached_16B_hit_ns": CPU_CACHE_FILL_16B_NS,
        "cached_16B_row_miss_ns_provisional": CPU_CACHE_FILL_ROW_MISS_NS_PROVISIONAL,
        "sp_dma_setup_count_ticks": round(SP_DMA_SETUP_TICKS, 6),
        "sp_dma_slope_count_ticks_per_byte": round(SP_DMA_TICKS_PER_BYTE, 9),
        "sp_dma_examples": examples,
        "pi_256KiB_ms_observed": round(PI_256K_BYTES / (PI_256K_MBPS * 1000), 3),
        "warning": "No isolated refresh, command packets, turnarounds, long-DMA or RI field deltas",
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="Print aggregate cost anchors")
    args = parser.parse_args()
    print(json.dumps(report(), indent=2, sort_keys=True))

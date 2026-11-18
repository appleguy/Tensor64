"""Necessary transport budgets for dense Falcon W8 at declared service rates.

This is a favorable screening model, not a hardware rate bound or a runtime
prediction. It does not price compute, commands, or the output display path.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from codesign.event_sim.falcon_w8_source_tick import BANK_SHA, entries
from codesign.rdram_placer.falcon_w8_hybrid_placement import plan

MIB = 1 << 20
TARGET_MS = 750
PI_REFERENCE = 19_468_000  # CRC-correct SC64 SDRAM probe, not a universal ceiling
SD_SCENARIO = 25_000_000  # deliberately favorable sensitivity point, not a capture


def byte_budget(rate, target_ms):
    if rate <= 0 or target_ms <= 0:
        raise ValueError("positive rate and target required")
    return rate * target_ms // 1000


def independent_budget(byte_count, rdram, cart, pi_rate, sd_rate, target_ms):
    """Give PI and SD independent data paths, even though current SD uses PI."""
    if min(byte_count, rdram, cart) < 0:
        raise ValueError("nonnegative sizes required")
    from_pi = min(cart, byte_budget(pi_rate, target_ms))
    from_sd = byte_budget(sd_rate, target_ms)
    capacity = rdram + from_pi + from_sd
    return dict(max_total_bytes=capacity,
                shortfall_bytes=max(0, byte_count - capacity),
                usable_cart_to_pi_bytes=from_pi,
                usable_sd_bytes=from_sd)


def screen(bank, rom):
    directory = entries(bank)
    # One byte per true signed code. Drop all group metadata, zero padding,
    # the duplicate tied embedding fetch, and all nonmatrix traffic.
    codes = sum(t.true_rows * t.cols for t in directory)
    layout = plan(bank, rom, 65536, 56 * MIB)
    resident = 8 * MIB  # give weights every byte, even stack and state
    external = max(0, codes - resident)
    shared_budget = byte_budget(PI_REFERENCE, TARGET_MS)
    return dict(
        evidence="CONDITIONAL_TRANSPORT_SCREEN_ONLY",
        bank_sha256=BANK_SHA,
        raw_sd_rom_sha256=layout["raw_sd_rom_sha256"],
        target_ms=TARGET_MS, true_dense_code_bytes=codes,
        granted_rdram_bytes=resident,
        pi_sdram_reference_bytes_per_s=PI_REFERENCE,
        sd_scenario_bytes_per_s=SD_SCENARIO,
        planned_56_mib_split=dict(
            raw_sd_sector_bytes_per_token=layout["remaining_worst_raw_sector_bytes"],
            cart_payload_bytes_per_token=layout["cart_matrix_bytes"] + directory[0].slab_bytes,
        ),
        shared_pi_relaxation=dict(
            external_code_bytes=external, pi_budget_bytes=shared_budget,
            shortfall_bytes=max(0, external - shared_budget),
            minimum_effective_bytes_per_s=(1000 * external + TARGET_MS - 1) // TARGET_MS,
        ),
        counterfactual_independent_paths=independent_budget(
            codes, resident, 64 * MIB, PI_REFERENCE, SD_SCENARIO, TARGET_MS),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("raw_sd_rom", type=Path)
    args = parser.parse_args()
    print(json.dumps(screen(args.bank.read_bytes(), args.raw_sd_rom.read_bytes()),
                     indent=2, sort_keys=True))

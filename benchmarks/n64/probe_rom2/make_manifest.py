#!/usr/bin/env python3
"""Generate the frozen ROM 2 case manifest and expected integer outputs."""

from __future__ import annotations

import hashlib
import argparse
import json
import math
from pathlib import Path
import struct
import zlib


HERE = Path(__file__).resolve().parent
OUT = HERE / "run_manifest.json"
COUNT_HZ = 46_875_000
SAMPLES = 5
PI_BYTES = 1 << 20
PI_ASSET_BYTES = PI_BYTES + (1 << 16)
RATES = {
    32: (1.3, 0.5, 3.0),
    64: (2.5, 1.6, 3.4),
    128: (5.2, 3.6, 6.8),
    256: (10.4, 7.3, 13.5),
    512: (19.6, 13.7, 25.5),
    1024: (37.0, 25.9, 48.1),
    2048: (65.0, 45.5, 84.5),
    4096: (72.0, 50.0, 90.0),
}


def xorshift32(state: int) -> int:
    state &= 0xFFFFFFFF
    state ^= (state << 13) & 0xFFFFFFFF
    state ^= state >> 17
    state ^= (state << 5) & 0xFFFFFFFF
    return state & 0xFFFFFFFF


def crc(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def make_pi_payload(size: int = PI_ASSET_BYTES) -> bytes:
    remaining = size
    counter = 0
    payload = bytearray()
    while remaining:
        block = hashlib.sha256(
            b"Tensor64-PI-benchmark-v1" + counter.to_bytes(8, "big")
        ).digest()
        chunk = block[:remaining]
        payload.extend(chunk)
        remaining -= len(chunk)
        counter += 1
    return bytes(payload)


def pi_source_offset(asset_base: int) -> int:
    """Match ROM 2's advance to the next 64 KiB PI source boundary."""
    return (0x10000 - (asset_base & 0xFFFF)) & 0xFFFF


def pi_payload_crc(asset: bytes, asset_base: int) -> int:
    """CRC the exact 1 MiB window selected by setup_pi_source()."""
    source_offset = pi_source_offset(asset_base)
    end = source_offset + PI_BYTES
    if end > len(asset):
        raise ValueError(
            f"aligned PI window [{source_offset:#x}, {end:#x}) exceeds asset size {len(asset):#x}"
        )
    return crc(asset[source_offset:end])


def pi_rom_layout(rom: bytes, asset: bytes) -> tuple[int, int, int]:
    """Return (ROM address, aligned source offset, CRC) for the embedded PI asset."""
    rom_offset = rom.find(asset)
    if rom_offset < 0 or rom.find(asset, rom_offset + 1) >= 0:
        raise ValueError("PI asset must occur exactly once in the linked ROM")
    asset_base = 0x10000000 + rom_offset
    source_offset = pi_source_offset(asset_base)
    return asset_base, source_offset, pi_payload_crc(asset, asset_base)


def pi_asset_sha256() -> str:
    remaining = PI_ASSET_BYTES
    counter = 0
    digest = hashlib.sha256()
    while remaining:
        block = hashlib.sha256(
            b"Tensor64-PI-benchmark-v1" + counter.to_bytes(8, "big")
        ).digest()
        chunk = block[:remaining]
        digest.update(chunk)
        remaining -= len(chunk)
        counter += 1
    return digest.hexdigest()


def cache_words_crc(size: int) -> int:
    state = 0x13579BDF
    out = bytearray()
    for _ in range(size // 4):
        state = xorshift32(state)
        out.extend(struct.pack(">I", state))
    return crc(bytes(out))


def gemv_crc(weight_kind: str, activation_kind: str, rows: int) -> int:
    weight_seed = 0x243F6A88 ^ (0x10000 if weight_kind == "i4" else 0)
    activation_seed = 0x85EBCA6B ^ (0x1000 if activation_kind == "i16" else 0)
    weights: list[int] = []
    state = weight_seed
    for _ in range(128 * 512):
        state = xorshift32(state)
        weights.append(int((state >> 8) % (16 if weight_kind == "i4" else 255)) -
                       (8 if weight_kind == "i4" else 127))
    activations: list[int] = []
    state = activation_seed
    for _ in range(512):
        state = xorshift32(state)
        span = 2047 if activation_kind == "i16" else 31
        activations.append(int((state >> 8) % span) - (1023 if activation_kind == "i16" else 15))
    output = bytearray()
    for row in range(rows):
        acc = 0
        base = row * 512
        for k in range(512):
            acc += weights[base + k] * activations[k]
        output.extend(struct.pack(">i", acc))
    return crc(bytes(output))


def rate_prediction(median: float, low: float, high: float,
                    unit: str, amount: int) -> dict[str, object]:
    if unit == "MB/s":
        # SI MB/s, expressed in nominal CP0 Count ticks. These are projections,
        # not measurements; seconds need the physical Count calibration.
        t_low = amount * COUNT_HZ / (high * 1_000_000.0)
        t_high = amount * COUNT_HZ / (low * 1_000_000.0)
    else:
        t_low = amount * COUNT_HZ / (high * 1_000_000.0)
        t_high = amount * COUNT_HZ / (low * 1_000_000.0)
    return {
        "median": median,
        "p80_interval": [low, high],
        "unit": unit,
        "predicted_count_ticks_interval": [math.floor(t_low), math.ceil(t_high)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=Path, required=True,
                        help="linked z64 used to resolve the PI asset's actual ROM address")
    args = parser.parse_args()
    cases: list[dict[str, object]] = []

    def add(family: str, label: str, settings: dict[str, object],
            rate: dict[str, object], expected_crc: int,
            provenance: str, overlap_basis: str = "not applicable") -> None:
        cases.append({
            "id": len(cases),
            "family": family,
            "label": label,
            "settings": settings,
            "samples": SAMPLES,
            "expected_result_crc32": f"{expected_crc:08x}",
            "prediction": rate,
            "prediction_basis": provenance,
            "overlap_prediction": overlap_basis,
        })

    for size, (median, low, high) in RATES.items():
        for offset in (0, 8):
            expected_data = bytes(((i * 37 + (i >> 3) + 0xA5) & 0xFF)
                                  for i in range(offset, offset + size))
            for mode in ("solo", "pi_pwd5"):
                m, lo, hi = median, low, high
                provenance = "rsp_load_data effective service prediction from plan §5"
                overlap = "n/a"
                if mode == "pi_pwd5":
                    m, lo, hi = median * 0.96, low * 0.88, high * 1.02
                    provenance += "; contention factor 0.96 [0.88,1.02] from plan §5"
                    overlap = "under active 1 MiB PI DMA; must be observed in physical run"
                add("SP_DMA", f"sp_{size}_mod16_{offset}_{mode}", {
                    "bytes": size, "rdram_mod16": offset, "dmem_offset": 0,
                    "condition": mode, "pi_timing": [5, 5, 15, 1] if mode == "pi_pwd5" else None,
                }, rate_prediction(m, lo, hi, "MB/s", size), crc(expected_data), provenance, overlap)

    for size in (4096, 8192, 16384, 32768, 65536):
        cache_mode = "warm_4k" if size == 4096 else "cold_stream"
        passes = 64 if size == 4096 else 1
        for mode in ("solo", "pi_pwd5"):
            if size == 4096:
                m, lo, hi = (90.0, 40.0, 180.0)
                source = "plan §5 warmed 4 KiB cached pass"
            elif mode == "pi_pwd5":
                m, lo, hi = (20.0, 7.0, 58.0)
                source = "plan §5 64 KiB cold cached read during PI; extrapolated to this size"
            else:
                m, lo, hi = (20.0, 8.0, 55.0)
                source = "plan §5 64 KiB cold cached read; extrapolated to this size"
            add("CACHE", f"cache_{size}_{cache_mode}_{mode}", {
                "working_set_bytes": size, "mode": cache_mode,
                "condition": mode, "read_passes": passes,
                "pi_timing": [5, 5, 15, 1] if mode == "pi_pwd5" else None,
                "cold_stream_prediction_extrapolated": size not in (4096, 65536),
            }, rate_prediction(m, lo, hi, "MB/s", size * passes),
                cache_words_crc(size), source,
                "cached read with independent PI destination" if mode == "pi_pwd5" else "n/a")

    for weight_kind in ("i8", "i4"):
        for activation_kind in ("i8", "i16"):
            for rows in (64, 128):
                for cache_mode in ("warm_replay", "cold_weights"):
                    for mode in ("solo", "pi_pwd5"):
                        if weight_kind == "i8":
                            median, low, high = 13.0, 8.0, 20.0
                        else:
                            median, low, high = 9.0, 5.0, 15.0
                        provenance = (
                            f"task addition prediction from plan §5 ({weight_kind.upper()} GEMV); "
                            "inherited across shape, activation and cache mode"
                        )
                        overlap = "n/a"
                        if mode == "pi_pwd5":
                            provenance += "; PI case extrapolates cached CPU/PI pairwise overlap"
                            overlap = "under active 1 MiB PI DMA; must be observed in physical run"
                        macs = rows * 512
                        add("CPU_GEMV", f"gemv_{weight_kind}_{activation_kind}_{rows}_{cache_mode}_{mode}", {
                            "weight_format": weight_kind,
                            "activation_format": activation_kind,
                            "rows": rows, "columns": 512,
                            "cache_mode": cache_mode,
                            "condition": mode,
                            "pi_timing": [5, 5, 15, 1] if mode == "pi_pwd5" else None,
                        }, rate_prediction(median, low, high, "MMAC/s", macs),
                            gemv_crc(weight_kind, activation_kind, rows), provenance, overlap)

    asset = (HERE / "build" / "fsroot" / "probe_rom2_pi.bin").read_bytes()
    asset_base, source_offset, expected_pi_crc = pi_rom_layout(args.rom.read_bytes(), asset)
    manifest = {
        "manifest_schema": "tensor64_probe_rom2_run_manifest_v1",
        "task_id": "20261019-160634-8949",
        "lane": "H — Hardware & Execution",
        "prediction_freeze": {
            "state": "frozen before probe build/run",
            "source": "docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md §5",
            "count_clock_domain": "CP0 Count",
            "nominal_ticks_per_second": COUNT_HZ,
            "note": "Predicted ranges are engineering hypotheses; physical Count calibration is required for seconds conversion.",
        },
        "repetitions": {
            "measured_per_case": SAMPLES,
            "order": "deterministically shuffled separately within each repetition",
            "shuffle_seed": "0x20261019",
            "warmup": "one unrecorded execution per case before the five measured randomized repetitions",
        },
        "pi_stream": {
            "operation": "SummerCart64 ROM to disjoint RDRAM destination via PI DMA",
            "timing_profile": {"LAT": 5, "PWD": 5, "PGS": 15, "RLS": 1},
            "transfer_bytes": PI_BYTES,
            "asset_bytes": PI_ASSET_BYTES,
            "asset_sha256": pi_asset_sha256(),
            "expected_dma_crc32": f"{expected_pi_crc:08x}",
            "source_alignment": "runtime source advanced to next 64 KiB boundary",
            "completion": "poll PI_STATUS to idle; exact memcmp to a preloaded expected RDRAM image and CRC32; verify guard bytes",
        },
        "record_schema": {
            "extractor": "benchmarks/n64/extract_hardware_telemetry.py",
            "meta": "META,kind=probe_rom2,schema=1",
            "fields_after_tag": ["case_id", "sample", "start_count_hex", "issue_count_hex", "work_start_hex", "work_end_hex", "pi_end_hex", "result_crc32_hex", "pi_crc32_hex", "valid", "overlap_validated"],
        },
        "cases": cases,
        "case_count": len(cases),
        "record_count": len(cases) * SAMPLES,
        "rom": {
            "path": "benchmarks/n64/probe_rom2/build/t64_probe_rom2.z64",
            "sha256": "filled by build receipt after the native build",
        },
    }
    OUT.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"wrote {OUT} ({len(cases)} cases, {len(cases) * SAMPLES} records); "
        f"PI base={asset_base:#010x} offset={source_offset:#x} crc={expected_pi_crc:08x}"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Shared classification for SC64 SRAM capture and extractor outcomes."""

from __future__ import annotations

import re

SRAM_BYTES = 32768
ROM_BUILD_ID_RE = re.compile(r"t64rom1:[0-9a-f]{24}")


def classify_raw_sram(size: int | None) -> str:
    if size is None:
        return "missing"
    if size == SRAM_BYTES:
        return "exact"
    if size < SRAM_BYTES:
        return "truncated"
    return "oversized"


def classify_extractor(returncode: int | None, stderr: str = "") -> str:
    if returncode is None:
        return "not-run"
    if returncode == 3:
        return "salvage-only"
    if returncode != 0:
        return f"extractor-error-{returncode}"
    if "validated T64HW02 complete:" in stderr:
        return "validated-complete"
    if "validated T64HW02 partial checkpoint" in stderr:
        return "validated-partial"
    return "validated-unknown"


def extraction_is_validated(status: str) -> bool:
    """Return true only for recognized CRC-validated telemetry outcomes."""
    return status in {"validated-complete", "validated-partial"}


def rom_build_ids_from_bytes(data: bytes) -> set[str]:
    """Return all embedded Tensor64 ROM build IDs found in binary bytes."""
    text = data.decode("latin1", errors="ignore")
    return set(ROM_BUILD_ID_RE.findall(text))


def rom_build_ids_from_telemetry(text: str) -> set[str]:
    """Return all Tensor64 ROM build IDs reported by telemetry."""
    return set(ROM_BUILD_ID_RE.findall(text))


def rom_telemetry_association(
    rom_supplied: bool,
    *,
    rom_build_ids: set[str] | None = None,
    telemetry_build_ids: set[str] | None = None,
) -> dict[str, object]:
    """Describe what the bundle can actually prove about a supplied ROM."""
    if not rom_supplied:
        return {
            "rom_supplied": False,
            "verified": False,
            "method": None,
            "status": "not-supplied",
        }

    rom_ids = set(rom_build_ids or ())
    telemetry_ids = set(telemetry_build_ids or ())
    if len(rom_ids) == 1 and len(telemetry_ids) == 1:
        rom_id = next(iter(rom_ids))
        telemetry_id = next(iter(telemetry_ids))
        if rom_id == telemetry_id:
            return {
                "rom_supplied": True,
                "verified": True,
                "method": "embedded-rom-build-id-v1",
                "status": "verified",
                "rom_build_id": rom_id,
            }
        return {
            "rom_supplied": True,
            "verified": False,
            "method": "embedded-rom-build-id-v1",
            "status": "build-id-mismatch",
            "rom_build_id": rom_id,
            "telemetry_build_id": telemetry_id,
            "note": "Retained ROM and captured telemetry report different build IDs.",
        }

    if len(rom_ids) > 1 or len(telemetry_ids) > 1:
        return {
            "rom_supplied": True,
            "verified": False,
            "method": "embedded-rom-build-id-v1",
            "status": "build-id-ambiguous",
            "rom_build_ids": sorted(rom_ids),
            "telemetry_build_ids": sorted(telemetry_ids),
            "note": "A unique ROM-to-telemetry build ID could not be established.",
        }

    return {
        "rom_supplied": True,
        "verified": False,
        "method": None,
        "status": "user-supplied-unverified",
        "rom_build_ids": sorted(rom_ids),
        "telemetry_build_ids": sorted(telemetry_ids),
        "note": (
            "The retained ROM hash proves bundle-copy identity only; a matching "
            "embedded ROM build ID is not present in both ROM and telemetry."
        ),
    }

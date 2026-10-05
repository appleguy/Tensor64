#!/usr/bin/env python3
"""Shared classification for SC64 SRAM capture and extractor outcomes."""

from __future__ import annotations

SRAM_BYTES = 32768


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


def rom_telemetry_association(rom_supplied: bool) -> dict[str, object]:
    """Describe what the bundle can actually prove about a supplied ROM."""
    if not rom_supplied:
        return {
            "rom_supplied": False,
            "verified": False,
            "method": None,
            "status": "not-supplied",
        }
    return {
        "rom_supplied": True,
        "verified": False,
        "method": None,
        "status": "user-supplied-unverified",
        "note": (
            "The retained ROM hash proves bundle-copy identity only; current "
            "telemetry does not contain a ROM build fingerprint that binds the "
            "captured SRAM to that exact image."
        ),
    }

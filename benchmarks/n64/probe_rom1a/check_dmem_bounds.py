#!/usr/bin/env python3
"""Audit Probe ROM 1a RSP DMEM ranges against built ELF symbols.

The manifest supplies the frozen case table. Symbol addresses come from the
two assembled RSP ELFs, so the audit checks the linked DMEM layout rather than
only repeating source constants. The libdragon queue prefix is bounded by
RSPQ_DMEM_BUFFER, RSPQ_INTERNAL_COMMAND_TABLE, and _ovl_data_start.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_MANIFEST = HERE / "manifest.json"
DEFAULT_NM = os.environ.get("T64_MIPS_NM") or shutil.which("mips64-elf-nm")
DMEM_BYTES = 0x1000
RSPQ_DMEM_BUFFER_BYTES = 0x100


class AuditError(ValueError):
    """Raised when a built DMEM layout violates a buffer boundary."""


def read_nm_symbols(elf: Path, nm: str | None = None) -> dict[str, int]:
    """Read address symbols from a built RSP ELF using GNU nm."""
    nm = nm or DEFAULT_NM
    if not nm:
        raise AuditError("mips64-elf-nm is required; set T64_MIPS_NM")
    result = subprocess.run([nm, "-n", str(elf)], check=True, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    symbols: dict[str, int] = {}
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) == 3 and re.fullmatch(r"[0-9A-Fa-f]+", fields[0]):
            symbols[fields[2]] = int(fields[0], 16)
    if not symbols:
        raise AuditError(f"no address symbols found in {elf}")
    return symbols


def frozen_cases(manifest_path: Path = DEFAULT_MANIFEST) -> list[dict[str, Any]]:
    """Expand frozen manifest predictions into per-case transfer sizes."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    shapes = {
        f"{shape['rows']}x{shape['cols']}": shape
        for shape in data["scope"]["shapes"]
    }
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for prediction in data["predictions"]:
        case_id = prediction["case_id"]
        if case_id in seen:
            raise AuditError(f"duplicate manifest case {case_id}")
        seen.add(case_id)
        match = re.fullmatch(r"(.+)_([0-9]+x[0-9]+)", case_id)
        if not match or match.group(2) not in shapes:
            raise AuditError(f"case is not in the frozen shape table: {case_id}")
        stem, shape_name = match.groups()
        if stem == "control_grouped":
            kind, k = "grouped_int4", 1
        elif stem == "row_scale":
            kind, k = "signed_int4", 1
        elif stem == "int2_signed":
            kind, k = "signed_int2", 1
        else:
            batch = re.fullmatch(r"batchk([0-9]+)", stem)
            if not batch:
                raise AuditError(f"unknown case type in frozen table: {case_id}")
            kind, k = "grouped_int4", int(batch.group(1))
        if k not in (1, 2, 4, 8):
            raise AuditError(f"unsupported k={k} in frozen table: {case_id}")
        cases.append({"id": case_id, "kind": kind, "k": k,
                      **shapes[shape_name]})
    if len(cases) != 12:
        raise AuditError(f"expected 12 frozen cases; found {len(cases)}")
    return cases


def _offset(symbols: dict[str, int], name: str, data_start: int) -> int:
    try:
        return symbols[name] - data_start
    except KeyError as exc:
        raise AuditError(f"RSP ELF is missing required symbol {name}") from exc


def _check_range(label: str, start: int, length: int, buffer_start: int,
                 buffer_end: int, overlay_start: int, overlay_end: int,
                 saved_start: int | None = None,
                 saved_end: int | None = None) -> None:
    end = start + length
    if length < 0 or start < buffer_start or end > buffer_end:
        raise AuditError(
            f"{label} [{start:#x},{end:#x}) exceeds buffer "
            f"[{buffer_start:#x},{buffer_end:#x})")
    if start < overlay_start or end > overlay_end:
        raise AuditError(
            f"{label} [{start:#x},{end:#x}) exceeds overlay data "
            f"[{overlay_start:#x},{overlay_end:#x})")
    if saved_start is not None and (start < saved_start or end > int(saved_end)):
        raise AuditError(
            f"{label} [{start:#x},{end:#x}) exceeds saved state "
            f"[{saved_start:#x},{int(saved_end):#x})")


def _layout(symbols: dict[str, int], *, state_start_name: str,
            state_end_name: str) -> dict[str, int]:
    try:
        data_start = symbols["_data_start"]
        data_end = symbols["_data_end"]
    except KeyError as exc:
        raise AuditError(f"RSP ELF is missing required symbol {exc.args[0]}") from exc
    queue_start = _offset(symbols, "RSPQ_DMEM_BUFFER", data_start)
    command_table = _offset(symbols, "RSPQ_INTERNAL_COMMAND_TABLE", data_start)
    overlay_start = _offset(symbols, "_ovl_data_start", data_start)
    overlay_end = data_end - data_start
    saved_start = _offset(symbols, state_start_name, data_start)
    saved_end = _offset(symbols, state_end_name, data_start)
    if queue_start < 0 or queue_start + RSPQ_DMEM_BUFFER_BYTES != command_table:
        raise AuditError("RSPQ DMEM command buffer symbol span changed")
    if command_table > overlay_start:
        raise AuditError("RSPQ command table overlaps overlay data")
    if overlay_start < command_table or overlay_end > DMEM_BYTES:
        raise AuditError(
            f"overlay data [{overlay_start:#x},{overlay_end:#x}) is outside DMEM")
    if not overlay_start <= saved_start <= saved_end <= overlay_end:
        raise AuditError(
            f"saved state [{saved_start:#x},{saved_end:#x}) is outside overlay data")
    return {"data_start": data_start, "overlay_start": overlay_start,
            "overlay_end": overlay_end, "saved_start": saved_start,
            "saved_end": saved_end, "queue_start": queue_start,
            "queue_end": overlay_start, "command_table": command_table}


def check_probe_symbols(symbols: dict[str, int], cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Check probe-overlay DMAs, vector/scalar stores, and case dimensions."""
    layout = _layout(symbols, state_start_name="_RSPQ_SAVED_STATE_START",
                     state_end_name="_RSPQ_SAVED_STATE_END")
    base = layout["data_start"]
    off = lambda name: _offset(symbols, name, base)
    if off("P_STATE") != layout["saved_start"]:
        raise AuditError("P_STATE does not start at the ELF saved-state symbol")

    names = ("P_ACT_BUF", "P_PACK_BUF", "P_DENSE_BUF", "P_OUT_BUF",
             "P_CANARY_BUF", "P_CONST_DATA", "_RSPQ_SAVED_STATE_END")
    points = {name: off(name) for name in names}
    expected = {
        "P_ACT_BUF": layout["saved_start"],
        "P_PACK_BUF": points["P_ACT_BUF"] + 0x400,
        "P_DENSE_BUF": points["P_PACK_BUF"] + 0x100,
        "P_OUT_BUF": points["P_DENSE_BUF"] + 0x400,
        "P_CANARY_BUF": points["P_OUT_BUF"] + 0x110,
        "_RSPQ_SAVED_STATE_END": points["P_CANARY_BUF"] + 0x10,
    }
    for name, address in expected.items():
        if points[name] != address:
            raise AuditError(f"{name} at {points[name]:#x}, expected {address:#x}")
    if points["P_CONST_DATA"] != points["_RSPQ_SAVED_STATE_END"]:
        raise AuditError("P_CONST_DATA must follow the saved-state buffers")

    buffers = {
        "activations": (points["P_ACT_BUF"], points["P_PACK_BUF"]),
        "packed weights": (points["P_PACK_BUF"], points["P_DENSE_BUF"]),
        "decoded weights": (points["P_DENSE_BUF"], points["P_OUT_BUF"]),
        "outputs and status": (points["P_OUT_BUF"], points["P_CANARY_BUF"]),
        "canary": (points["P_CANARY_BUF"], points["_RSPQ_SAVED_STATE_END"]),
        "constants": (points["P_CONST_DATA"], layout["overlay_end"]),
    }
    checked_ranges = 0
    max_dma = {"activation": 0, "packed_weights": 0, "output": 0}
    for case in cases:
        k = int(case["k"])
        activation_bytes = k * 128
        weight_bytes = 128 if case["kind"] == "signed_int2" else 256
        # DMAOut uses an encoded width of k*32+7 (width-1), so its byte
        # count includes the 8-byte status word: k*32+8.
        output_bytes = k * 32 + 8
        for label, start, length, buffer_name in (
            (f"{case['id']} activation DMA", points["P_ACT_BUF"],
             activation_bytes, "activations"),
            (f"{case['id']} weight DMA", points["P_PACK_BUF"],
             weight_bytes, "packed weights"),
            (f"{case['id']} output DMA", points["P_OUT_BUF"],
             output_bytes, "outputs and status"),
            (f"{case['id']} decode vector stores", points["P_DENSE_BUF"],
             0x400, "decoded weights"),
            (f"{case['id']} output vector stores", points["P_OUT_BUF"],
             k * 32, "outputs and status"),
            (f"{case['id']} output status stores", points["P_OUT_BUF"] + k * 32,
             8, "outputs and status"),
            (f"{case['id']} canary stores", points["P_CANARY_BUF"],
             16, "canary"),
            (f"{case['id']} constant vector loads", points["P_CONST_DATA"],
             64, "constants"),
        ):
            buffer_start, buffer_end = buffers[buffer_name]
            _check_range(label, start, length, buffer_start, buffer_end,
                         layout["overlay_start"], layout["overlay_end"],
                         layout["saved_start"] if buffer_name != "constants" else None,
                         layout["saved_end"] if buffer_name != "constants" else None)
            checked_ranges += 1
        max_dma["activation"] = max(max_dma["activation"], activation_bytes)
        max_dma["packed_weights"] = max(max_dma["packed_weights"], weight_bytes)
        max_dma["output"] = max(max_dma["output"], output_bytes)

    return {"overlay_dmem": [layout["overlay_start"], layout["overlay_end"]],
            "rspq_reserved_dmem": [0, layout["queue_end"]],
            "saved_state_dmem": [layout["saved_start"], layout["saved_end"]],
            "case_count": len(cases), "checked_ranges": checked_ranges,
            "max_dma_bytes": max_dma}


def _scaled_macros(source: Path) -> dict[str, int]:
    text = source.read_text(encoding="utf-8")
    pattern = re.compile(
        r"^#define\s+(GV_[A-Z0-9_]+)\s+\(%lo\(GV_STATE\)\s*\+\s*(0x[0-9A-Fa-f]+)\)",
        re.MULTILINE)
    return {name: int(value, 16) for name, value in pattern.findall(text)}


def check_scaled_symbols(symbols: dict[str, int], cases: list[dict[str, Any]],
                         source: Path = ROOT / "benchmarks/n64/kernels/rsp_scaled_i4.S") -> dict[str, Any]:
    """Check the promoted control overlay ranges used by the control cases."""
    layout = _layout(symbols, state_start_name="_RSPQ_SAVED_STATE_START",
                     state_end_name="_RSPQ_SAVED_STATE_END")
    base = layout["data_start"]
    off = lambda name: _offset(symbols, name, base)
    state = off("GV_STATE")
    state_size = layout["saved_end"] - state
    if state != layout["saved_start"] or state_size != 0xD10:
        raise AuditError("scaled-kernel saved state no longer matches its 0xD10 layout")
    macros = _scaled_macros(source)
    required = {"GV_ACT": 0x000, "GV_W0": 0x400, "GV_W1": 0x800,
                "GV_OUT": 0xC00, "GV_CACHE_META": 0xC80,
                "GV_CACHE_SUMS": 0xCC0, "GV_PARAM": 0xCE0}
    for name, value in required.items():
        if macros.get(name) != value:
            raise AuditError(f"{name} offset is {macros.get(name)!r}; expected {value:#x}")
    const_start = off("GV_CONST_DATA")
    if const_start != layout["saved_end"] or layout["overlay_end"] - const_start != 0x50:
        raise AuditError("scaled-kernel constants are not the 80-byte tail of overlay data")
    buffers = {
        "activation cache": (state + 0x000, state + 0x400),
        "weight ping": (state + 0x400, state + 0x800),
        "weight pong": (state + 0x800, state + 0xC00),
        "output tile": (state + 0xC00, state + 0xC80),
        "scale cache": (state + 0xC80, state + 0xCC0),
        "sum cache": (state + 0xCC0, state + 0xCE0),
        "parameters": (state + 0xCE0, layout["saved_end"]),
        "constants": (const_start, layout["overlay_end"]),
    }
    checked_ranges = 0
    max_activation = max_scale = max_sums = max_rows = 0
    control_cases = [case for case in cases if case["id"].startswith("control_grouped_")]
    for case in control_cases:
        groups = int(case["groups"])
        rows = int(case["rows"])
        ranges = (
            ("activation cache DMA", *buffers["activation cache"], groups * 128),
            ("weight ping DMA", *buffers["weight ping"], 1024),
            ("weight pong DMA", *buffers["weight pong"], 1024),
            ("scale cache 2D DMA", *buffers["scale cache"], groups * 8),
            ("sum cache DMA", *buffers["sum cache"], groups * 4),
            ("output vector stores and DMA", *buffers["output tile"], 128),
            ("parameter scalar stores", *buffers["parameters"], 36),
            ("constant vector loads", *buffers["constants"], 64),
        )
        for label, start, end, length in ranges:
            _check_range(f"{case['id']} {label}", start, length, start, end,
                         layout["overlay_start"], layout["overlay_end"],
                         layout["saved_start"] if label != "constant vector loads" else None,
                         layout["saved_end"] if label != "constant vector loads" else None)
            checked_ranges += 1
        chunks = rows // 32
        if chunks * 128 != rows * 4:
            raise AuditError(f"{case['id']} output chunks do not cover exactly rows*4 bytes")
        max_rows = max(max_rows, rows)
        max_activation = max(max_activation, groups * 128)
        max_scale = max(max_scale, groups * 8)
        max_sums = max(max_sums, groups * 4)
    return {"overlay_dmem": [layout["overlay_start"], layout["overlay_end"]],
            "rspq_reserved_dmem": [0, layout["queue_end"]],
            "saved_state_dmem": [layout["saved_start"], layout["saved_end"]],
            "control_case_count": len(control_cases), "checked_ranges": checked_ranges,
            "max_activation_dma_bytes": max_activation,
            "max_scale_dma_bytes": max_scale,
            "max_sum_dma_bytes": max_sums,
            "max_rows": max_rows}


def audit(probe_elf: Path, scaled_elf: Path, manifest: Path,
          nm: str | None = None) -> dict[str, Any]:
    cases = frozen_cases(manifest)
    return {
        "probe": check_probe_symbols(read_nm_symbols(probe_elf, nm), cases),
        "scaled_control": check_scaled_symbols(read_nm_symbols(scaled_elf, nm), cases),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-elf", type=Path,
                        default=Path(os.environ["T64_PROBE_ROM1A_RSP_ELF"])
                        if os.environ.get("T64_PROBE_ROM1A_RSP_ELF") else None)
    parser.add_argument("--scaled-elf", type=Path,
                        default=Path(os.environ["T64_PROBE_ROM1A_SCALED_RSP_ELF"])
                        if os.environ.get("T64_PROBE_ROM1A_SCALED_RSP_ELF") else None)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--nm", default=DEFAULT_NM)
    args = parser.parse_args()
    if not args.probe_elf or not args.scaled_elf:
        parser.error("provide --probe-elf and --scaled-elf (or set their T64_*_ELF variables)")
    print(json.dumps(audit(args.probe_elf, args.scaled_elf, args.manifest, args.nm),
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

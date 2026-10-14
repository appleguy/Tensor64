#!/usr/bin/env python3
"""Strict local verifier for resident recurrent block v1 raw SRAM captures.

The report preserves guest CP0 Count values as raw ticks.  The build manifest
and SRAM envelope do not establish an externally calibrated clock or held-out
throughput result, and this verifier does not claim either.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.verify_grouped_stream_physical import (  # noqa: E402
    attributes,
    as_uint,
    read_crc_checked_payload,
)

ROM_MAGIC = bytes.fromhex("801f0705")
ROM_COUNTRY = b"NZL"
ROM_COUNTRY_OFFSET = 0x3B
ROM_BUILD_ID_RE = re.compile(r"^t64rom1:rb1[0-9a-f]{20}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
U32_MAX = (1 << 32) - 1
U32_HALF = 1 << 31
RDRAM_BYTES = 8 * 1024 * 1024
NOMINAL_TICKS_PER_SECOND = 46_875_000
EXPECTED_SCHEMA = "resident_recurrent_block_v1"
BUILD_SCHEMA = "tensor64-resident-block-build-v1"

BLOCK_STAGES = (
    "rms_attn", "q", "k", "v", "rope", "kv_store", "attention",
    "o", "residual_attn", "rms_ffn", "gate", "up", "swiglu", "down",
    "residual_ffn",
)
HEAD_STAGES = ("rms_head", "head_rank", "head_vocab")
STAGE_KEYS = {"loop", "stage", "start", "end", "ticks"}
TOTAL_KEYS = {"scope", "start", "end", "ticks"}
LINEAR_KEYS = {
    "scope", "calls", "macs", "quant_ticks", "cache_ticks", "rsp_ticks",
    "scale_ticks",
}
COMPARE_KEYS = {
    "scope", "elements", "bit_exact", "first_bad", "actual_crc",
    "reference_crc",
}
HEAP_KEYS = {
    "heap_total_bytes", "heap_peak_used_bytes", "heap_min_remaining_bytes",
    "nonheap_reserved_bytes", "rdram_accounted_highwater_bytes", "samples",
    "instrumentation",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_input(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be an existing regular file, not a symlink")


def _rows_exact(rows: list[str], prefix: str, count: int) -> list[dict[str, str]]:
    found = [row for row in rows if row.startswith(prefix)]
    if len(found) != count:
        raise ValueError(f"expected exactly {count} {prefix} records; found {len(found)}")
    return [attributes(row, prefix) for row in found]


def _keys(record: dict[str, str], expected: set[str], label: str) -> None:
    if set(record) != expected:
        missing = sorted(expected - set(record))
        extra = sorted(set(record) - expected)
        raise ValueError(f"{label} fields differ (missing={missing}, extra={extra})")


def _uint(record: dict[str, str], key: str, label: str) -> int:
    try:
        value = as_uint(record, key)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{label}.{key} is not an unsigned integer") from exc
    if value > U32_MAX:
        raise ValueError(f"{label}.{key} exceeds the guest's 32-bit counter width")
    return value


def _interval(record: dict[str, str], label: str) -> dict[str, int]:
    start = _uint(record, "start", label)
    end = _uint(record, "end", label)
    ticks = _uint(record, "ticks", label)
    delta = (end - start) & U32_MAX
    if ticks == 0 or ticks >= U32_HALF or delta != ticks:
        raise ValueError(f"{label} has inconsistent or ambiguous wrap-safe timing")
    return {"start": start, "end": end, "ticks": ticks}


def _contained_offset(start: int, outer_start: int, outer_ticks: int,
                      ticks: int, label: str) -> int:
    offset = (start - outer_start) & U32_MAX
    if offset >= U32_HALF or offset + ticks > outer_ticks:
        raise ValueError(f"{label} is outside its enclosing total interval")
    return offset


def _crc32_field(record: dict[str, str], key: str, label: str) -> int:
    value = record.get(key, "")
    if not re.fullmatch(r"[0-9a-fA-F]{8}", value):
        raise ValueError(f"{label}.{key} must be exactly eight hexadecimal digits")
    return int(value, 16)


def _allowed_rows(rows: list[str]) -> None:
    prefixes = (
        "META,rom_build_id=", "META,schema=", "T64BENCH,START,",
        "T64BENCH,RB_SETUP,", "T64BENCH,RB_STAGE,", "T64BENCH,RB_TOTAL,",
        "T64BENCH,RB_LINEAR,", "T64BENCH,RB_COMPARE,", "T64BENCH,RB_HEAP,",
        "T64BENCH,RB_GUARDS,", "T64BENCH,RESIDENT_BLOCK_DONE,",
        "STATUS,resident_recurrent_block,",
    )
    for row in rows:
        if row.startswith(("ERROR,", "T64HW,TRUNCATED", "T64BENCH,RB_FAIL,")):
            raise ValueError("guest reported an error, failure, or truncated telemetry")
        if not row.startswith(prefixes):
            raise ValueError(f"unexpected telemetry record: {row[:80]!r}")


def _verify_manifest(meta: dict[str, Any], rom: Path,
                     elf: Path | None) -> tuple[str, str]:
    if meta.get("schema") != BUILD_SCHEMA:
        raise ValueError("build manifest schema is not tensor64-resident-block-build-v1")
    build_id = meta.get("rom_build_id")
    if not isinstance(build_id, str) or not ROM_BUILD_ID_RE.fullmatch(build_id):
        raise ValueError("manifest build ID is not a resident-block t64rom1:rb1 ID")
    if (meta.get("physical_upload_performed") is not False
            or meta.get("physical_measurement_taken") is not False
            or meta.get("synthetic_weights") is not True
            or meta.get("console_timing_verified") is not False):
        raise ValueError("manifest build-only/synthetic scope flags are invalid")

    rom_sha = meta.get("rom_sha256")
    if not isinstance(rom_sha, str) or not SHA256_RE.fullmatch(rom_sha):
        raise ValueError("manifest ROM SHA-256 is malformed")
    if _sha256(rom) != rom_sha:
        raise ValueError("ROM SHA-256 does not match the build manifest")
    rom_bytes = meta.get("rom_bytes")
    if not isinstance(rom_bytes, int) or isinstance(rom_bytes, bool) or rom_bytes != rom.stat().st_size:
        raise ValueError("ROM byte count does not match the build manifest")
    if rom_bytes <= 0 or rom_bytes > 64 * 1024 * 1024:
        raise ValueError("ROM size is outside the supported cartridge image range")

    sources = meta.get("source_sha256")
    fingerprint = meta.get("source_fingerprint")
    if (not isinstance(sources, dict) or not sources
            or any(not isinstance(k, str) or not isinstance(v, str)
                   or not SHA256_RE.fullmatch(v) for k, v in sources.items())
            or not isinstance(fingerprint, str) or not SHA256_RE.fullmatch(fingerprint)):
        raise ValueError("manifest source hash inventory/fingerprint is malformed")
    actual_fingerprint = hashlib.sha256(
        json.dumps(sources, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if actual_fingerprint != fingerprint:
        raise ValueError("manifest source fingerprint does not bind its source hashes")
    if build_id != "t64rom1:rb1" + fingerprint[:20]:
        raise ValueError("ROM build ID does not derive from the pinned source fingerprint")

    commit = meta.get("commit_sha")
    if not isinstance(commit, str) or not SHA1_RE.fullmatch(commit):
        raise ValueError("manifest commit SHA is malformed")
    rom_data = rom.read_bytes()
    if (rom_data[:4] != ROM_MAGIC
            or rom_data[ROM_COUNTRY_OFFSET:ROM_COUNTRY_OFFSET + 3] != ROM_COUNTRY
            or rom_data.count(build_id.encode("ascii")) != 1):
        raise ValueError("ROM header or unique embedded build ID is invalid")

    elf_sha = meta.get("elf_sha256")
    if not isinstance(elf_sha, str) or not SHA256_RE.fullmatch(elf_sha):
        raise ValueError("manifest ELF SHA-256 is malformed")
    if elf is not None:
        _require_input(elf, "ELF")
        if _sha256(elf) != elf_sha:
            raise ValueError("ELF SHA-256 does not match the build manifest")
    return build_id, rom_sha


def _verify_setup(rows: list[str]) -> dict[str, str]:
    setup = _rows_exact(rows, "T64BENCH,RB_SETUP,", 1)[0]
    expected = {
        "d": 512, "q_heads": 8, "kv_heads": 2, "head_dim": 64,
        "ffn": 1024, "ctx": 128, "physical_layers": 1, "loops": 4,
        "kv_histories": 4, "kv_bits": 8, "kv_share_loops": 0,
        "tile_rows": 8, "tile_cols": 64, "head_rank": 128, "vocab": 8192,
        "seed": 0x64B10C01, "pi_weight_bytes": 0,
    }
    _keys(setup, set(expected) | {"attention_backend"}, "RB_SETUP")
    for key, value in expected.items():
        if _uint(setup, key, "RB_SETUP") != value:
            raise ValueError(f"RB_SETUP.{key} differs from the required v1 geometry")
    if setup["attention_backend"] != "cpu":
        raise ValueError("RB_SETUP.attention_backend must be cpu")
    return setup


def _verify_start(rows: list[str], header_clock: int) -> dict[str, str]:
    start = _rows_exact(rows, "T64BENCH,START,", 1)[0]
    _keys(start, {"rdram_bytes", "expansion_pak", "ticks_per_sec"}, "START")
    if (_uint(start, "rdram_bytes", "START") != RDRAM_BYTES
            or _uint(start, "expansion_pak", "START") != 1
            or _uint(start, "ticks_per_sec", "START") != NOMINAL_TICKS_PER_SECOND
            or header_clock != NOMINAL_TICKS_PER_SECOND
            or _uint(start, "ticks_per_sec", "START") != header_clock):
        raise ValueError("START must report 8 MiB, Expansion Pak, and header-matched nominal clock")
    return start


def _verify_totals_and_stages(rows: list[str]) -> tuple[dict[str, dict[str, int]], list[dict[str, Any]]]:
    total_rows = _rows_exact(rows, "T64BENCH,RB_TOTAL,", 2)
    totals: dict[str, dict[str, int]] = {}
    total_order: list[str] = []
    for record in total_rows:
        _keys(record, TOTAL_KEYS, "RB_TOTAL")
        scope = record["scope"]
        if scope not in ("block", "head") or scope in totals:
            raise ValueError("RB_TOTAL scope is missing, duplicate, or unexpected")
        total_order.append(scope)
        totals[scope] = _interval(record, f"RB_TOTAL[{scope}]")
    if set(totals) != {"block", "head"} or total_order != ["block", "head"]:
        raise ValueError("RB_TOTAL block/head pair is incomplete or misordered")

    block_start = totals["block"]["start"]
    head_offset = (totals["head"]["start"] - block_start) & U32_MAX
    if (head_offset >= U32_HALF or head_offset < totals["block"]["ticks"]
            or head_offset + totals["head"]["ticks"] >= U32_HALF):
        raise ValueError("block/head total intervals overlap or are ambiguously ordered")

    expected = [(loop, name) for loop in range(4) for name in BLOCK_STAGES]
    expected += [(4, name) for name in HEAD_STAGES]
    stage_rows = _rows_exact(rows, "T64BENCH,RB_STAGE,", len(expected))
    stage_output: list[dict[str, Any]] = []
    last_end_by_scope = {"block": 0, "head": 0}
    for index, (record, (loop_expected, name_expected)) in enumerate(zip(stage_rows, expected)):
        _keys(record, STAGE_KEYS, "RB_STAGE")
        loop = _uint(record, "loop", f"RB_STAGE[{index}]")
        if loop != loop_expected or record["stage"] != name_expected:
            raise ValueError(f"RB_STAGE order/name mismatch at row {index}")
        interval = _interval(record, f"RB_STAGE[{index}]")
        scope = "block" if loop < 4 else "head"
        offset = _contained_offset(
            interval["start"], totals[scope]["start"], totals[scope]["ticks"],
            interval["ticks"], f"RB_STAGE[{index}]",
        )
        if offset < last_end_by_scope[scope]:
            raise ValueError(f"RB_STAGE[{index}] overlaps or precedes the prior stage")
        last_end_by_scope[scope] = offset + interval["ticks"]
        stage_output.append({"loop": loop, "stage": name_expected,
                             **interval, "offset_from_total_start": offset})
    return totals, stage_output


def _verify_linear(rows: list[str], totals: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    expected = {"block": (28, 8_912_896), "head": (2, 1_114_112)}
    output: dict[str, dict[str, int]] = {}
    for record in _rows_exact(rows, "T64BENCH,RB_LINEAR,", 2):
        _keys(record, LINEAR_KEYS, "RB_LINEAR")
        scope = record["scope"]
        if scope not in expected or scope in output:
            raise ValueError("RB_LINEAR scope is missing, duplicate, or unexpected")
        calls, macs = expected[scope]
        values = {key: _uint(record, key, f"RB_LINEAR[{scope}]")
                  for key in LINEAR_KEYS - {"scope"}}
        if values["calls"] != calls or values["macs"] != macs:
            raise ValueError(f"RB_LINEAR[{scope}] calls/MACs differ from v1 geometry")
        component_ticks = sum(values[k] for k in
                              ("quant_ticks", "cache_ticks", "rsp_ticks", "scale_ticks"))
        if component_ticks > totals[scope]["ticks"]:
            raise ValueError(f"RB_LINEAR[{scope}] component ticks exceed enclosing total")
        output[scope] = values
    if set(output) != set(expected):
        raise ValueError("RB_LINEAR block/head pair is incomplete")
    return output


def _verify_compare(rows: list[str]) -> dict[str, dict[str, Any]]:
    expected_elements = {"block": 512, "head": 8192}
    output: dict[str, dict[str, Any]] = {}
    for record in _rows_exact(rows, "T64BENCH,RB_COMPARE,", 2):
        _keys(record, COMPARE_KEYS, "RB_COMPARE")
        scope = record["scope"]
        if scope not in expected_elements or scope in output:
            raise ValueError("RB_COMPARE scope is missing, duplicate, or unexpected")
        if (_uint(record, "elements", f"RB_COMPARE[{scope}]") != expected_elements[scope]
                or _uint(record, "bit_exact", f"RB_COMPARE[{scope}]") != 1
                or _uint(record, "first_bad", f"RB_COMPARE[{scope}]") != 0):
            raise ValueError(f"RB_COMPARE[{scope}] failed bit-exact output contract")
        actual = _crc32_field(record, "actual_crc", f"RB_COMPARE[{scope}]")
        reference = _crc32_field(record, "reference_crc", f"RB_COMPARE[{scope}]")
        if actual == 0 or reference == 0 or actual != reference:
            raise ValueError(f"RB_COMPARE[{scope}] CRCs are zero or disagree")
        output[scope] = {"elements": expected_elements[scope], "bit_exact": 1,
                         "first_bad": 0, "actual_crc": f"{actual:08x}",
                         "reference_crc": f"{reference:08x}"}
    if set(output) != set(expected_elements):
        raise ValueError("RB_COMPARE block/head pair is incomplete")
    return output


def _verify_heap(rows: list[str]) -> dict[str, Any]:
    heap = _rows_exact(rows, "T64BENCH,RB_HEAP,", 1)[0]
    _keys(heap, HEAP_KEYS, "RB_HEAP")
    values = {key: _uint(heap, key, "RB_HEAP") for key in HEAP_KEYS - {"instrumentation"}}
    total = values["heap_total_bytes"]
    peak = values["heap_peak_used_bytes"]
    remaining = values["heap_min_remaining_bytes"]
    nonheap = values["nonheap_reserved_bytes"]
    highwater = values["rdram_accounted_highwater_bytes"]
    if (not 0 < total <= RDRAM_BYTES or peak >= total
            or remaining != total - peak
            or nonheap != RDRAM_BYTES - total
            or highwater != nonheap + peak
            or highwater >= RDRAM_BYTES
            or values["samples"] < 67
            or heap["instrumentation"] != "post_stage"):
        raise ValueError("RB_HEAP accounting/sampling contract is invalid")
    return {**values, "instrumentation": heap["instrumentation"]}


def verify(sram: Path, rom: Path, manifest: Path,
           elf: Path | None = None) -> dict[str, Any]:
    for path, label in ((sram, "SRAM"), (rom, "ROM"), (manifest, "manifest")):
        _require_input(path, label)
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("build manifest must contain a JSON object")
    build_id, rom_sha = _verify_manifest(meta, rom, elf)

    raw = sram.read_bytes()
    payload, envelope = read_crc_checked_payload(raw)
    if envelope["trailer_layout"] != 2:
        raise ValueError("unsupported telemetry trailer layout; resident block requires v2")
    rows = payload.splitlines()
    _allowed_rows(rows)
    schema_rows = [row for row in rows if row.startswith("META,schema=")]
    if schema_rows != ["META,schema=" + EXPECTED_SCHEMA]:
        raise ValueError("missing or duplicate resident block telemetry schema")
    build_rows = [row for row in rows if row.startswith("META,rom_build_id=")]
    if len(build_rows) != 1:
        raise ValueError("missing or duplicate guest build ID")
    guest_build_id = build_rows[0].split("=", 1)[1]
    if guest_build_id != build_id:
        raise ValueError("guest build ID differs from the ROM/build manifest")

    start = _verify_start(rows, envelope["ticks_per_second"])
    setup = _verify_setup(rows)
    totals, stages = _verify_totals_and_stages(rows)
    linear = _verify_linear(rows, totals)
    comparisons = _verify_compare(rows)
    heap = _verify_heap(rows)

    guards = _rows_exact(rows, "T64BENCH,RB_GUARDS,", 1)[0]
    _keys(guards, {"passed"}, "RB_GUARDS")
    if _uint(guards, "passed", "RB_GUARDS") != 1:
        raise ValueError("RB_GUARDS did not pass")
    status_rows = [row for row in rows
                   if row.startswith("STATUS,resident_recurrent_block,")]
    if status_rows != ["STATUS,resident_recurrent_block,passed"]:
        raise ValueError("resident block terminal STATUS missing or not passed")
    done_rows = [row for row in rows
                 if row.startswith("T64BENCH,RESIDENT_BLOCK_DONE,")]
    if done_rows != ["T64BENCH,RESIDENT_BLOCK_DONE,1"]:
        raise ValueError("resident block terminal DONE marker is invalid")

    return {
        "schema": "t64-resident-block-physical-sram-strict-v1",
        "status": "accepted_strict_local_schema",
        "rom_build_id": build_id,
        "rom_sha256": rom_sha,
        "rom_bytes": meta["rom_bytes"],
        "commit_sha": meta["commit_sha"],
        "source_fingerprint": meta["source_fingerprint"],
        "elf_sha256_checked": elf is not None,
        "elf_sha256": meta["elf_sha256"] if elf is not None else None,
        "sram_sha256": _sha256(sram),
        "sram_payload_crc32": envelope["sram_payload_crc32"],
        "sram_payload_bytes": envelope["sram_payload_bytes"],
        "sram_sequence": envelope["sram_sequence"],
        "ticks_per_second_nominal": envelope["ticks_per_second"],
        "timing_class": "raw_guest_CP0_Count_ticks_nominal_clock",
        "heldout_calibrated_throughput_claimed": False,
        "external_physical_capture_provenance_required": True,
        "synthetic_weights": True,
        "scope": {"d": 512, "loops": 4, "ctx": 128, "head_rank": 128,
                  "vocab": 8192, "attention_backend": "cpu",
                  "pi_weight_bytes": 0},
        "totals_raw_ticks": totals,
        "linear_raw_counts_and_ticks": linear,
        "stage_rows_raw_ticks": stages,
        "comparisons": comparisons,
        "heap": heap,
        "guard_check_passed": True,
        "terminal_status_passed": True,
        "raw_sram_state": envelope["sram_state"],
        "header_trailer_layout": envelope["trailer_layout"],
        "start": {key: _uint(start, key, "START") for key in
                  ("rdram_bytes", "expansion_pak", "ticks_per_sec")},
        "setup": setup,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sram", required=True, type=Path)
    parser.add_argument("--rom", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--elf", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        raise SystemExit("strict report is create-only; output already exists")
    try:
        report = verify(args.sram, args.rom, args.manifest, args.elf)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise SystemExit(f"resident block SRAM rejected: {exc}") from exc
    print(json.dumps({
        "status": report["status"],
        "rom_build_id": report["rom_build_id"],
        "sram_sha256": report["sram_sha256"],
        "block_ticks": report["totals_raw_ticks"]["block"]["ticks"],
        "head_ticks": report["totals_raw_ticks"]["head"]["ticks"],
        "stage_rows": len(report["stage_rows_raw_ticks"]),
        "timing_class": report["timing_class"],
        "heldout_calibrated_throughput_claimed": False,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

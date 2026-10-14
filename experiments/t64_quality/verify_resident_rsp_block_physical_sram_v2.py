#!/usr/bin/env python3
"""Strict local verifier for resident RSP block v2 raw-SRAM captures.

The report preserves guest CP0 Count values and provides only a nominal-clock
display conversion. Synthetic weights and build provenance do not establish
that this ROM was uploaded to, or measured on, a physical console.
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
    as_uint,
    attributes,
    read_crc_checked_payload,
)

ROM_MAGIC = bytes.fromhex("801f0705")
ROM_COUNTRY = b"NZL"
ROM_COUNTRY_OFFSET = 0x3B
ROM_BUILD_ID_RE = re.compile(r"^t64rom1:rb2[0-9a-f]{20}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
U32_MAX = (1 << 32) - 1
U32_HALF = 1 << 31
RDRAM_BYTES = 8 * 1024 * 1024
NOMINAL_TICKS_PER_SECOND = 46_875_000
EXPECTED_SCHEMA = "resident_rsp_block_v2"
BUILD_SCHEMA = "tensor64-resident-rsp-block-build-v2"

# The v2 probe retains the v1 block/head profiling stage names and timing
# boundaries. The shared/independent KV-history choice is an explicit variant.
BLOCK_STAGES = (
    "rms_attn", "q", "k", "v", "rope", "kv_store", "attention",
    "o", "residual_attn", "rms_ffn", "gate", "up", "swiglu", "down",
    "residual_ffn",
)
HEAD_STAGES = ("rms_head", "head_rank", "head_vocab")
VARIANTS = ("independent", "shared")
STAGE_KEYS = {"variant", "loop", "stage", "start", "end", "ticks"}
TOTAL_KEYS = {"variant", "scope", "start", "end", "ticks"}
LINEAR_KEYS = {
    "variant", "scope", "calls", "macs", "quant_ticks", "cache_ticks",
    "rsp_ticks", "finish_ticks",
}
ATTENTION_KEYS = {
    "variant", "calls", "q_quant_ticks", "k_rsp_ticks", "softmax_ticks",
    "v_rsp_ticks", "finish_ticks", "cache_ticks",
}
COMPARE_KEYS = {
    "variant", "scope", "elements", "bit_exact", "first_bad", "actual_crc",
    "reference_crc",
}
HEAP_KEYS = {
    "variant", "heap_total_bytes", "heap_peak_used_bytes",
    "heap_min_remaining_bytes", "nonheap_reserved_bytes",
    "rdram_accounted_highwater_bytes", "samples", "instrumentation",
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


def _with_nominal_ms(interval: dict[str, int]) -> dict[str, int | float]:
    return {**interval,
            "nominal_ms": round(interval["ticks"] * 1000 / NOMINAL_TICKS_PER_SECOND, 6)}


def _crc32_field(record: dict[str, str], key: str, label: str) -> int:
    value = record.get(key, "")
    if not re.fullmatch(r"[0-9a-fA-F]{8}", value):
        raise ValueError(f"{label}.{key} must be exactly eight hexadecimal digits")
    return int(value, 16)


def _allowed_rows(rows: list[str]) -> None:
    prefixes = (
        "META,rom_build_id=", "META,schema=", "T64BENCH,START,",
        "T64BENCH,RB2_SETUP,", "T64BENCH,RB2_VARIANT,",
        "T64BENCH,RB2_STAGE,", "T64BENCH,RB2_TOTAL,",
        "T64BENCH,RB2_LINEAR,", "T64BENCH,RB2_ATTENTION,",
        "T64BENCH,RB2_COMPARE,", "T64BENCH,RB2_HEAP,",
        "T64BENCH,RB2_GUARDS,", "STATUS,resident_rsp_block,",
        "T64BENCH,RESIDENT_RSP_BLOCK_DONE,",
    )
    for row in rows:
        if row.startswith(("ERROR,", "T64HW,TRUNCATED", "T64BENCH,RB2_FAIL,")):
            raise ValueError("guest reported an error, failure, or truncated telemetry")
        if not row.startswith(prefixes):
            raise ValueError(f"unexpected telemetry record: {row[:80]!r}")


def _verify_manifest(meta: dict[str, Any], rom: Path,
                     elf: Path | None) -> tuple[str, str]:
    if meta.get("schema") != BUILD_SCHEMA:
        raise ValueError("build manifest schema is not tensor64-resident-rsp-block-build-v2")
    build_id = meta.get("rom_build_id")
    if not isinstance(build_id, str) or not ROM_BUILD_ID_RE.fullmatch(build_id):
        raise ValueError("manifest build ID is not a resident-RSP-block t64rom1:rb2 ID")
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
    if (not isinstance(rom_bytes, int) or isinstance(rom_bytes, bool)
            or rom_bytes != rom.stat().st_size):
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
    if build_id != "t64rom1:rb2" + fingerprint[:20]:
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
    setup = _rows_exact(rows, "T64BENCH,RB2_SETUP,", 1)[0]
    expected = {
        "d": 512, "q_heads": 8, "kv_heads": 2, "head_dim": 64,
        "ffn": 1024, "ctx": 128, "physical_layers": 1, "loops": 4,
        "variants": 2, "kv_bits": 8, "tile_rows": 8, "tile_cols": 64,
        "head_rank": 128, "vocab": 8192, "seed": 0x64B10C01,
        "pi_weight_bytes": 0, "scale_q": 15, "linear_output_q": 6,
        "act_qmax": 8191, "query_qmax": 8191, "prob_qmax": 32767,
    }
    _keys(setup, set(expected) | {"attention_backend"}, "RB2_SETUP")
    for key, value in expected.items():
        if _uint(setup, key, "RB2_SETUP") != value:
            raise ValueError(f"RB2_SETUP.{key} differs from the required v2 geometry")
    if setup["attention_backend"] != "rsp_kv_cpu_softmax":
        raise ValueError("RB2_SETUP.attention_backend must be rsp_kv_cpu_softmax")
    return setup


def _verify_start(rows: list[str], header_clock: int) -> dict[str, str]:
    start = _rows_exact(rows, "T64BENCH,START,", 1)[0]
    expected = {"rdram_bytes", "expansion_pak", "ticks_per_sec"}
    _keys(start, expected, "START")
    if (_uint(start, "rdram_bytes", "START") != RDRAM_BYTES
            or _uint(start, "expansion_pak", "START") != 1
            or _uint(start, "ticks_per_sec", "START") != NOMINAL_TICKS_PER_SECOND
            or header_clock != NOMINAL_TICKS_PER_SECOND
            or _uint(start, "ticks_per_sec", "START") != header_clock):
        raise ValueError("START must report 8 MiB, Expansion Pak, and header-matched nominal clock")
    return start


def _verify_variants(rows: list[str]) -> dict[str, dict[str, int | str]]:
    records = _rows_exact(rows, "T64BENCH,RB2_VARIANT,", len(VARIANTS))
    expected = {
        "independent": {"kv_histories": 4, "kv_share_loops": 0},
        "shared": {"kv_histories": 1, "kv_share_loops": 1},
    }
    output: dict[str, dict[str, int | str]] = {}
    for index, record in enumerate(records):
        _keys(record, {"variant", "kv_histories", "kv_share_loops"}, "RB2_VARIANT")
        if index >= len(VARIANTS) or record["variant"] != VARIANTS[index]:
            raise ValueError("RB2_VARIANT rows are duplicated, unknown, or misordered")
        variant = VARIANTS[index]
        values = {key: _uint(record, key, f"RB2_VARIANT[{variant}]")
                  for key in ("kv_histories", "kv_share_loops")}
        if values != expected[variant]:
            raise ValueError(f"RB2_VARIANT[{variant}] history-sharing geometry is invalid")
        output[variant] = {"variant": variant, **values}
    if set(output) != set(VARIANTS):
        raise ValueError("RB2_VARIANT independent/shared pair is incomplete")
    return output


def _verify_totals_and_stages(
    rows: list[str],
) -> tuple[dict[str, dict[str, dict[str, int | float]]], list[dict[str, Any]]]:
    total_rows = _rows_exact(rows, "T64BENCH,RB2_TOTAL,", len(VARIANTS) * 2)
    totals_raw: dict[str, dict[str, dict[str, int]]] = {v: {} for v in VARIANTS}
    expected_total_order = [(variant, scope) for variant in VARIANTS
                            for scope in ("block", "head")]
    for index, (record, expected_pair) in enumerate(zip(total_rows, expected_total_order)):
        _keys(record, TOTAL_KEYS, "RB2_TOTAL")
        variant, scope = record["variant"], record["scope"]
        if (variant, scope) != expected_pair:
            raise ValueError(f"RB2_TOTAL row {index} is missing, duplicate, or misordered")
        totals_raw[variant][scope] = _interval(record, f"RB2_TOTAL[{variant},{scope}]")

    for variant in VARIANTS:
        if set(totals_raw[variant]) != {"block", "head"}:
            raise ValueError(f"RB2_TOTAL {variant} block/head pair is incomplete")
        block = totals_raw[variant]["block"]
        head = totals_raw[variant]["head"]
        head_offset = (head["start"] - block["start"]) & U32_MAX
        if (head_offset >= U32_HALF or head_offset < block["ticks"]
                or head_offset + head["ticks"] >= U32_HALF):
            raise ValueError(f"RB2_TOTAL {variant} block/head intervals overlap or are ambiguous")

    # The guest executes the independent capture before the shared capture.
    # Keep all four totals on one unambiguous, non-overlapping wrap-safe timeline.
    ordered_totals = [totals_raw[v][s] for v in VARIANTS for s in ("block", "head")]
    timeline_start = ordered_totals[0]["start"]
    previous_end = 0
    for index, interval in enumerate(ordered_totals):
        offset = (interval["start"] - timeline_start) & U32_MAX
        if (offset >= U32_HALF or offset < previous_end
                or offset + interval["ticks"] >= U32_HALF):
            raise ValueError(f"RB2_TOTAL interval {index} overlaps or is ambiguously ordered")
        previous_end = offset + interval["ticks"]

    expected_stages = [(loop, name) for loop in range(4) for name in BLOCK_STAGES]
    expected_stages += [(4, name) for name in HEAD_STAGES]
    stage_rows = _rows_exact(rows, "T64BENCH,RB2_STAGE,", len(VARIANTS) * len(expected_stages))
    seen_by_variant: dict[str, list[dict[str, str]]] = {v: [] for v in VARIANTS}
    for index, record in enumerate(stage_rows):
        _keys(record, STAGE_KEYS, "RB2_STAGE")
        variant = record["variant"]
        if variant not in seen_by_variant:
            raise ValueError(f"RB2_STAGE row {index} has an unknown variant")
        seen_by_variant[variant].append(record)

    stage_output: list[dict[str, Any]] = []
    for variant in VARIANTS:
        records = seen_by_variant[variant]
        if len(records) != len(expected_stages):
            raise ValueError(f"RB2_STAGE expected 63 rows for {variant}; found {len(records)}")
        last_end_by_scope = {"block": 0, "head": 0}
        for index, (record, (loop_expected, name_expected)) in enumerate(
                zip(records, expected_stages)):
            loop = _uint(record, "loop", f"RB2_STAGE[{variant},{index}]")
            if loop != loop_expected or record["stage"] != name_expected:
                raise ValueError(
                    f"RB2_STAGE {variant} order/name mismatch at row {index}")
            interval = _interval(record, f"RB2_STAGE[{variant},{index}]")
            scope = "block" if loop < 4 else "head"
            offset = _contained_offset(
                interval["start"], totals_raw[variant][scope]["start"],
                totals_raw[variant][scope]["ticks"], interval["ticks"],
                f"RB2_STAGE[{variant},{index}]",
            )
            if offset < last_end_by_scope[scope]:
                raise ValueError(f"RB2_STAGE {variant} row {index} overlaps or precedes prior stage")
            last_end_by_scope[scope] = offset + interval["ticks"]
            stage_output.append({"variant": variant, "loop": loop,
                                 "stage": name_expected, **_with_nominal_ms(interval),
                                 "offset_from_total_start": offset})

    totals = {
        variant: {scope: _with_nominal_ms(interval)
                  for scope, interval in scopes.items()}
        for variant, scopes in totals_raw.items()
    }
    return totals, stage_output


def _verify_linear(
    rows: list[str], totals: dict[str, dict[str, dict[str, int | float]]],
) -> dict[str, dict[str, dict[str, int]]]:
    expected = {"block": (28, 8_912_896), "head": (2, 1_114_112)}
    records = _rows_exact(rows, "T64BENCH,RB2_LINEAR,", len(VARIANTS) * 2)
    output: dict[str, dict[str, dict[str, int]]] = {v: {} for v in VARIANTS}
    for record in records:
        _keys(record, LINEAR_KEYS, "RB2_LINEAR")
        variant, scope = record["variant"], record["scope"]
        if variant not in output or scope not in expected or scope in output[variant]:
            raise ValueError("RB2_LINEAR scope/variant is missing, duplicate, or unexpected")
        calls, macs = expected[scope]
        values = {key: _uint(record, key, f"RB2_LINEAR[{variant},{scope}]")
                  for key in LINEAR_KEYS - {"variant", "scope"}}
        if values["calls"] != calls or values["macs"] != macs:
            raise ValueError(f"RB2_LINEAR[{variant},{scope}] calls/MACs differ from v2 geometry")
        atoms = sum(values[k] for k in
                    ("quant_ticks", "cache_ticks", "rsp_ticks", "finish_ticks"))
        if atoms > totals[variant][scope]["ticks"]:
            raise ValueError(f"RB2_LINEAR[{variant},{scope}] atom ticks exceed enclosing total")
        output[variant][scope] = values
    if any(set(output[v]) != set(expected) for v in VARIANTS):
        raise ValueError("RB2_LINEAR block/head pairs are incomplete")
    return output


def _verify_attention(
    rows: list[str], totals: dict[str, dict[str, dict[str, int | float]]],
) -> dict[str, dict[str, int]]:
    records = _rows_exact(rows, "T64BENCH,RB2_ATTENTION,", len(VARIANTS))
    output: dict[str, dict[str, int]] = {}
    for record in records:
        _keys(record, ATTENTION_KEYS, "RB2_ATTENTION")
        variant = record["variant"]
        if variant not in VARIANTS or variant in output:
            raise ValueError("RB2_ATTENTION variant is missing, duplicate, or unexpected")
        values = {key: _uint(record, key, f"RB2_ATTENTION[{variant}]")
                  for key in ATTENTION_KEYS - {"variant"}}
        if values["calls"] != 4:
            raise ValueError(f"RB2_ATTENTION[{variant}] calls differ from v2 geometry")
        atoms = sum(values[k] for k in (
            "q_quant_ticks", "k_rsp_ticks", "softmax_ticks", "v_rsp_ticks",
            "finish_ticks", "cache_ticks"))
        if atoms > totals[variant]["block"]["ticks"]:
            raise ValueError(f"RB2_ATTENTION[{variant}] atom ticks exceed block total")
        output[variant] = values
    if set(output) != set(VARIANTS):
        raise ValueError("RB2_ATTENTION independent/shared pair is incomplete")
    return output


def _verify_compare(rows: list[str]) -> dict[str, dict[str, dict[str, Any]]]:
    expected_elements = {"block": 512, "head": 8192}
    records = _rows_exact(rows, "T64BENCH,RB2_COMPARE,", len(VARIANTS) * 2)
    output: dict[str, dict[str, dict[str, Any]]] = {v: {} for v in VARIANTS}
    for record in records:
        _keys(record, COMPARE_KEYS, "RB2_COMPARE")
        variant, scope = record["variant"], record["scope"]
        if variant not in output or scope not in expected_elements or scope in output[variant]:
            raise ValueError("RB2_COMPARE scope/variant is missing, duplicate, or unexpected")
        if (_uint(record, "elements", f"RB2_COMPARE[{variant},{scope}]")
                != expected_elements[scope]
                or _uint(record, "bit_exact", f"RB2_COMPARE[{variant},{scope}]") != 1
                or _uint(record, "first_bad", f"RB2_COMPARE[{variant},{scope}]") != 0):
            raise ValueError(f"RB2_COMPARE[{variant},{scope}] failed bit-exact output contract")
        actual = _crc32_field(record, "actual_crc", f"RB2_COMPARE[{variant},{scope}]")
        reference = _crc32_field(record, "reference_crc", f"RB2_COMPARE[{variant},{scope}]")
        if actual == 0 or reference == 0 or actual != reference:
            raise ValueError(f"RB2_COMPARE[{variant},{scope}] CRCs are zero or disagree")
        output[variant][scope] = {
            "elements": expected_elements[scope], "bit_exact": 1, "first_bad": 0,
            "actual_crc": f"{actual:08x}", "reference_crc": f"{reference:08x}",
        }
    if any(set(output[v]) != set(expected_elements) for v in VARIANTS):
        raise ValueError("RB2_COMPARE block/head pairs are incomplete")
    return output


def _verify_heap(rows: list[str]) -> dict[str, dict[str, Any]]:
    records = _rows_exact(rows, "T64BENCH,RB2_HEAP,", len(VARIANTS))
    output: dict[str, dict[str, Any]] = {}
    for heap in records:
        _keys(heap, HEAP_KEYS, "RB2_HEAP")
        variant = heap["variant"]
        if variant not in VARIANTS or variant in output:
            raise ValueError("RB2_HEAP variant is missing, duplicate, or unexpected")
        values = {key: _uint(heap, key, f"RB2_HEAP[{variant}]")
                  for key in HEAP_KEYS - {"variant", "instrumentation"}}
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
            raise ValueError(f"RB2_HEAP[{variant}] accounting/sampling contract is invalid")
        output[variant] = {**values, "instrumentation": heap["instrumentation"]}
    if set(output) != set(VARIANTS):
        raise ValueError("RB2_HEAP independent/shared pair is incomplete")
    return output


def verify(sram: Path, rom: Path, manifest: Path,
           elf: Path | None = None) -> dict[str, Any]:
    for path, label in ((sram, "SRAM"), (rom, "ROM"), (manifest, "manifest")):
        _require_input(path, label)
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("build manifest must contain a JSON object")
    build_id, rom_sha = _verify_manifest(meta, rom, elf)

    payload, envelope = read_crc_checked_payload(sram.read_bytes())
    if envelope["trailer_layout"] != 2:
        raise ValueError("unsupported telemetry trailer layout; resident RSP block requires v2")
    rows = payload.splitlines()
    _allowed_rows(rows)
    if [row for row in rows if row.startswith("META,schema=")] != [
            "META,schema=" + EXPECTED_SCHEMA]:
        raise ValueError("missing or duplicate resident RSP block telemetry schema")
    build_rows = [row for row in rows if row.startswith("META,rom_build_id=")]
    if len(build_rows) != 1:
        raise ValueError("missing or duplicate guest build ID")
    if build_rows[0].split("=", 1)[1] != build_id:
        raise ValueError("guest build ID differs from the ROM/build manifest")

    start = _verify_start(rows, envelope["ticks_per_second"])
    setup = _verify_setup(rows)
    variant_configurations = _verify_variants(rows)
    totals, stages = _verify_totals_and_stages(rows)
    linear = _verify_linear(rows, totals)
    attention = _verify_attention(rows, totals)
    comparisons = _verify_compare(rows)
    heap = _verify_heap(rows)

    guards: dict[str, int] = {}
    for record in _rows_exact(rows, "T64BENCH,RB2_GUARDS,", len(VARIANTS)):
        _keys(record, {"variant", "passed"}, "RB2_GUARDS")
        variant = record["variant"]
        if variant not in VARIANTS or variant in guards:
            raise ValueError("RB2_GUARDS variant is missing, duplicate, or unexpected")
        if _uint(record, "passed", f"RB2_GUARDS[{variant}]") != 1:
            raise ValueError(f"RB2_GUARDS[{variant}] did not pass")
        guards[variant] = 1
    if set(guards) != set(VARIANTS):
        raise ValueError("RB2_GUARDS independent/shared pair is incomplete")

    status_rows = [row for row in rows if row.startswith("STATUS,resident_rsp_block,")]
    if status_rows != ["STATUS,resident_rsp_block,passed"]:
        raise ValueError("resident RSP block terminal STATUS missing or not passed")
    done_rows = [row for row in rows
                 if row.startswith("T64BENCH,RESIDENT_RSP_BLOCK_DONE,")]
    if done_rows != ["T64BENCH,RESIDENT_RSP_BLOCK_DONE,1"]:
        raise ValueError("resident RSP block terminal DONE marker is invalid")

    return {
        "schema": "t64-resident-rsp-block-physical-sram-strict-v2",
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
        "nominal_ms_is_display_conversion_only": True,
        "heldout_calibrated_throughput_claimed": False,
        "external_physical_capture_provenance_required": True,
        "synthetic_weights": True,
        "console_timing_verified": False,
        "scope": {"d": 512, "loops": 4, "ctx": 128, "head_rank": 128,
                  "vocab": 8192, "attention_backend": "rsp_kv_cpu_softmax",
                  "pi_weight_bytes": 0},
        "variant_configurations": variant_configurations,
        "totals_raw_ticks_and_nominal_ms": totals,
        "linear_raw_counts_and_ticks": linear,
        "attention_raw_counts_and_ticks": attention,
        "stage_rows_raw_ticks_and_nominal_ms": stages,
        "comparisons": comparisons,
        "heap": heap,
        "guard_checks_passed": guards,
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
        raise SystemExit(f"resident RSP block SRAM rejected: {exc}") from exc
    totals = report["totals_raw_ticks_and_nominal_ms"]
    print(json.dumps({
        "status": report["status"],
        "rom_build_id": report["rom_build_id"],
        "sram_sha256": report["sram_sha256"],
        "variant_block_ticks": {v: totals[v]["block"]["ticks"] for v in VARIANTS},
        "variant_head_ticks": {v: totals[v]["head"]["ticks"] for v in VARIANTS},
        "stage_rows": len(report["stage_rows_raw_ticks_and_nominal_ms"]),
        "timing_class": report["timing_class"],
        "heldout_calibrated_throughput_claimed": False,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

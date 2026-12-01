#!/usr/bin/env python3
"""Fail-closed N6 SC64 media-map and SD-page-cache validator (HOST only).

Map intervals are half-open byte ranges. The tool validates exact asset offsets
when present; the current Lightning candidate intentionally fails because its
candidate-pinned export section map is absent. --self-test exercises boundary,
collision, mode-gating, unsupported-banking, SD service, and LRU behavior using
synthetic fixtures only.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_MAP = HERE / "media_map_v1.json"
SCHEMA = "tensor64.sc64_asset_map.v1"


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def active(when: dict[str, Any] | None, mode: dict[str, Any]) -> bool:
    return all(mode.get(key, False) == expected for key, expected in (when or {}).items())


def intersects(a0: int, a1: int, b0: int, b1: int) -> bool:
    return a0 < b1 and b0 < a1


def error(code: str, message: str, **fields: Any) -> dict[str, Any]:
    return {"code": code, "message": message, **fields}


def validate_document(doc: dict[str, Any], mode: dict[str, Any], *, require_resolved: bool = True) -> list[dict[str, Any]]:
    problems: list[dict[str, Any]] = []
    if doc.get("schema") != SCHEMA:
        return [error("BAD_SCHEMA", f"expected {SCHEMA}")]

    media = doc.get("media", {})
    cart_capacity = media.get("cart_sdram", {}).get("capacity_bytes")
    if not isinstance(cart_capacity, int) or cart_capacity <= 0:
        return [error("BAD_MEDIA_CAPACITY", "cart_sdram capacity must be a positive integer")]
    if media.get("cart_sdram", {}).get("bank_switching_supported") is not False:
        problems.append(error("UNSUPPORTED_BANK_ASSUMPTION", "SC64 upstream map has no supported SDRAM bank switch"))
    if media.get("cart_sdram", {}).get("bank_registers") != []:
        problems.append(error("UNSUPPORTED_BANK_ASSUMPTION", "bank_registers must be empty for the pinned SC64 map"))

    reads = doc.get("runtime_read_assets", [])
    intervals: list[tuple[str, str, int, int]] = []
    for asset in reads:
        asset_id = str(asset.get("id", "<unnamed>"))
        if asset.get("status") != "RESOLVED":
            if require_resolved:
                problems.append(error("UNRESOLVED_RUNTIME_READ", f"{asset_id}: {asset.get('status', 'missing status')}", asset=asset_id))
            continue
        medium = asset.get("medium")
        start, length = asset.get("start"), asset.get("length")
        align = asset.get("alignment_bytes")
        if not isinstance(start, int) or not isinstance(length, int) or length <= 0:
            problems.append(error("BAD_ASSET_INTERVAL", f"{asset_id}: start/length must be resolved positive integers", asset=asset_id))
            continue
        if not isinstance(align, int) or align <= 0 or start % align:
            problems.append(error("BAD_ASSET_ALIGNMENT", f"{asset_id}: offset {start} is not aligned to {align}", asset=asset_id))
        max_read = asset.get("max_read_bytes")
        if not isinstance(max_read, int) or max_read <= 0 or max_read > length:
            problems.append(error("BAD_MAX_READ_LENGTH", f"{asset_id}: max_read_bytes must be resolved and within the section length", asset=asset_id))
        if not asset.get("byte_order"):
            problems.append(error("UNKNOWN_BYTE_ORDER", f"{asset_id}: byte order is not specified", asset=asset_id))
        end = start + length
        if medium == "cart_sdram":
            if start < 0 or end > cart_capacity:
                problems.append(error("UNBACKED_DIRECT_READ", f"{asset_id} [{start:#x},{end:#x}) exceeds fixed {cart_capacity:#x}-byte SDRAM", asset=asset_id))
            if asset.get("bank_index", 0) != 0 or asset.get("bank_switch_required", False):
                problems.append(error("UNSUPPORTED_BANK_ASSUMPTION", f"{asset_id} requires an unsupported bank selection", asset=asset_id))
            if asset.get("access_path", "direct_pi") != "direct_pi":
                problems.append(error("BAD_CART_ACCESS_PATH", f"{asset_id}: cart_sdram must use direct_pi", asset=asset_id))
        elif medium == "sd_card":
            sd = media.get("sd_card", {})
            sd_capacity = sd.get("backing_capacity_bytes")
            if not isinstance(sd_capacity, int) or start < 0 or end > sd_capacity:
                problems.append(error("UNBACKED_SD_READ", f"{asset_id} [{start:#x},{end:#x}) exceeds SD backing", asset=asset_id))
            if asset.get("access_path") != "explicit_page_cache":
                problems.append(error("SD_NOT_PI_ADDRESSABLE", f"{asset_id}: SD bytes require explicit fill into a PI-addressable destination", asset=asset_id))
            elif not mode.get("paging_enabled", False):
                problems.append(error("PAGING_DISABLED", f"{asset_id}: SD-backed read requested while paging is disabled", asset=asset_id))
        elif medium == "sc64_blockram":
            bram_capacity = media.get("sc64_blockram", {}).get("capacity_bytes")
            if not isinstance(bram_capacity, int) or start < 0 or end > bram_capacity:
                problems.append(error("UNBACKED_BLOCKRAM_READ", f"{asset_id} exceeds SC64 BlockRAM", asset=asset_id))
        else:
            problems.append(error("UNKNOWN_MEDIUM", f"{asset_id}: unsupported or absent medium {medium!r}", asset=asset_id))
        intervals.append((asset_id, str(medium), start, end))

    # Runtime reads may not alias each other unless the map declares the same
    # explicit alias group and a reason. This rejects accidental duplicate placement.
    for i, left in enumerate(intervals):
        for right in intervals[i + 1:]:
            if left[1] == right[1] and intersects(left[2], left[3], right[2], right[3]):
                left_asset = next(a for a in reads if a.get("id") == left[0])
                right_asset = next(a for a in reads if a.get("id") == right[0])
                allowed_alias = (left_asset.get("alias_group") and
                                 left_asset.get("alias_group") == right_asset.get("alias_group") and
                                 left_asset.get("alias_reason"))
                if not allowed_alias:
                    problems.append(error("ASSET_READ_OVERLAP", f"runtime assets {left[0]} and {right[0]} overlap on {left[1]}", assets=[left[0], right[0]]))

    # Active mapped/write intervals own their address range for that lifecycle.
    active_regions = [r for r in doc.get("mapped_regions", []) if active(r.get("when"), mode)]
    for region in active_regions:
        medium = region.get("medium")
        start, length = region.get("start"), region.get("length")
        if not isinstance(start, int) or not isinstance(length, int) or length <= 0:
            problems.append(error("BAD_REGION_INTERVAL", f"{region.get('id')}: invalid region interval"))
            continue
        end = start + length
        media_capacity = media.get(medium, {}).get("capacity_bytes")
        if isinstance(media_capacity, int) and (start < 0 or end > media_capacity):
            problems.append(error("REGION_OUT_OF_MEDIA", f"{region.get('id')} exceeds {medium}", region=region.get("id")))
        if region.get("access") in ("write", "read_write", "read_redirect"):
            for asset_id, asset_medium, a0, a1 in intervals:
                if asset_medium == medium and intersects(a0, a1, start, end):
                    code = "LIVE_WRITE_READ_COLLISION" if region.get("access") in ("write", "read_write") else "MAPPED_READ_COLLISION"
                    problems.append(error(code, f"{asset_id} [{a0:#x},{a1:#x}) intersects active {region.get('id')} [{start:#x},{end:#x})", asset=asset_id, region=region.get("id")))

    # Lifecycles can also collide with each other even when no model asset is
    # present. For example, USB debug writes cover the save and DD overlays.
    writer_access = {"write", "read_write"}
    for i, left in enumerate(active_regions):
        for right in active_regions[i + 1:]:
            if left.get("medium") != right.get("medium"):
                continue
            l0, l1 = left.get("start"), left.get("start", 0) + left.get("length", 0)
            r0, r1 = right.get("start"), right.get("start", 0) + right.get("length", 0)
            if not isinstance(l0, int) or not isinstance(r0, int) or not intersects(l0, l1, r0, r1):
                continue
            if left.get("access") in writer_access and right.get("access") in writer_access:
                problems.append(error("LIVE_WRITE_WRITE_COLLISION", f"active writers {left.get('id')} and {right.get('id')} overlap", regions=[left.get("id"), right.get("id")]))
            elif ((left.get("access") in writer_access and right.get("access") == "read_redirect") or
                  (right.get("access") in writer_access and left.get("access") == "read_redirect")):
                problems.append(error("LIVE_WRITE_READ_COLLISION", f"active writer and mapping {left.get('id')} / {right.get('id')} overlap", regions=[left.get("id"), right.get("id")]))

    return problems


def all_modes() -> list[dict[str, Any]]:
    keys = ("usb_debug_enabled", "save_emulation_enabled", "dd_mode_enabled", "paging_enabled")
    return [dict(zip(keys, values)) for values in itertools.product((False, True), repeat=len(keys))]


def excluded_cart_bytes(doc: dict[str, Any], mode: dict[str, Any]) -> int:
    spans = []
    for region in doc.get("mapped_regions", []):
        if region.get("medium") != "cart_sdram" or not active(region.get("when"), mode):
            continue
        if region.get("access") in ("write", "read_write", "read_redirect"):
            spans.append((region["start"], region["start"] + region["length"]))
    spans.sort()
    merged: list[list[int]] = []
    for start, end in spans:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return sum(end - start for start, end in merged)


def capacity_comparison(doc: dict[str, Any]) -> dict[str, Any]:
    cap = doc["media"]["cart_sdram"]["capacity_bytes"]
    scenarios = {
        "plan_table_cart_payload": doc["analytic_scenarios"]["plan_6c_cartridge_scenario_table_bytes"],
        "plan_16k_row_packed_replacement_image": doc["analytic_scenarios"]["plan_6c_16k_row_packed_replacement_image_bytes"],
    }
    rows = []
    for mode in all_modes():
        excluded = excluded_cart_bytes(doc, mode)
        usable = cap - excluded
        for name, nbytes in scenarios.items():
            rows.append({
                "mode": mode,
                "scenario": name,
                "payload_bytes": nbytes,
                "physical_sdram_bytes": cap,
                "excluded_overlay_bytes_union": excluded,
                "usable_capacity_bytes": usable,
                "capacity_margin_bytes": usable - nbytes,
                "capacity_only": True,
                "status": "CAPACITY_ONLY_FIT_NEEDS_SECTION_MAP" if nbytes <= usable else "REJECT_CAPACITY_OVERFLOW",
            })
    sd = doc["media"]["sd_card"]
    backing = doc["analytic_scenarios"]["plan_6c_sd_with_prefix_bytes"]
    return {
        "schema": "tensor64.media_capacity_comparison.v1",
        "evidence_label": "HOST_ANALYTIC_FROM_PLAN_AND_SOURCE_MAP",
        "cart_sdram_scenarios": rows,
        "sd": {
            "payload_bytes": backing,
            "sd_backing_capacity_bytes": sd["backing_capacity_bytes"],
            "margin_bytes": sd["backing_capacity_bytes"] - backing,
            "direct_pi_addressable": False,
            "status": "BACKING_CAPACITY_ONLY_REQUIRES_EXPLICIT_PAGE_POLICY_AND_SERVICE_TRACE",
        },
        "crossing_34_byte_rows_per_512_byte_sector": {
            "period_rows": 512 // math.gcd(34, 512),
            "straddling_rows_per_period": sum(1 for i in range(512 // math.gcd(34, 512)) if ((i * 34) % 512) + 34 > 512),
            "fraction": 1 / 16,
            "basis": "ANALYTIC modulo arithmetic; confirms plan §6c 6.25% statement for naive packed 34-byte rows",
        },
        "warning": "Aggregate capacity arithmetic is necessary but not sufficient; exact offsets, alignments, assets and lifetimes remain unresolved.",
    }


def simulate_lru_page_cache(requests: list[dict[str, Any]], *, page_bytes: int, cache_bytes: int,
                            backing_bytes: int, p99_us_per_page: int, max_sd_service_ms: float) -> dict[str, Any]:
    if page_bytes <= 0 or cache_bytes <= 0 or cache_bytes % page_bytes:
        raise ValueError("cache and page sizes must be positive and integral")
    capacity = cache_bytes // page_bytes
    cache: list[int] = []  # least-recently used at index 0
    seen: set[int] = set()
    total_fills = 0
    total_fill_bytes = 0
    evictions: list[dict[str, Any]] = []
    outputs: dict[str, dict[str, int]] = {}
    errors: list[dict[str, Any]] = []
    for item in requests:
        output = str(item["output"])
        offset, length = int(item["offset"]), int(item["length"])
        if offset < 0 or length <= 0 or offset + length > backing_bytes:
            errors.append(error("SD_REQUEST_OUT_OF_BOUNDS", f"request {item.get('id')} exceeds SD backing"))
            continue
        first_page = offset // page_bytes
        last_page = (offset + length - 1) // page_bytes
        tally = outputs.setdefault(output, {"requests": 0, "misses": 0, "hits": 0, "fill_bytes": 0, "service_us_p99": 0})
        tally["requests"] += 1
        for page in range(first_page, last_page + 1):
            if page in cache:
                tally["hits"] += 1
                cache.remove(page)
                cache.append(page)
                continue
            tally["misses"] += 1
            tally["fill_bytes"] += page_bytes
            tally["service_us_p99"] += p99_us_per_page
            total_fills += 1
            total_fill_bytes += page_bytes
            seen.add(page)
            if len(cache) >= capacity:
                victim = cache.pop(0)
                evictions.append({"output": output, "evicted_page": victim, "for_page": page})
            cache.append(page)
    for output, tally in outputs.items():
        service_ms = tally["service_us_p99"] / 1000.0
        tally["service_ms_p99"] = service_ms
        tally["service_budget_ms"] = max_sd_service_ms
        tally["deadline_pass"] = service_ms <= max_sd_service_ms
        if not tally["deadline_pass"]:
            errors.append(error("SD_SERVICE_DEADLINE_MISS", f"{output}: p99 service {service_ms:.3f} ms exceeds {max_sd_service_ms:.3f} ms", output=output))
    return {
        "schema": "tensor64.sd_page_cache_replay.v1",
        "evidence_label": "HOST_SIM_USING_EXISTING_PHYSICAL_SERVICE_CALIBRATION",
        "page_bytes": page_bytes,
        "cache_bytes_reserved": cache_bytes,
        "cache_page_capacity": capacity,
        "replacement": "LRU",
        "transfer_model": "one serialized measured-p99 service charge per 512-byte miss; zero overlap",
        "unique_pages_seen": len(seen),
        "page_fills": total_fills,
        "unique_page_bytes": len(seen) * page_bytes,
        "total_fill_bytes": total_fill_bytes,
        "duplicated_transfer_bytes": total_fill_bytes - len(seen) * page_bytes,
        "eviction_count": len(evictions),
        "evictions": evictions,
        "per_output": outputs,
        "final_cache_pages_lru_to_mru": cache,
        "errors": errors,
        "status": "REJECT_SERVICE_DEADLINE" if errors else "PASS_SYNTHETIC_TRACE_ONLY",
    }


def page_cache_comparison(doc: dict[str, Any]) -> dict[str, Any]:
    policy = doc["proposed_page_cache_policy"]
    req: list[dict[str, Any]] = []
    for output in range(4):
        pages = range(output * 8, output * 8 + 8) if output < 3 else range(0, 8)
        for j, page in enumerate(pages):
            req.append({"id": f"out{output}-sector{j}", "output": f"output-{output}", "offset": page * 512, "length": 512})
    svc = policy["service_model"]
    cache_trace = simulate_lru_page_cache(
        req,
        page_bytes=policy["page_bytes"],
        cache_bytes=policy["destination_reservation_bytes"],
        backing_bytes=doc["analytic_scenarios"]["plan_6c_sd_with_prefix_bytes"],
        p99_us_per_page=svc["random_512_byte_page_p99_us"],
        max_sd_service_ms=svc["requirement"]["max_sd_service_ms"],
    )
    # One synthetic output with 76 compulsory random sectors exceeds the measured
    # reference's remaining p99 SD-service allowance (63.206 ms).
    stress_req = [{"id": f"stress-{i}", "output": "stress-output", "offset": i * 512, "length": 512} for i in range(76)]
    stress = simulate_lru_page_cache(
        stress_req,
        page_bytes=policy["page_bytes"],
        cache_bytes=policy["destination_reservation_bytes"],
        backing_bytes=doc["analytic_scenarios"]["plan_6c_sd_with_prefix_bytes"],
        p99_us_per_page=svc["random_512_byte_page_p99_us"],
        max_sd_service_ms=svc["requirement"]["max_sd_service_ms"],
    )
    return {
        "schema": "tensor64.sd_page_cache_comparison.v1",
        "evidence_label": "HOST_SIM_AND_EXISTING_PHYSICAL_REFERENCE",
        "reservation": {"medium": policy["destination_medium"], "bytes": policy["destination_reservation_bytes"], "pages": policy["cache_pages"]},
        "calibration": svc,
        "synthetic_eviction_trace": cache_trace,
        "synthetic_deadline_rejection_trace": stress,
        "policy_qualification": "NOT_QUALIFIED_NO_CANDIDATE_REQUEST_TRACE_OR_IMPLEMENTATION",
        "no_overlap_assumed": True,
    }


def fixture_doc(base: dict[str, Any], assets: list[dict[str, Any]]) -> dict[str, Any]:
    doc = copy.deepcopy(base)
    doc["runtime_read_assets"] = assets
    return doc


def asset(asset_id: str, start: int, length: int = 512, medium: str = "cart_sdram", **extra: Any) -> dict[str, Any]:
    value = {
        "id": asset_id,
        "class": "synthetic_fixture",
        "medium": medium,
        "start": start,
        "length": length,
        "byte_order": "fixture_opaque_bytes",
        "alignment_bytes": 1,
        "max_read_bytes": length,
        "lifetime": "fixture_output",
        "status": "RESOLVED",
        "access_path": "direct_pi" if medium == "cart_sdram" else "explicit_page_cache",
    }
    value.update(extra)
    return value


def run_self_tests(base: dict[str, Any]) -> list[dict[str, Any]]:
    tests: list[tuple[str, bool, Any]] = []
    no_modes = {"usb_debug_enabled": False, "save_emulation_enabled": False, "dd_mode_enabled": False, "paging_enabled": False}

    safe = fixture_doc(base, [asset("safe-low-rom", 0x1000, 0x1000)])
    tests.append(("safe-low-rom-read", not validate_document(safe, no_modes), None))

    debug_mode = {**no_modes, "usb_debug_enabled": True}
    debug = fixture_doc(base, [asset("debug-collision", 0x03800000, 512)])
    debug_errors = validate_document(debug, debug_mode)
    tests.append(("usb-debug-write-collision", any(e["code"] == "LIVE_WRITE_READ_COLLISION" for e in debug_errors), [e["code"] for e in debug_errors]))

    save_mode = {**no_modes, "save_emulation_enabled": True}
    save = fixture_doc(base, [asset("save-collision", 0x03FE0000, 512)])
    save_errors = validate_document(save, save_mode)
    tests.append(("save-emulation-collision", any(e["code"] == "LIVE_WRITE_READ_COLLISION" for e in save_errors), [e["code"] for e in save_errors]))

    debug_save_mode = {**no_modes, "usb_debug_enabled": True, "save_emulation_enabled": True}
    debug_save_errors = validate_document(fixture_doc(base, []), debug_save_mode)
    tests.append(("usb-debug-and-save-writer-collision", any(e["code"] == "LIVE_WRITE_WRITE_COLLISION" for e in debug_save_errors), [e["code"] for e in debug_save_errors]))

    debug_dd_mode = {**no_modes, "usb_debug_enabled": True, "dd_mode_enabled": True}
    debug_dd_errors = validate_document(fixture_doc(base, []), debug_dd_mode)
    tests.append(("usb-debug-and-dd-read-mapping-collision", any(e["code"] == "LIVE_WRITE_READ_COLLISION" for e in debug_dd_errors), [e["code"] for e in debug_dd_errors]))

    dd_off = fixture_doc(base, [asset("dd-range-as-rom-when-dd-disabled", 0x03BC0000, 512)])
    tests.append(("dd-disabled-range-is-rom", not validate_document(dd_off, no_modes), None))
    dd_on_mode = {**no_modes, "dd_mode_enabled": True}
    dd_on_errors = validate_document(fixture_doc(base, [asset("dd-range-mapped", 0x03BC0000, 512)]), dd_on_mode)
    tests.append(("dd-enabled-mapping-excludes-rom-assets", any(e["code"] == "MAPPED_READ_COLLISION" for e in dd_on_errors), [e["code"] for e in dd_on_errors]))

    crossing = fixture_doc(base, [asset("crosses-64m", 0x04000000 - 256, 512)])
    crossing_errors = validate_document(crossing, no_modes)
    tests.append(("direct-read-crosses-64m-boundary", any(e["code"] == "UNBACKED_DIRECT_READ" for e in crossing_errors), [e["code"] for e in crossing_errors]))

    banked = fixture_doc(base, [asset("imaginary-bank-1", 0x04000000, 512, bank_index=1, bank_switch_required=True)])
    bank_errors = validate_document(banked, no_modes)
    tests.append(("unsupported-sdram-bank-rejected", any(e["code"] == "UNSUPPORTED_BANK_ASSUMPTION" for e in bank_errors), [e["code"] for e in bank_errors]))

    overlap = fixture_doc(base, [asset("a", 0x1000, 1024), asset("b", 0x13F0, 1024)])
    overlap_errors = validate_document(overlap, no_modes)
    tests.append(("overlapping-runtime-assets-rejected", any(e["code"] == "ASSET_READ_OVERLAP" for e in overlap_errors), [e["code"] for e in overlap_errors]))

    sd_direct_asset = asset("illegal-direct-sd", 0, 512, medium="sd_card", access_path="direct_pi")
    sd_errors = validate_document(fixture_doc(base, [sd_direct_asset]), {**no_modes, "paging_enabled": True})
    tests.append(("sd-not-pi-addressable", any(e["code"] == "SD_NOT_PI_ADDRESSABLE" for e in sd_errors), [e["code"] for e in sd_errors]))

    page_result = page_cache_comparison(base)
    synthetic = page_result["synthetic_eviction_trace"]
    stress = page_result["synthetic_deadline_rejection_trace"]
    tests.append(("page-cache-fills-evicts-and-counts-duplicates", synthetic["page_fills"] == 32 and synthetic["duplicated_transfer_bytes"] == 4096 and synthetic["eviction_count"] == 16, {"fills": synthetic["page_fills"], "duplicate_bytes": synthetic["duplicated_transfer_bytes"], "evictions": synthetic["eviction_count"]}))
    tests.append(("page-cache-service-deadline-fails-closed", stress["status"] == "REJECT_SERVICE_DEADLINE", {"status": stress["status"], "p99_ms": stress["per_output"]["stress-output"]["service_ms_p99"], "budget_ms": stress["per_output"]["stress-output"]["service_budget_ms"]}))

    modes = all_modes()
    tests.append(("all-production-diagnostic-mode-combinations-enumerated", len(modes) == 16 and {tuple(sorted(m.items())) for m in modes}.__len__() == 16, {"count": len(modes)}))
    return [{"name": name, "pass": bool(ok), "evidence": evidence} for name, ok, evidence in tests]


def validate_sparse_extent_fixtures(doc: dict[str, Any]) -> dict[str, Any]:
    """Check the plan-sized zero-fill files against addressability, without claiming tensors."""
    fixtures = HERE / "fixtures"
    result: dict[str, Any] = {"schema": "tensor64.n6_sparse_extent_fixtures.v1", "evidence_label": "HOST_SYNTHETIC_ZERO_FILL", "files": []}
    specs = [
        ("synthetic_plan_table_extent.bin", doc["analytic_scenarios"]["plan_6c_cartridge_scenario_table_bytes"], True),
        ("synthetic_16k_replacement_overflow_extent.bin", doc["analytic_scenarios"]["plan_6c_16k_row_packed_replacement_image_bytes"], False),
    ]
    for name, expected_bytes, addressable in specs:
        path = fixtures / name
        if not path.exists():
            result["files"].append({"name": name, "pass": False, "status": "MISSING_SYNTHETIC_FILE"})
            continue
        actual_bytes = path.stat().st_size
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
        candidate = fixture_doc(doc, [asset(f"{name}-whole-extent", 0, actual_bytes)])
        errors = validate_document(candidate, {"usb_debug_enabled": False, "save_emulation_enabled": False, "dd_mode_enabled": False, "paging_enabled": False})
        has_direct_overflow = any(e["code"] == "UNBACKED_DIRECT_READ" for e in errors)
        passed = actual_bytes == expected_bytes and (not has_direct_overflow) == addressable
        result["files"].append({
            "name": name,
            "pass": passed,
            "bytes": actual_bytes,
            "expected_bytes": expected_bytes,
            "sha256_logical_zero_fill": digest.hexdigest(),
            "logical_content": "all zeros from sparse extension; no trained/exported tensor bytes",
            "trained_candidate_bytes": 0,
            "absent_candidate_bytes": expected_bytes,
            "same_tensor_layout_established": False,
            "addressability_expected": addressable,
            "addressability_result": "DIRECT_SDRAM_EXTENT_OK" if not has_direct_overflow else "REJECT_OVER_64_MIB_DIRECT_WINDOW",
            "validator_errors": errors,
            "status": "SYNTHETIC_AGGREGATE_EXTENT_ONLY_NOT_TENSOR_LAYOUT_OR_TRAINED_EXPORT",
        })
    result["pass"] = bool(result["files"]) and all(row.get("pass") for row in result["files"])
    result["status"] = "PASS_SYNTHETIC_EXTENT_CHECK" if result["pass"] else "FAIL"
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--map", type=Path, default=DEFAULT_MAP)
    ap.add_argument("--mode", choices=("candidate", "all-modes", "capacity", "cache", "self-test"), default="candidate")
    ap.add_argument("--out", type=Path, help="write JSON output under the N6 artifact directory")
    ap.add_argument("--make-sparse-fixtures", action="store_true", help="create the two plan-size sparse aggregate fixtures")
    args = ap.parse_args()
    doc = read_json(args.map)
    if doc.get("schema") != SCHEMA:
        print(json.dumps({"status": "REJECT", "errors": [error("BAD_SCHEMA", "unsupported map schema")]}, indent=2))
        return 2

    result: dict[str, Any]
    if args.mode == "self-test":
        checks = run_self_tests(doc)
        result = {"schema": "tensor64.n6_validator_self_test.v1", "evidence_label": "HOST_SYNTHETIC_FIXTURES", "checks": checks, "passed": sum(t["pass"] for t in checks), "failed": sum(not t["pass"] for t in checks), "status": "PASS" if all(t["pass"] for t in checks) else "FAIL"}
    elif args.mode == "all-modes":
        rows = []
        for mode in all_modes():
            errors = validate_document(doc, mode)
            rows.append({"mode": mode, "status": "PASS" if not errors else "REJECT_OR_INDETERMINATE", "errors": errors})
        result = {"schema": "tensor64.n6_mode_matrix.v1", "modes": rows, "mode_count": len(rows), "all_modes_safe": all(not r["errors"] for r in rows), "candidate_complete": not any(e["code"] == "UNRESOLVED_RUNTIME_READ" for r in rows for e in r["errors"])}
    elif args.mode == "capacity":
        result = capacity_comparison(doc)
    elif args.mode == "cache":
        result = page_cache_comparison(doc)
    else:
        mode = {"usb_debug_enabled": False, "save_emulation_enabled": True, "dd_mode_enabled": False, "paging_enabled": False}
        errors = validate_document(doc, mode)
        result = {"schema": "tensor64.n6_candidate_validation.v1", "evidence_label": doc["evidence_label"], "candidate_status": doc["map_status"], "mode": mode, "status": "PASS" if not errors else "REJECT_OR_INDETERMINATE", "errors": errors, "capacity_comparison": capacity_comparison(doc), "page_cache_comparison": page_cache_comparison(doc)}

    if args.make_sparse_fixtures:
        fixtures = HERE / "fixtures"
        fixtures.mkdir(parents=True, exist_ok=True)
        sizes = {
            "synthetic_plan_table_extent.bin": doc["analytic_scenarios"]["plan_6c_cartridge_scenario_table_bytes"],
            "synthetic_16k_replacement_overflow_extent.bin": doc["analytic_scenarios"]["plan_6c_16k_row_packed_replacement_image_bytes"],
        }
        for name, nbytes in sizes.items():
            path = fixtures / name
            with path.open("wb") as f:
                f.truncate(nbytes)
        result["synthetic_files"] = {name: {"bytes": nbytes, "status": "SPARSE_AGGREGATE_EXTENT_ONLY_NOT_TENSOR_LAYOUT_OR_TRAINED_EXPORT"} for name, nbytes in sizes.items()}
        result["synthetic_fixture_validation"] = validate_sparse_extent_fixtures(doc)

    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        out = args.out.resolve()
        if HERE not in out.parents:
            raise ValueError("--out must stay under the N6 artifact directory")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    if args.mode == "self-test":
        return 0 if result["status"] == "PASS" else 1
    if args.mode == "candidate":
        return 0 if result["status"] == "PASS" else 3
    return 0


if __name__ == "__main__":
    sys.exit(main())

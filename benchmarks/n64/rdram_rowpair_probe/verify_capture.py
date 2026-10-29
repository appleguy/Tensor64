#!/usr/bin/env python3
"""Strict offline verifier for the row-pair probe capture format."""

from __future__ import annotations

import argparse
import json
import hashlib
import re
import statistics
import zlib
from pathlib import Path

TOKEN = "T64RDRAMROWPAIR,"
COUNT_HZ_NOMINAL = 46_875_000
REQUIRED_READBACKS = (
    "ri_mode", "ri_config", "ri_current_load", "ri_select", "ri_refresh",
    "ri_latency", "ri_rerror", "ri_werror", "pi_lat", "pi_pwd", "pi_pgs", "pi_rls",
)
STATIC_READBACKS = (
    "ri_mode", "ri_config", "ri_select", "ri_refresh", "ri_latency", "ri_rerror",
    "pi_lat", "pi_pwd", "pi_pgs", "pi_rls",
)
RDRAM_FIELDS = (
    "delay", "mode", "ref_interval", "ref_row", "ras_interval", "addr_select", "manuf",
)
CC_FIELD_MASK = 0x00C0C0C0
RDRAM_CHIPS = (0, 2, 4, 6)
RDRAM_SELECTORS = (0, 2, 4, 6)
RDRAM_IDS = (0, 2, 4, 4)


class VerifyError(ValueError):
    """Raised when a capture fails the strict row-pair contract."""


def _fields(payload: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in payload.split(","):
        if "=" not in item:
            continue
        key, _, value = item.partition("=")
        if key in result:
            raise VerifyError(f"duplicate field {key!r}")
        result[key] = value
    return result


def _uint(row: dict[str, str], key: str, base: int = 10) -> int:
    try:
        return int(row[key], base)
    except (KeyError, ValueError) as exc:
        raise VerifyError(f"missing or invalid integer field {key!r}") from exc


def _xorshift32(state: int) -> int:
    state ^= (state << 13) & 0xFFFFFFFF
    state ^= state >> 17
    state ^= (state << 5) & 0xFFFFFFFF
    return state & 0xFFFFFFFF


def order_for_rep(names: list[str], rep: int, seed: int) -> list[str]:
    state = (seed ^ (0x9E3779B9 * (rep + 1))) & 0xFFFFFFFF
    order = list(names)
    for i in range(len(order) - 1, 0, -1):
        state = _xorshift32(state)
        j = state % (i + 1)
        order[i], order[j] = order[j], order[i]
    return order


def control_first_for_rep(case_name: str, rep: int, seed: int) -> bool:
    state = seed ^ rep
    for byte in case_name.encode("ascii"):
        state = _xorshift32(state ^ byte)
    return bool(state & 1)


def init_word(phys: int) -> int:
    return (0x13570000 ^ (phys * 0x9E3779B9)) & 0xFFFFFFFF


def store_word(operation: int) -> int:
    return (0xA5000000 ^ (operation * 0x9E3779B9)) & 0xFFFFFFFF


def expected_digest(case: dict, role: str) -> int:
    if role == "null":
        p0, p1 = 0x10203040, 0x10203040 ^ (16 * 0x01010101)
    else:
        p0, p1 = init_word(case["address"]), init_word(case["aux"])
    if case["mode"] == "load":
        crc = 0
        for i in range(case["operations"]):
            value = p1 if i & 1 else p0
            crc = zlib.crc32(value.to_bytes(4, "big"), crc)
        return crc & 0xFFFFFFFF
    a = store_word(case["operations"] - 2)
    b = store_word(case["operations"] - 1)
    crc = zlib.crc32(a.to_bytes(4, "big"))
    crc = zlib.crc32(b.to_bytes(4, "big"), crc)
    return crc & 0xFFFFFFFF


def validate_rdram_rows(rows: list[tuple[str, dict[str, str], str]], snapshot: str) -> list[dict[str, str]]:
    if len(rows) != 4:
        raise VerifyError(f"expected four Pak RDRAM {snapshot} readback rows")
    parsed: list[dict[str, str]] = []
    for slice_index, (kind, row, _) in enumerate(rows):
        if kind != "RDRAM" or row.get("snapshot") != snapshot:
            raise VerifyError(f"missing or unordered Pak RDRAM {snapshot} readback")
        if (_uint(row, "slice") != slice_index or _uint(row, "selector") != RDRAM_SELECTORS[slice_index] or
                _uint(row, "chip") != RDRAM_CHIPS[slice_index] or _uint(row, "id") != RDRAM_IDS[slice_index]):
            raise VerifyError(f"unexpected Pak RDRAM map or device ID in slice {slice_index}")
        for field in RDRAM_FIELDS:
            if field not in row or not re.fullmatch(r"[0-9a-fA-F]{8}", row[field]):
                raise VerifyError(f"missing or malformed Pak RDRAM field {field!r}")
        parsed.append(row)
    return parsed


def _parse_lines(text: str) -> tuple[list[tuple[str, dict[str, str], str]], list[str]]:
    records: list[tuple[str, dict[str, str], str]] = []
    raw_crc_lines: list[str] = []
    for raw_line in text.splitlines():
        marker = raw_line.find(TOKEN)
        if marker < 0:
            continue
        line = raw_line[marker:]
        content = line[len(TOKEN):]
        kind, separator, rest = content.partition(",")
        if not kind:
            raise VerifyError("empty record kind")
        fields = _fields(rest if separator else "")
        records.append((kind, fields, line))
        if kind not in ("START", "META", "DONE", "AUX_IDLE"):
            raw_crc_lines.append(line + "\n")
    return records, raw_crc_lines


def verify(text: str, case_list: dict, build_receipt: dict) -> dict:
    if case_list.get("schema") != "t64_rdram_rowpair_cases_v1":
        raise VerifyError("unsupported case-list schema")
    if build_receipt.get("schema") != "t64_rdram_rowpair_build_receipt_v1":
        raise VerifyError("unsupported row-pair build receipt schema")
    if not isinstance(build_receipt.get("rom_sha256"), str) or len(build_receipt["rom_sha256"]) != 64:
        raise VerifyError("build receipt has no ROM SHA-256")
    if not re.fullmatch(r"[0-9a-f]{64}", build_receipt["rom_sha256"]):
        raise VerifyError("build receipt ROM SHA-256 is malformed")
    case_list_sha = hashlib.sha256(
        json.dumps(case_list, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if build_receipt.get("case_list_sha256") != case_list_sha:
        raise VerifyError("case list differs from the one bound by the build receipt")
    cases = case_list.get("cases")
    if not isinstance(cases, list) or not cases:
        raise VerifyError("case list must contain cases")
    names = [case.get("name") for case in cases]
    if len(set(names)) != len(names) or any(not isinstance(name, str) for name in names):
        raise VerifyError("case names must be unique strings")
    reps = case_list.get("reps")
    if not isinstance(reps, int) or reps < 7:
        raise VerifyError("case list must preregister at least seven repetitions")
    if case_list.get("operations") != 2048 or case_list.get("count_hz_nominal") != COUNT_HZ_NOMINAL:
        raise VerifyError("case list has unsupported operation or nominal Count-clock contract")
    for case in cases:
        if case.get("mode") not in ("load", "store"):
            raise VerifyError(f"invalid mode for {case.get('name')!r}")
        if case.get("operations") != case_list["operations"]:
            raise VerifyError(f"operation count mismatch for {case['name']}")
        if case.get("bytes") != case["operations"] * 4:
            raise VerifyError(f"byte count mismatch for {case['name']}")
        for key in ("address", "aux"):
            address = case.get(key)
            if not isinstance(address, int) or address < 0 or address >= 8 * 1024 * 1024 or address % 4:
                raise VerifyError(f"invalid uncached address {key!r} for {case['name']}")

    expected_build_id = build_receipt.get("build_id")
    if not isinstance(expected_build_id, str) or not expected_build_id:
        raise VerifyError("build receipt is missing build_id")
    records, crc_lines = _parse_lines(text)
    if len(records) < 5:
        raise VerifyError("capture is incomplete")
    kinds = [kind for kind, _, _ in records]
    if kinds[0:3] != ["START", "META", "READBACK"] or kinds[2] != "READBACK":
        raise VerifyError("capture must begin START, META, boot READBACK")
    if kinds[-7:] != ["RDRAM"] * 4 + ["READBACK", "DONE", "AUX_IDLE"]:
        raise VerifyError("capture must end with end Pak RDRAM readbacks, READBACK, DONE, AUX_IDLE")
    start = records[0][1]
    meta = records[1][1]
    if start.get("rom") != "t64_rdram_rowpair_probe_v1":
        raise VerifyError("unexpected ROM identity")
    if meta.get("schema") != "t64_rdram_rowpair_v1":
        raise VerifyError("unsupported capture schema")
    if meta.get("build_id") != expected_build_id:
        raise VerifyError("capture build id does not match build receipt")
    if _uint(meta, "seed", 0) != case_list["seed"]:
        raise VerifyError("capture seed does not match case list")
    if _uint(meta, "count_hz_nominal") != COUNT_HZ_NOMINAL:
        raise VerifyError("nominal Count clock differs from the case list")
    if _uint(meta, "reps") != reps or _uint(meta, "cases") != len(cases):
        raise VerifyError("capture repetition or case count mismatch")
    if _uint(meta, "operations") != case_list["operations"]:
        raise VerifyError("capture operation count mismatch")
    if _uint(meta, "memory_size") != 8 * 1024 * 1024 or _uint(meta, "expanded") != 1:
        raise VerifyError("probe requires 8 MiB Expansion Pak memory")
    if _uint(meta, "usb_log") != 1:
        raise VerifyError("USB debug logging did not initialize")

    boot = records[2][1]
    if boot.get("snapshot") != "boot":
        raise VerifyError("first readback is not the boot snapshot")
    if any(key not in boot for key in REQUIRED_READBACKS):
        raise VerifyError("boot readback is missing RI or PI timing fields")
    boot_rdram = validate_rdram_rows(records[3:7], "boot")
    expected_rows = case_list["orders"]
    by_name = {case["name"]: case for case in cases}
    position = 7
    case_deltas: dict[str, list[int]] = {name: [] for name in names}
    sample_count = 0
    for rep in range(reps):
        if position >= len(records) or records[position][0] != "PAIRORDER":
            raise VerifyError(f"missing PAIRORDER for repetition {rep}")
        order_row = records[position][1]
        if _uint(order_row, "rep") != rep:
            raise VerifyError("PAIRORDER repetitions are out of sequence")
        observed_order = order_row.get("names", "").split(":")
        expected_order = order_for_rep(names, rep, case_list["seed"])
        if observed_order != expected_order or expected_rows.get(str(rep)) != expected_order:
            raise VerifyError(f"randomized case order mismatch in repetition {rep}")
        position += 1
        for name in expected_order:
            if position + 1 >= len(records):
                raise VerifyError(f"truncated sample pair for {name}")
            first = records[position]
            second = records[position + 1]
            if first[0] != "SAMPLE" or second[0] != "SAMPLE":
                raise VerifyError(f"sample pair for {name} is not contiguous")
            rows = [first[1], second[1]]
            if any(row.get("case") != name for row in rows):
                raise VerifyError(f"sample order does not match PAIRORDER for {name}")
            expected_null_first = control_first_for_rep(name, rep, case_list["seed"])
            expected_roles = ["null", "case"] if expected_null_first else ["case", "null"]
            if [row.get("role") for row in rows] != expected_roles:
                raise VerifyError(f"null-control order mismatch for {name}, repetition {rep}")
            decoded: dict[str, dict[str, str]] = {}
            case = by_name[name]
            for sample_order, row in enumerate(rows):
                if _uint(row, "rep") != rep or _uint(row, "order") != sample_order:
                    raise VerifyError(f"sample index mismatch for {name}, repetition {rep}")
                if row.get("mode") != case["mode"] or _uint(row, "operations") != case["operations"]:
                    raise VerifyError(f"sample protocol mismatch for {name}")
                if (_uint(row, "address", 16) != case["address"] or
                        _uint(row, "aux", 16) != case["aux"]):
                    raise VerifyError(f"sample address pair differs from manifest for {name}")
                if _uint(row, "vi_control", 16) != 0:
                    raise VerifyError(f"VI was active during pair window {name}")
                start_count = _uint(row, "start")
                end_count = _uint(row, "end")
                ticks = _uint(row, "ticks")
                if ((end_count - start_count) & 0xFFFFFFFF) != ticks:
                    raise VerifyError(f"raw Count arithmetic mismatch for {name}")
                if _uint(row, "status") != 1:
                    raise VerifyError(f"integrity check failed for {name}")
                digest = _uint(row, "digest", 16)
                if digest != expected_digest(case, row["role"]):
                    raise VerifyError(f"data digest mismatch for {name}, role={row['role']}")
                decoded[row["role"]] = row
                sample_count += 1
            target_ticks = _uint(decoded["case"], "ticks")
            null_ticks = _uint(decoded["null"], "ticks")
            case_deltas[name].append(target_ticks - null_ticks)
            position += 2
    if position != len(records) - 8:
        raise VerifyError("records are missing, duplicated, or out of order before calibration")

    cal = records[position][1]
    if _uint(cal, "status") != 1 or _uint(cal, "wraps") != 120:
        raise VerifyError("Count-vs-VI calibration did not complete 120 wraps")
    cal_start, cal_end, cal_ticks = _uint(cal, "start"), _uint(cal, "end"), _uint(cal, "ticks")
    if ((cal_end - cal_start) & 0xFFFFFFFF) != cal_ticks or cal_ticks == 0:
        raise VerifyError("calibration raw Count arithmetic is invalid")
    if _uint(cal, "control", 16) == 0:
        raise VerifyError("VI was not active during calibration")
    if cal.get("resolution") != "320x240" or cal.get("setup") != "libdragon_standard":
        raise VerifyError("calibration VI setup is not the preregistered standard mode")
    tv_type = _uint(cal, "tv_type")
    expected_rate = {0: 50_000, 1: 59_940, 2: 0}.get(tv_type)
    if expected_rate is None or _uint(cal, "field_rate_millihz") != expected_rate:
        raise VerifyError("calibration region or nominal VI field rate is invalid")

    end_rdram = validate_rdram_rows(records[position + 1:position + 5], "end")
    end = records[-3][1]
    if end.get("snapshot") != "end":
        raise VerifyError("last readback is not the end snapshot")
    if any(key not in end for key in REQUIRED_READBACKS):
        raise VerifyError("end readback is missing RI or PI timing fields")
    changed = [key for key in STATIC_READBACKS if boot[key] != end[key]]
    if changed:
        raise VerifyError("boot-to-end RI/PI timing readback changed: " + ", ".join(changed))
    changed_pak: list[str] = []
    for slice_index, (boot_row, end_row) in enumerate(zip(boot_rdram, end_rdram, strict=True)):
        for field in RDRAM_FIELDS:
            if field == "ref_row":
                continue
            diff = int(boot_row[field], 16) ^ int(end_row[field], 16)
            if field == "mode":
                diff &= ~CC_FIELD_MASK & 0xFFFFFFFF  # current-control field moves without stores (SCO-164)
            if diff:
                changed_pak.append(f"slice{slice_index}.{field}")
    if changed_pak:
        raise VerifyError("boot-to-end Pak RDRAM timing readback changed: " + ", ".join(changed_pak))

    done = records[-2][1]
    if done.get("status") != "passed" or _uint(done, "cases") != len(cases) or _uint(done, "reps") != reps:
        raise VerifyError("guest DONE record did not pass")
    if (_uint(done, "readbacks_same") != 1 or _uint(done, "rdram_same") != 1 or
            _uint(done, "vi_off") != 1):
        raise VerifyError("guest completion flags reject capture")
    if _uint(records[-1][1], "ready") != 1:
        raise VerifyError("guest did not report ready for host reboot")
    crc = 0
    for line in crc_lines:
        crc = zlib.crc32(line.encode("ascii"), crc)
    if f"{crc:08x}" != done.get("crc32", "").lower():
        raise VerifyError("capture CRC32 mismatch")

    estimate = None
    rate = _uint(cal, "field_rate_millihz")
    if rate:
        estimate = cal_ticks * rate / (_uint(cal, "wraps") * 1000.0)
    return {
        "evidence_class": "UNBOUND",
        "schema": meta["schema"],
        "build_id": meta["build_id"],
        "rom_sha256_from_build_receipt": build_receipt["rom_sha256"],
        "cases": len(cases),
        "repetitions": reps,
        "sample_rows": sample_count,
        "capture_crc32": f"{crc:08x}",
        "null_subtracted_ticks_by_case": case_deltas,
        "median_null_subtracted_ticks_by_case": {
            name: statistics.median(values) for name, values in case_deltas.items()
        },
        "count_calibration": {
            "raw_count_ticks": cal_ticks,
            "vi_wraps": _uint(cal, "wraps"),
            "tv_type": tv_type,
            "nominal_field_rate_millihz": rate,
            "count_hz_estimate_from_nominal_vi": estimate,
            "interpretation": "cross-counter estimate; not an SI-traceable external frequency standard",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--case-list", type=Path, required=True)
    parser.add_argument("--build-receipt", type=Path, required=True)
    args = parser.parse_args()
    case_list = json.loads(args.case_list.read_text(encoding="utf-8"))
    receipt = json.loads(args.build_receipt.read_text(encoding="utf-8"))
    result = verify(args.log.read_text(encoding="utf-8", errors="strict"), case_list, receipt)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

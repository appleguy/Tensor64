#!/usr/bin/env python3
"""Strictly verify one stock-settings RDRAM console-suite capture.

Checks the build receipt, exact case order, field-by-field case identity, raw
Count arithmetic, per-case data digests, aliasing, pattern and retention
results, static timing-register invariance, the recovery-island bounds and the
guest output CRC. Produces a JSON summary with paired latency and bandwidth
statistics. Exit 0 only when every check passes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import zlib
from pathlib import Path

import pi_profile

TOKEN = "T64RDSUITE,"
COUNT_HZ = 46_875_000
MIB = 1024 * 1024
ROM_ID = "t64_rdram_console_suite_v1"
SCHEMA = "t64_rdram_console_suite_v1"
RECEIPT_SCHEMA = pi_profile.HISTORICAL  # old stock-capture fixtures
EXPECTED_RAS = 0x040A1C10  # decoded precharge/sense/restore/restore tuple
RAS_RAW = 0x101C0A04       # the same word as the RI register read returns it (byte-swapped)
EXPECTED_RI_REFRESH = 0x007E3634
STATIC_REGS = ("r2_delay", "r3_mode", "r4_ref_interval", "r6_ras_interval",
               "r8_addr_select", "r9_manuf")
RI_STATIC = ("mode", "config", "select", "latency")
MODE_CC_MASK = 0x00C0C0C0  # MODE bits that hold the auto-calibrated current control
RI_REFRESH_CONFIG_MASK = 0xFFFF
PATTERN_NAMES = ("aa55", "address", "inverse_address", "walking_one",
                 "walking_zero", "zero", "one", "prng")
DWELLS = (1, 10, 60)
SP_XFER_BYTES = 1024
TIMESTAMP_RE_PREFIXES = ("T64RDSUITE,",)


class VerifyError(ValueError):
    pass


def crc32(data: bytes, crc: int = 0) -> int:
    return zlib.crc32(data, crc) & 0xFFFFFFFF


def crc_words(values) -> int:
    crc = 0
    for value in values:
        crc = crc32(value.to_bytes(4, "big"), crc)
    return crc


def word_pattern(domain: int, word: int) -> int:
    return (0x13570000 ^ (domain * 0x01010101) ^ (word * 0x9E3779B9)) & 0xFFFFFFFF


def store_pattern(domain: int, word: int) -> int:
    return (0xA5000000 ^ (domain * 0x00010001) ^ word) & 0xFFFFFFFF


def sp_dmem_pattern(word: int) -> int:
    return (0xC64A5000 ^ (word * 0x01010101)) & 0xFFFFFFFF


def retention_pattern(domain: int, word: int) -> int:
    return (0x5EED0000 ^ (domain * 0x01010101) ^ (word * 0x85EBCA6B)) & 0xFFFFFFFF

def pattern_word(pattern: int, index: int) -> int:
    if pattern == 0:
        return 0xAAAAAAAA
    if pattern == 1:
        return index & 0xFFFFFFFF
    if pattern == 2:
        return (~index) & 0xFFFFFFFF
    if pattern == 3:
        return 1 << (index & 31)
    if pattern == 4:
        return ~(1 << (index & 31)) & 0xFFFFFFFF
    if pattern == 5:
        return 0
    if pattern == 6:
        return 0xFFFFFFFF
    state = (0x12345678 ^ (index * 2654435761) ^ word_pattern(0, index)) & 0xFFFFFFFF
    state ^= (state << 13) & 0xFFFFFFFF
    state ^= state >> 17
    state ^= (state << 5) & 0xFFFFFFFF
    return state & 0xFFFFFFFF


def sp_write_region_crc() -> int:
    whole = b"".join(sp_dmem_pattern(i % (SP_XFER_BYTES // 4)).to_bytes(4, "big")
                     for i in range(64 * SP_XFER_BYTES // 4))
    return crc32(whole)


def sp_pattern_crc(domain: int, words: int) -> int:
    return crc_words(word_pattern(domain + 11, i) for i in range(words))


def selector_pattern(domain: int) -> int:
    return domain + (4 if domain == 3 else 12)


def payload_prefix_crc(payload: bytes, size: int) -> int:
    return crc32(payload[:size])


def parse_fields(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in text.split(","):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        out[key] = value
    return out


def load_lines(path: Path) -> list[str]:
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if TOKEN not in raw:
            continue
        line = raw[raw.index(TOKEN) + len(TOKEN):]
        if line:
            lines.append(line)
    return lines


def parse_int(fields: dict, key: str, label: str, base: int = 10) -> int:
    try:
        return int(fields[key], base)
    except (KeyError, ValueError) as exc:
        raise VerifyError(f"{label}: missing or invalid integer field {key!r}") from exc


def series(fields: dict, key: str, count: int, label: str, base: int = 10) -> list[int]:
    if key not in fields:
        raise VerifyError(f"{label}: missing series {key!r}")
    parts = fields[key].split(":")
    if len(parts) != count:
        raise VerifyError(f"{label}: series {key} has {len(parts)} values, expected {count}")
    try:
        return [int(part, base) for part in parts]
    except ValueError as exc:
        raise VerifyError(f"{label}: series {key} is not numeric") from exc


def canonical_json_sha(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_digest(case: dict, cases: list[dict], payload: bytes,
                    source_offset: int = 0) -> int:
    family = case["family"]
    domain = case["domain"]
    name = case["name"]
    if family == "loop_control":
        hot = [0x10203040 ^ (i * 0x01010101) for i in range(32)]
        return crc_words(hot[0] if i % 2 == 0 else hot[16] for i in range(2048))
    if family in ("row_hit", "row_conflict"):
        other = 16 if family == "row_hit" else 512
        return crc_words(word_pattern(domain, 0) if i % 2 == 0 else word_pattern(domain, other)
                         for i in range(case["operations"]))
    if family == "bank_cross":
        return crc_words(word_pattern(domain + 7, 0) if i % 2 == 0 else word_pattern(domain + 8, 0)
                         for i in range(case["operations"]))
    if family == "selector_cross":
        partner = next(c["index"] for c in CASE_DOMAINS if c["index"] == CASE_PARTNER[domain])
        return crc_words(
            word_pattern(selector_pattern(domain), 0) if i % 2 == 0
            else word_pattern(selector_pattern(partner), 0)
            for i in range(case["operations"]))
    if family in ("row_hit_store", "row_conflict_store"):
        other = 16 if family == "row_hit_store" else 512
        words = [store_pattern(domain, i) for i in range(2048)]
        words[0] = store_pattern(domain, case["operations"] - 2)
        words[other] = store_pattern(domain, case["operations"] - 1)
        return crc_words(words)
    if family in ("cached_fill_seq", "cached_stride256", "cached_stride2048"):
        stride_words = case["aux"] // 4
        return crc_words(word_pattern(domain + 21, i * stride_words) for i in range(case["operations"]))
    if family == "uncached_seq_read":
        return crc_words(word_pattern(domain + 9, i) for i in range(case["operations"]))
    if family == "uncached_seq_write":
        return crc_words(word_pattern(domain + 5, i) for i in range(case["operations"]))
    if family == "uncached_stride256":
        return crc_words(word_pattern(domain + 9, i * 64) for i in range(case["operations"]))
    pi_bytes = payload[source_offset:]
    if family in ("pi_4k", "pi_64k", "pi_256k"):
        return payload_prefix_crc(pi_bytes, case["bytes"])
    if family == "sp_rdram_to_dmem":
        return sp_pattern_crc(domain, case["bytes"] // 4)
    if family == "sp_dmem_to_rdram":
        return sp_write_region_crc()
    if family == "sp_single_1k":
        return sp_pattern_crc(domain, SP_XFER_BYTES // 4)
    if family == "pi_sp_concurrent":
        return payload_prefix_crc(pi_bytes, 64 * 1024) ^ sp_write_region_crc()
    if family == "staging_trace":
        gather = 0
        for i in range(256):
            gather ^= int.from_bytes(pi_bytes[i * 16:i * 16 + 4], "big")
        return (payload_prefix_crc(pi_bytes, 8 * 1024) ^
                sp_pattern_crc(domain, 2 * 1024) ^ gather)
    if family == "staging_overlap":
        return payload_prefix_crc(pi_bytes, 8 * 1024) ^ sp_pattern_crc(domain, 2 * 1024)
    raise VerifyError(f"{name}: unknown family {family!r}")


CASE_DOMAINS: list[dict] = []
CASE_PARTNER: dict[int, int] = {}


def verify(log_path: Path, case_list_path: Path, receipt_path: Path,
           rom_path: Path | None = None, asset_path: Path | None = None) -> dict:
    global CASE_DOMAINS, CASE_PARTNER
    errors: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    case_list = json.loads(case_list_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    CASE_DOMAINS = case_list["domains"]
    CASE_PARTNER = {int(k): v for k, v in case_list["selector_partner"].items()}
    cases = case_list["cases"]
    patterns = case_list["patterns"]
    retention = case_list["retention"]
    reps = case_list["reps"]

    check(receipt.get("schema") in (RECEIPT_SCHEMA, pi_profile.SCHEMA), "build receipt schema mismatch")
    check(receipt.get("case_list_sha256") == canonical_json_sha(case_list),
          "case list does not match the receipt canonical hash")
    check(receipt.get("case_count") == len(cases), "receipt case count differs from the case list")
    check(receipt.get("repetitions") == reps, "receipt repetition count differs from the case list")
    if rom_path is not None:
        check(rom_path.is_file() and sha256(rom_path) == receipt.get("rom_sha256"),
              "ROM bytes differ from the build receipt")
    payload = b""
    if asset_path is not None:
        payload = asset_path.read_bytes()
        check(sha256(asset_path) == receipt.get("pi_asset_sha256"),
              "PI asset bytes differ from the build receipt")
    else:
        # usb_guest_raw.txt is normally supplied; a payload-free run cannot verify DMA data.
        errors.append("no PI asset file supplied; PI/SP digests cannot be checked")

    lines = load_lines(log_path)
    check(bool(lines), "capture contains no T64RDSUITE records")
    kinds: list[str] = []
    records: list[tuple[str, dict[str, str]]] = []
    for line in lines:
        parts = line.split(",", 1)
        kind = parts[0]
        fields = parse_fields(parts[1]) if len(parts) > 1 else {}
        kinds.append(kind)
        records.append((kind, fields))

    windows = [f for k, f in records if k == "PIWINDOW"]
    phase = None
    try:
        phase = pi_profile.validate_windows(windows, case_list, receipt)
    except ValueError as exc:
        errors.append(f"PI window verification: {exc}")
    starts = [f for k, f in records if k == "START"]
    metas = [f for k, f in records if k == "META"]
    dones = [f for k, f in records if k == "DONE"]
    check(len(starts) == 1, f"expected exactly one START row, saw {len(starts)}")
    check(len(metas) == 1, f"expected exactly one META row, saw {len(metas)}")
    check(len(dones) == 1, f"expected exactly one DONE row, saw {len(dones)}")
    if starts:
        check(starts[0].get("rom") == ROM_ID, "START ROM identity mismatch")
    if metas:
        meta = metas[0]
        check(meta.get("schema") == SCHEMA, "META schema mismatch")
        check(meta.get("build_id") == receipt.get("build_id"), "META build id differs from the receipt")
        check(parse_int(meta, "seed", "META", 16) == case_list["seed"], "META seed differs from the case list")
        check(parse_int(meta, "count_hz", "META") == COUNT_HZ, "META Count frequency differs")
        check(parse_int(meta, "memory_size", "META") == 8 * MIB, "META memory size is not 8 MiB")
        check(parse_int(meta, "expanded", "META") == 1, "META does not report an Expansion Pak")
        check(parse_int(meta, "reps", "META") == reps, "META repetition count differs")
        check(parse_int(meta, "cases", "META") == len(cases), "META case count differs")
        check(parse_int(meta, "patterns", "META") == len(patterns), "META pattern count differs")
        check(parse_int(meta, "retention", "META") == len(retention), "META retention count differs")
        check(parse_int(meta, "usb_log", "META") == 1, "META reports no USB log")
    if dones:
        done = dones[0]
        check(not [k for k, _ in records if k == "ERROR"],
              "guest emitted an ERROR row in a run that reported DONE passed")
        check(kinds[-1] == "DONE", "DONE is not the last guest record")
        check(done.get("status") == "passed", f"DONE status is {done.get('status')!r}, not passed")
        for key in ("rdram_regs_same", "ri_timing_same", "ri_errors_same", "dom1_same",
                    "vi_off", "island_ok"):
            check(done.get(key) == "1", f"DONE {key} is not 1")
        check(parse_int(done, "cases", "DONE") == len(cases), "DONE completed case count differs")

    # Guest output CRC covers every checksummed record except START/META/DONE.
    crc = 0
    for line in lines:
        kind = line.split(",", 1)[0]
        if kind in ("START", "META", "DONE"):
            continue
        crc = crc32((TOKEN + line + "\n").encode(), crc)
    if dones:
        check(parse_int(dones[0], "crc32", "DONE", 16) == crc,
              "guest output CRC-32 does not match the captured records")

    # Device map.
    maps = [f for k, f in records if k == "MAP"]
    check(len(maps) == 4, f"expected 4 MAP rows, saw {len(maps)}")
    expect_chip = {0: 0, 1: 2, 2: 4, 3: 6}
    expect_id = {0: 0, 1: 2, 2: 4, 3: 4}
    for fields in maps:
        d = parse_int(fields, "domain", "MAP")
        check(parse_int(fields, "base", "MAP", 16) == d * 2 * MIB, f"MAP domain {d} base differs")
        check(parse_int(fields, "bytes", "MAP") == 2 * MIB, f"MAP domain {d} size differs")
        check(parse_int(fields, "selector", "MAP") == 2 * d, f"MAP domain {d} selector differs")
        check(parse_int(fields, "chip", "MAP") == expect_chip[d], f"MAP domain {d} chip differs")
        check(parse_int(fields, "id", "MAP") == expect_id[d], f"MAP domain {d} device id differs")

    # RDRAM registers and RI/DOM1/VI snapshots.
    regs = {"boot": {}, "end": {}}
    for kind, fields in records:
        if kind != "REG":
            continue
        snapshot = fields.get("snapshot")
        d = parse_int(fields, "domain", "REG")
        if snapshot in regs:
            regs[snapshot][d] = fields
    for snapshot in ("boot", "end"):
        check(sorted(regs[snapshot]) == [0, 1, 2, 3], f"REG {snapshot} rows are incomplete")
        for d, fields in regs[snapshot].items():
            check(parse_int(fields, "r6_ras_interval", f"REG {snapshot}", 16) == RAS_RAW,
                  f"REG {snapshot} domain {d} RAS interval differs from 0x040a1c10")
    for d in (0, 1, 2, 3):
        for key in STATIC_REGS:
            if key == "r3_mode":
                check((parse_int(regs["boot"][d], key, "REG", 16) & ~MODE_CC_MASK) ==
                      (parse_int(regs["end"][d], key, "REG", 16) & ~MODE_CC_MASK),
                      f"RDRAM register {key} changed on domain {d} outside the CC field")
                continue
            check(regs["boot"][d].get(key) == regs["end"][d].get(key),
                  f"RDRAM register {key} changed on domain {d}")

    def snapshot(kind: str, name: str) -> dict[str, str] | None:
        for k, fields in records:
            if k == kind and fields.get("snapshot") == name:
                return fields
        return None

    ri_boot, ri_end = snapshot("RI", "boot"), snapshot("RI", "end")
    check(ri_boot is not None and ri_end is not None, "RI boot/end snapshots missing")
    if ri_boot and ri_end:
        for key in RI_STATIC:
            check(ri_boot.get(key) == ri_end.get(key), f"RI register {key} changed during the run")
        boot_refresh = parse_int(ri_boot, "refresh", "RI", 16)
        end_refresh = parse_int(ri_end, "refresh", "RI", 16)
        check(boot_refresh & RI_REFRESH_CONFIG_MASK == EXPECTED_RI_REFRESH & RI_REFRESH_CONFIG_MASK,
              "RI refresh config is not the documented boot value 0x007e3634")
        check(boot_refresh & RI_REFRESH_CONFIG_MASK == end_refresh & RI_REFRESH_CONFIG_MASK,
              "RI refresh config changed during the run")
        check(ri_boot.get("rerror") == ri_end.get("rerror"), "RI read-error register changed")
    dom1 = {"boot": snapshot("DOM1", "boot"), "end": snapshot("DOM1", "end")}
    check(all(dom1.values()), "DOM1 boot/end snapshots missing")
    if all(dom1.values()):
        for name, fields in dom1.items():
            check(fields.get("lat") == "64" and fields.get("pwd") == "18" and
                  fields.get("pgs") == "7" and fields.get("rls") == "3",
                  f"DOM1 {name} tuple is not the boot 64/18/7/3 tuple")
        for key in ("lat", "pwd", "pgs", "rls"):
            check(dom1["boot"].get(key) == dom1["end"].get(key),
                  f"DOM1 field {key} changed during the run")
    for snapshot_name in ("boot", "end"):
        vi = snapshot("VI", snapshot_name)
        check(vi is not None and vi.get("control") == "00000000",
              f"VI {snapshot_name} control is not zero")

    # Recovery-island bounds and address map.
    addrs = {f.get("name"): f for k, f in records if k == "ADDR"}
    check("heap_end" in addrs and parse_int(addrs["heap_end"], "phys", "ADDR", 16) < 0x80000,
          "heap end is outside the island heap bound 0x80000")
    if "stack" in addrs:
        stack = parse_int(addrs["stack"], "phys", "ADDR", 16)
        check(0x80000 <= stack < 0x200000, "stack is outside the island")
    else:
        check(False, "stack address row missing")
    for d in range(4):
        key = f"domain{d}"
        check(key in addrs and parse_int(addrs[key], "phys", "ADDR", 16) == d * 2 * MIB,
              f"address row for domain {d} is missing or wrong")
    check("pi_source" in addrs, "PI source address row missing")

    asset_rows = [f for k, f in records if k == "PI_ASSET"]
    check(len(asset_rows) == 1, f"expected one PI_ASSET row, saw {len(asset_rows)}")
    asset_offset = 0
    if asset_rows:
        asset_offset = parse_int(asset_rows[0], "offset", "PI_ASSET")
        check(0 <= asset_offset < len(payload), "PI source offset is outside the asset")
    if asset_rows and payload:
        check(parse_int(asset_rows[0], "asset_size", "PI_ASSET") == 512 * 1024,
              "PI asset size differs from 512 KiB")
        check(parse_int(asset_rows[0], "source_phys", "PI_ASSET", 16) ==
              parse_int(asset_rows[0], "asset_phys", "PI_ASSET", 16) + asset_offset,
              "PI source is not the aligned asset window")
        check(parse_int(asset_rows[0], "ref_crc32", "PI_ASSET", 16) ==
              payload_prefix_crc(payload[asset_offset:], 256 * 1024),
              "PI 256 KiB reference CRC differs from the payload")

    # Alias rows.
    alias_rows = [f for k, f in records if k == "ALIAS"]
    check(len(alias_rows) == 9, f"expected 9 ALIAS rows, saw {len(alias_rows)}")
    seen_pairs: set[tuple[int, int]] = set()
    for fields in alias_rows:
        pair = fields.get("pair", "")
        if "-mirror800" in pair:
            d = int(pair.split("-")[0])
            sig = [(0xA11A5000 ^ (d * 0x01010101) ^ (w * 0x9E3779B9)) & 0xFFFFFFFF
                   for w in range(16)]
            mirror = b"".join((~value & 0xFFFFFFFF).to_bytes(4, "big") for value in sig)
            check(fields.get("mirror_ok") == "1", f"ALIAS mirror check failed on domain {d}")
            check(parse_int(fields, "mirror_crc", "ALIAS", 16) == crc32(mirror),
                  f"ALIAS mirror CRC differs on domain {d}")
            continue
        a, b = (int(part) for part in pair.split("-"))
        seen_pairs.add((a, b))
        check(fields.get("own_ok") == "1", f"ALIAS own-window check failed for pair {pair}")
        check(fields.get("distinct") == "1", f"ALIAS windows {pair} are not distinct")
    for d in (1, 2, 3):
        for e in (1, 2, 3):
            if d != e:
                check((d, e) in seen_pairs, f"missing ALIAS pair {d}-{e}")

    # ORDER rows list the exact shuffled case order in emission order.
    order_names: list[str] = []
    for kind, fields in records:
        if kind == "ORDER":
            order_names.extend(fields.get("names", "").split(":"))
    check(order_names == [c["name"] for c in cases], "ORDER rows differ from the case list")

    # CASE rows.
    family_index = case_list["family_codes"]
    case_rows = [f for k, f in records if k == "CASE"]
    check(len(case_rows) == len(cases), f"expected {len(cases)} CASE rows, saw {len(case_rows)}")
    summary_cases = []
    for index, case in enumerate(cases):
        if index >= len(case_rows):
            break
        row = case_rows[index]
        label = f"CASE {case['name']}"
        check(row.get("name") == case["name"], f"{label}: name/order mismatch")
        check(parse_int(row, "family", label) == family_index[case["family"]],
              f"{label}: family code mismatch")
        for key in ("domain", "selector", "address", "aux", "operations", "bytes", "transfer_bytes"):
            check(parse_int(row, key, label, 16 if key in ("address", "aux") else 10) == case[key], f"{label}: {key} differs from the case list")
        case_starts = series(row, "start", reps, label)
        ends = series(row, "end", reps, label)
        ticks = series(row, "ticks", reps, label)
        digests = series(row, "data_crc32", reps, label, 16)
        status = series(row, "status", reps, label)
        for rep in range(reps):
            check(((ends[rep] - case_starts[rep]) & 0xFFFFFFFF) == ticks[rep],
                  f"{label}: rep {rep} end-start does not equal ticks")
            check(ticks[rep] > 0, f"{label}: rep {rep} has zero ticks")
            check(status[rep] == 1, f"{label}: rep {rep} guest status is not 1")
            expected = expected_digest(case, cases, payload, asset_offset)
            check(digests[rep] == expected,
                  f"{label}: rep {rep} data CRC {digests[rep]:08x} != expected {expected:08x}")
        media = "onboard" if case["domain"] == 1 else "pak"
        summary_cases.append({
            "name": case["name"],
            "family": case["family"],
            "domain": case["domain"],
            "selector": case["selector"],
            "media": media,
            "bytes": case["bytes"],
            "operations": case["operations"],
            "ticks": ticks,
            "median_ticks": statistics.median(ticks),
            "min_ticks": min(ticks),
            "max_ticks": max(ticks),
            "ticks_per_operation": round(statistics.median(ticks) / case["operations"], 4)
            if case["operations"] else None,
            "bandwidth_bytes_per_s": round(case["bytes"] * COUNT_HZ / statistics.median(ticks), 1)
            if statistics.median(ticks) > 0 else None,
            "data_crc32": f"{digests[0]:08x}",
        })

    # VICHECK rows.
    vicheck = [f for k, f in records if k == "VICHECK"]
    check(len(vicheck) == len(cases), f"expected {len(cases)} VICHECK rows, saw {len(vicheck)}")
    for fields in vicheck:
        check(fields.get("control") == "00000000", "VI control was not zero in a measured window")

    # PATTERN rows.
    pattern_rows = [f for k, f in records if k == "PATTERN"]
    check(len(pattern_rows) == len(patterns), f"expected {len(patterns)} PATTERN rows, saw {len(pattern_rows)}")
    for row, spec in zip(pattern_rows, patterns):
        p = PATTERN_NAMES.index(spec["name"])
        offset = spec["domain"] * 4096 if spec["name"] == "prng" else 0
        words = [pattern_word(p, i + offset) for i in range(spec["bytes"] // 4)]
        check(row.get("pattern") == spec["name"], f"PATTERN order mismatch for {spec['name']}")
        check(parse_int(row, "domain", "PATTERN") == spec["domain"], "PATTERN domain mismatch")
        check(parse_int(row, "mismatches", "PATTERN") == 0, f"PATTERN {spec['name']} mismatches are not 0")
        check(parse_int(row, "data_crc32", "PATTERN", 16) == crc_words(words),
              f"PATTERN {spec['name']} CRC differs")

    # RETENTION rows.
    retention_rows = [f for k, f in records if k == "RETENTION"]
    check(len(retention_rows) == len(retention),
          f"expected {len(retention)} RETENTION rows, saw {len(retention_rows)}")
    retention_summary = []
    for row, spec in zip(retention_rows, retention):
        dwell_i = DWELLS.index(spec["dwell_s"])
        words = [retention_pattern(spec["domain"], i + dwell_i * 4096)
                 for i in range(spec["bytes"] // 4)]
        expected = crc_words(words)
        dwell_ticks = parse_int(row, "dwell_ticks", "RETENTION")
        nominal = spec["dwell_s"] * COUNT_HZ
        check(abs(dwell_ticks - nominal) <= nominal // 100,
              f"RETENTION {spec['dwell_s']}s dwell ticks {dwell_ticks} outside 1% of {nominal}")
        check(parse_int(row, "crc_before", "RETENTION", 16) == expected,
              f"RETENTION {spec['dwell_s']}s domain {spec['domain']} pre-CRC differs")
        check(parse_int(row, "crc_after", "RETENTION", 16) == expected,
              f"RETENTION {spec['dwell_s']}s domain {spec['domain']} post-CRC differs")
        check(parse_int(row, "mismatches", "RETENTION") == 0,
              f"RETENTION {spec['dwell_s']}s domain {spec['domain']} mismatches are not 0")
        retention_summary.append({"dwell_s": spec["dwell_s"], "domain": spec["domain"],
                                  "selector": spec["selector"], "dwell_ticks": dwell_ticks,
                                  "status": "retained"})

    # ISLAND rows.
    island_rows = [f for k, f in records if k == "ISLAND"]
    check(len(island_rows) == 3, f"expected 3 ISLAND rows, saw {len(island_rows)}")
    for fields in island_rows:
        check(fields.get("ok") == "1", f"ISLAND phase {fields.get('phase')} failed")

    # STAGE rows for the two staging families.
    stage_rows = [f for k, f in records if k == "STAGE"]
    staging_cases = {c["name"]: c for c in cases
                     if c["family"] in ("staging_trace", "staging_overlap")}
    check(len(stage_rows) == 2 * len(staging_cases),
          f"expected {2 * len(staging_cases)} STAGE rows, saw {len(stage_rows)}")
    for fields in stage_rows:
        case = staging_cases.get(fields.get("case"))
        check(case is not None, f"STAGE row names unknown case {fields.get('case')!r}")
        if case is None:
            continue
        pi_ticks = parse_int(fields, "pi_ticks", "STAGE")
        sp_ticks = parse_int(fields, "sp_ticks", "STAGE")
        gather_ticks = parse_int(fields, "gather_ticks", "STAGE")
        total_ticks = parse_int(fields, "total_ticks", "STAGE")
        check(pi_ticks > 0, "STAGE PI interval is zero")
        check(sp_ticks > 0, "STAGE SP interval is zero")
        if case["family"] == "staging_trace":
            check(total_ticks == pi_ticks + sp_ticks + gather_ticks,
                  "STAGE trace total does not equal its parts")
        else:
            check(total_ticks == pi_ticks and gather_ticks == 0,
                  "STAGE overlap total does not match its PI wall interval")
            check(sp_ticks <= pi_ticks, "STAGE overlap SP interval exceeds the PI wall interval")

    errors = list(dict.fromkeys(errors))

    # Paired onboard vs Pak medians per family.
    by_family: dict[str, dict[str, list[float]]] = {}
    for row in summary_cases:
        by_family.setdefault(row["family"], {}).setdefault(row["media"], []).append(row["median_ticks"])
    pairing = {}
    for family, media in by_family.items():
        if "onboard" in media and "pak" in media:
            onboard = statistics.median(media["onboard"])
            pak = statistics.median(media["pak"])
            pairing[family] = {
                "onboard_median_ticks": onboard,
                "pak_median_ticks": pak,
                "pak_over_onboard": round(pak / onboard, 4) if onboard else None,
            }

    summary = {
        "schema": "t64_rdram_console_suite_summary_v1",
        "passed": not errors,
        "errors": errors,
        "checks": {
            "pi_windows": len(windows),
            "case_rows": len(case_rows),
            "pattern_rows": len(pattern_rows),
            "retention_rows": len(retention_rows),
            "alias_rows": len(alias_rows),
            "stage_rows": len(stage_rows),
            "guest_output_crc32": f"{crc:08x}",
        },
        "identity": {
            "build_id": receipt.get("build_id"),
            "rom_sha256": receipt.get("rom_sha256"),
            "console_rom": ROM_ID,
            "pi_profile": phase,
            "count_hz_nominal": COUNT_HZ,
            "ras_interval": f"{EXPECTED_RAS:08x}",
            "ri_refresh": f"{EXPECTED_RI_REFRESH:08x}",
            "memory_size_bytes": 8 * MIB,
            "expansion_pak": True,
        },
        "cases": summary_cases,
        "pairing": pairing,
        "retention": retention_summary,
        "scope": {
            "settings": "stock boot timing; no RDRAM or RI timing-register writes",
            "targets": "onboard selector-2 window (0x200000) and Expansion Pak selector-4/6 windows (0x400000, 0x600000)",
            "island": "chip 0 (0x000000-0x1FFFFF) holds code, data, heap and stack; never a timed target",
            "timing": "raw CP0 Count ticks; nominal 46.875 MHz conversion is uncalibrated",
            "cart": "PI source is the 512 KiB ROM asset; cart service time is included in PI intervals",
            "caveat": "one console, one cold boot per arm; medians are within-run repetitions, not thermal repetitions",
        },
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", type=Path, required=True, help="usb_log.txt or usb_guest_raw.txt")
    ap.add_argument("--case-list", type=Path, required=True)
    ap.add_argument("--build-receipt", type=Path, required=True)
    ap.add_argument("--rom", type=Path)
    ap.add_argument("--asset", type=Path, help="suite_pi.bin from the build output")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args(argv)
    try:
        summary = verify(args.log, args.case_list, args.build_receipt, args.rom, args.asset)
    except (OSError, ValueError, KeyError) as exc:
        summary = {"schema": "t64_rdram_console_suite_summary_v1", "passed": False,
                   "errors": [f"{type(exc).__name__}: {exc}"]}
    text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0 if summary.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())

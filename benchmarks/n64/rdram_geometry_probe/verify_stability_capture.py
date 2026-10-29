#!/usr/bin/env python3
"""Strict verifier and three-boot classifier for T64RDGEO stability logs.

HOST only: this checks record structure and consistency. It cannot establish
that a log came from a physical console or explain a changing register bit.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

TOKEN = "T64RDGEO,"
SCHEMA = "t64_rdram_state_stability_v1"
COUNT_HZ = 46_875_000
SNAPSHOTS = 64


class VerifyError(ValueError):
    pass


def rdram_addr(chip: int, reg: int) -> int:
    return 0xA3F00000 + (chip << 10) + (reg << 2)


WORDS: tuple[tuple[str, int], ...] = tuple(
    (f"rdram_chip{chip}_reg{reg}", rdram_addr(chip, reg))
    for chip in (0, 2, 4, 6)
    for reg in (2, 3, 4, 6, 8, 9)
) + (
    ("ri_mode", 0xA4700000),
    ("ri_config", 0xA4700004),
    ("ri_select", 0xA470000C),
    ("ri_refresh", 0xA4700010),
    ("ri_latency", 0xA4700014),
    ("ri_error", 0xA4700018),
    ("pi_lat", 0xA4600014),
    ("pi_pwd", 0xA4600018),
    ("pi_pgs", 0xA460001C),
    ("pi_rls", 0xA4600020),
    ("vi_control", 0xA4400000),
)

# Existing SCO-164 captures emitted these four shifted labels. Accept them at
# the same unchanged addresses, while returning the corrected canonical names.
LEGACY_WORD_NAMES = {
    26: "ri_current_load",
    27: "ri_select",
    28: "ri_refresh",
    29: "ri_latency",
}


def _records(lines: list[str]) -> list[tuple[str, dict[str, str], str]]:
    records = []
    for line_no, line in enumerate(lines, 1):
        count = line.count(TOKEN)
        if not count:
            continue
        if count != 1:
            raise VerifyError(f"line {line_no}: multiple record tokens")
        raw = line[line.index(TOKEN):].rstrip("\r\n")
        if "\x00" in raw or "\t" in raw:
            raise VerifyError(f"line {line_no}: invalid control character")
        parts = raw[len(TOKEN):].split(",")
        kind = parts[0]
        fields: dict[str, str] = {}
        for part in parts[1:]:
            key, sep, value = part.partition("=")
            if not sep or not key or key in fields:
                raise VerifyError(f"line {line_no}: malformed or duplicate field")
            fields[key] = value
        records.append((kind, fields, raw))
    return records


def _exact_fields(kind: str, fields: dict[str, str], expected: set[str]) -> None:
    if set(fields) != expected:
        missing = sorted(expected - set(fields))
        extra = sorted(set(fields) - expected)
        raise VerifyError(f"{kind}: field mismatch: missing={missing}, extra={extra}")


def _decimal(text: str, what: str) -> int:
    if not re.fullmatch(r"0|[1-9][0-9]*", text):
        raise VerifyError(f"{what}: malformed decimal integer")
    return int(text)


def _hex32(text: str, what: str) -> int:
    if not re.fullmatch(r"[0-9a-f]{8}", text):
        raise VerifyError(f"{what}: expected eight lowercase hexadecimal digits")
    return int(text, 16)


def _receipt(receipt: dict) -> None:
    if not isinstance(receipt, dict):
        raise VerifyError("receipt must be a JSON object")
    for key, pattern in (("build_id", r"[A-Za-z0-9._-]{1,80}"),
                         ("source_commit", r"[0-9a-f]{40}"),
                         ("rom_sha256", r"[0-9a-f]{64}")):
        if not isinstance(receipt.get(key), str) or not re.fullmatch(pattern, receipt[key]):
            raise VerifyError(f"receipt {key} is missing or malformed")


def verify(lines: list[str], receipt: dict, boot_id: str) -> dict:
    """Verify one raw capture; boot_id is its externally assigned run label."""
    _receipt(receipt)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", boot_id):
        raise VerifyError("boot_id must be a nonempty capture label")

    records = _records(lines)
    expected_kinds = ["START", "META"] + ["SNAP"] * SNAPSHOTS + ["SUMMARY"] * len(WORDS) + ["DONE", "AUX_IDLE"]
    kinds = [kind for kind, _, _ in records]
    if kinds != expected_kinds:
        raise VerifyError("record sequence must be START, META, 64 ordered SNAPs, 35 ordered SUMMARYs, DONE, AUX_IDLE")

    _, start, _ = records[0]
    _exact_fields("START", start, {"rom", "family", "usb_log"})
    if start != {"rom": SCHEMA, "family": "t64_rdram_geometry_probe_v1", "usb_log": "1"}:
        raise VerifyError("START ROM or USB logging flag mismatch")

    _, meta, _ = records[1]
    _exact_fields("META", meta, {"schema", "build_id", "source_commit", "count_hz", "snapshots", "words",
                                   "duration_ticks", "memory_size", "expanded", "cases", "store_cases"})
    if meta["schema"] != SCHEMA:
        raise VerifyError(f"unsupported schema {meta['schema']!r}")
    if meta["build_id"] != receipt["build_id"] or meta["source_commit"] != receipt["source_commit"]:
        raise VerifyError("META build ID/source commit differs from the build receipt")
    fixed_meta = {"count_hz": str(COUNT_HZ), "snapshots": str(SNAPSHOTS), "words": str(len(WORDS)),
                  "duration_ticks": str(COUNT_HZ), "memory_size": "8388608", "expanded": "1",
                  "cases": "0", "store_cases": "0"}
    if any(meta[key] != value for key, value in fixed_meta.items()):
        raise VerifyError("META mode, geometry, or schedule fields mismatch")

    samples: list[list[int]] = []
    ticks: list[int] = []
    previous = None
    for expected_seq, (kind, fields, _) in enumerate(records[2:2 + SNAPSHOTS]):
        _exact_fields(kind, fields, {"seq", "tick", "words"})
        seq = _decimal(fields["seq"], "SNAP seq")
        if seq != expected_seq:
            raise VerifyError(f"SNAP sequence mismatch: expected {expected_seq}, got {seq}")
        tick = _hex32(fields["tick"], f"SNAP {seq} tick")
        if previous is not None:
            delta = (tick - previous) & 0xFFFFFFFF
            if not 0 < delta < 0x80000000:
                raise VerifyError(f"SNAP {seq}: Count tick is duplicate or out of order")
        previous = tick
        raw_words = fields["words"].split(":")
        if len(raw_words) != len(WORDS):
            raise VerifyError(f"SNAP {seq}: expected {len(WORDS)} words, got {len(raw_words)}")
        samples.append([_hex32(value, f"SNAP {seq} word {i}") for i, value in enumerate(raw_words)])
        ticks.append(tick)

    span = (ticks[-1] - ticks[0]) & 0xFFFFFFFF
    if not COUNT_HZ * 9 // 10 <= span <= COUNT_HZ * 11 // 10:
        raise VerifyError(f"snapshot Count span {span} is outside the preregistered nominal one-second window")

    word_summaries = []
    summary_records = records[2 + SNAPSHOTS:2 + SNAPSHOTS + len(WORDS)]
    for index, ((expected_name, expected_addr), (kind, fields, _)) in enumerate(zip(WORDS, summary_records)):
        _exact_fields(kind, fields, {"word", "addr", "distinct", "values"})
        accepted_names = {expected_name}
        if index in LEGACY_WORD_NAMES:
            accepted_names.add(LEGACY_WORD_NAMES[index])
        if fields["word"] not in accepted_names or fields["addr"] != f"{expected_addr:08x}":
            raise VerifyError(f"SUMMARY {index}: word/address mismatch")
        distinct = _decimal(fields["distinct"], f"SUMMARY {expected_name} distinct")
        if not 1 <= distinct <= SNAPSHOTS:
            raise VerifyError(f"SUMMARY {expected_name}: invalid distinct count")
        entries = []
        seen_values = set()
        for item in fields["values"].split("|"):
            parts = item.split("@")
            if len(parts) != 3:
                raise VerifyError(f"SUMMARY {expected_name}: malformed values entry")
            value = _hex32(parts[0], f"SUMMARY {expected_name} value")
            first_tick = _hex32(parts[1], f"SUMMARY {expected_name} first tick")
            count = _decimal(parts[2], f"SUMMARY {expected_name} count")
            if count == 0 or value in seen_values:
                raise VerifyError(f"SUMMARY {expected_name}: zero count or duplicate value")
            seen_values.add(value)
            entries.append({"value": value, "first_tick": first_tick, "count": count})
        if len(entries) != distinct:
            raise VerifyError(f"SUMMARY {expected_name}: distinct count mismatch")
        expected_entries = []
        seen = {}
        for tick, row in zip(ticks, samples):
            value = row[index]
            if value not in seen:
                seen[value] = {"value": value, "first_tick": tick, "count": 0}
                expected_entries.append(seen[value])
            seen[value]["count"] += 1
        if entries != expected_entries:
            raise VerifyError(f"SUMMARY {expected_name}: values, first ticks, or counts disagree with SNAP records")
        word_summaries.append({"word": expected_name, "captured_word": fields["word"],
                               "legacy_label": fields["word"] != expected_name,
                               "addr": expected_addr, "values": entries,
                               "samples": [row[index] for row in samples]})

    _, done, _ = records[-2]
    _exact_fields("DONE", done, {"status", "snapshots", "summary_words", "cases", "store_cases",
                                  "first_tick", "last_tick", "span_ticks"})
    if done["status"] != "passed" or done["snapshots"] != str(SNAPSHOTS) or done["summary_words"] != str(len(WORDS)):
        raise VerifyError("DONE status/count mismatch")
    if done["cases"] != "0" or done["store_cases"] != "0":
        raise VerifyError("DONE reports matrix cases or store cases")
    if (_hex32(done["first_tick"], "DONE first_tick") != ticks[0]
            or _hex32(done["last_tick"], "DONE last_tick") != ticks[-1]
            or _decimal(done["span_ticks"], "DONE span_ticks") != span):
        raise VerifyError("DONE Count endpoints disagree with SNAP records")

    _, aux, _ = records[-1]
    _exact_fields("AUX_IDLE", aux, {"ready", "waiting_for_host_reboot"})
    if aux["ready"] not in {"0", "1"} or aux["waiting_for_host_reboot"] != "1":
        raise VerifyError("AUX_IDLE is malformed")

    return {"evidence_class": "HOST", "boot_id": boot_id, "schema": SCHEMA,
            "build_id": receipt["build_id"], "source_commit": receipt["source_commit"],
            "rom_sha256": receipt["rom_sha256"], "snapshot_count": SNAPSHOTS,
            "count_span_ticks": span, "snapshot_ticks": ticks, "words": word_summaries}


def classify_three_boots(captures: list[dict]) -> dict:
    """Apply the preregistered per-bit rule to exactly three verified boots."""
    if len(captures) != 3:
        raise VerifyError("classification requires exactly three valid boot captures")
    ids = [capture.get("boot_id") for capture in captures]
    if len(set(ids)) != 3:
        raise VerifyError("classification requires three distinct boot labels")
    identity = {(c.get("build_id"), c.get("source_commit"), c.get("rom_sha256")) for c in captures}
    if len(identity) != 1:
        raise VerifyError("boot captures do not share one ROM/build identity")
    by_boot = [{word["word"]: word for word in capture["words"]} for capture in captures]
    result = []
    for name, addr in WORDS:
        bits = []
        for bit in range(32):
            changes = []
            for capture, words in zip(captures, by_boot):
                samples = words[name]["samples"]
                transition_count = 0
                first = None
                ticks = capture.get("snapshot_ticks")
                if ticks is None or len(ticks) != SNAPSHOTS:
                    raise VerifyError("verified capture is missing raw snapshot ticks")
                for index in range(1, SNAPSHOTS):
                    before, after = (samples[index - 1] >> bit) & 1, (samples[index] >> bit) & 1
                    if before != after:
                        transition_count += 1
                        if first is None:
                            first = {"before": f"{samples[index - 1]:08x}", "after": f"{samples[index]:08x}",
                                     "before_tick": f"{ticks[index - 1]:08x}", "after_tick": f"{ticks[index]:08x}"}
                changes.append({"boot_id": capture["boot_id"], "transition_count": transition_count,
                                "first_transition": first})
            changing_boots = sum(item["transition_count"] > 0 for item in changes)
            all_values = {((sample >> bit) & 1) for capture, words in zip(captures, by_boot)
                          for sample in words[name]["samples"]}
            if changing_boots >= 2:
                classification = "dynamic"
            elif changing_boots == 0 and len(all_values) == 1:
                classification = "sample_stable"
            else:
                classification = "unresolved"
            bits.append({"bit": bit, "classification": classification, "changing_boots": changing_boots,
                         "observed": changes})
        result.append({"word": name, "addr": f"{addr:08x}", "bits": bits})
    return {"evidence_class": "HOST", "classification_rule": "dynamic_in_at_least_2_of_3_boots",
            "boot_ids": ids, "words": result,
            "does_not_show": ["physical execution unless separately established", "cause of any changing bit",
                              "safe mask without authoritative bit documentation", "timing or throughput"]}


def _load_capture(spec: str) -> tuple[str, Path]:
    boot_id, sep, filename = spec.partition("=")
    if not sep or not boot_id or not filename:
        raise argparse.ArgumentTypeError("capture must be BOOT_ID=PATH")
    return boot_id, Path(filename)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path, help="HOST build receipt JSON")
    parser.add_argument("--capture", action="append", required=True, type=_load_capture,
                        metavar="BOOT_ID=PATH", help="raw capture; pass three times to classify")
    parser.add_argument("--rom", type=Path, help="optional ROM file to hash-check against the receipt")
    args = parser.parse_args(argv)
    try:
        receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
        _receipt(receipt)
        if args.rom:
            import hashlib
            actual = hashlib.sha256(args.rom.read_bytes()).hexdigest()
            if actual != receipt["rom_sha256"]:
                raise VerifyError("ROM SHA-256 differs from the build receipt")
        verified = [verify(path.read_text(encoding="utf-8", errors="strict").splitlines(), receipt, boot_id)
                    for boot_id, path in args.capture]
        output = {"captures": verified}
        if len(verified) == 3:
            output["classification"] = classify_three_boots(verified)
        elif len(verified) > 3:
            raise VerifyError("pass one or exactly three captures")
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0
    except (OSError, UnicodeError, json.JSONDecodeError, VerifyError) as exc:
        print(f"verify_stability_capture: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

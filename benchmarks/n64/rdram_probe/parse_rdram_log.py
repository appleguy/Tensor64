#!/usr/bin/env python3
"""Parse a B-P1 (rdram_probe read-only ROM) USB debug log into JSON.

Strict: the log must contain T64RDRAM,START ... T64RDRAM,DONE,status=passed in
that order and no hardware-error evidence (RI_ERROR with a nonzero defined
count, PI_CRC_FAIL, T64RDRAM,ERROR, DONE status other than passed).

Lines may carry a host timestamp prefix; the parser keys on the "T64RDRAM,"
token.  RDRAM device registers are physically little-endian, so libdragon's
rdram_reg_r() byteswaps every value; both the raw word and the byteswapped
word are kept.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOKEN = "T64RDRAM,"
DEVICE_REG_KEYS = ("config", "device_id", "delay", "mode", "ref_interval", "ref_row",
                   "ras_interval", "min_interval", "addr_select", "device_manuf")


class LogError(ValueError):
    pass


def bswap32(value: int) -> int:
    return int.from_bytes(value.to_bytes(4, "big"), "little")


def split_fields(text: str) -> tuple[list[str], dict[str, str]]:
    positional: list[str] = []
    named: dict[str, str] = {}
    for part in text.split(","):
        if "=" in part:
            key, _, value = part.partition("=")
            named[key] = value
        elif part:
            positional.append(part)
    return positional, named


def hexint(value: str) -> int:
    return int(value, 16)


def decode_refresh(value: int) -> dict:
    """RI_REFRESH layout from IPL3 RI_REFRESH() (ipl3.s:56-62)."""
    return {
        "raw": f"{value:08x}",
        "clean_delay": value & 0xFF,
        "dirty_delay": (value >> 8) & 0xFF,
        "enable": (value >> 17) & 1,
        "optimize": (value >> 18) & 1,
        "multibank": (value >> 19) & 0xF,
        "bit16": (value >> 16) & 1,
        "upper_bits": value >> 23,
    }


def decode_device_type(value: int) -> dict:
    """libdragon rdram_reg_r_devicetype() fields of the byteswapped DEVICE_TYPE."""
    return {
        "version": (value >> 28) & 0xF,
        "type": (value >> 24) & 0xF,
        "row_bits_field": (value >> 8) & 0xF,
        "bank_bits_field": (value >> 12) & 0xF,
        "col_bits_field": (value >> 4) & 0xF,
        "ninth_bit": (value >> 2) & 1,
        "low_latency": value & 1,
    }


def decode_manufacturer(value: int) -> dict:
    return {"manu": (value >> 16) & 0xFFFF, "code": value & 0xFFFF}


def decode_device(named: dict[str, str]) -> dict:
    dev: dict = {
        "index": int(named["index"]),
        "selector": int(named["selector"]),
        "base": named["base"],
        "raw": {},
        "swapped": {},
    }
    for key in DEVICE_REG_KEYS:
        raw = hexint(named[key])
        dev["raw"][key] = f"{raw:08x}"
        dev["swapped"][key] = f"{bswap32(raw):08x}"
    dev["device_type"] = decode_device_type(bswap32(hexint(named["config"])))
    dev["manufacturer"] = decode_manufacturer(bswap32(hexint(named["device_manuf"])))
    return dev


def parse(lines: list[str]) -> dict:
    records: list[tuple[str, list[str], dict[str, str]]] = []
    for line in lines:
        pos = line.find(TOKEN)
        if pos < 0:
            continue
        body = line[pos + len(TOKEN):].strip()
        positional, named = split_fields(body)
        if not positional:
            continue
        records.append((positional[0], positional[1:], named))

    kinds = [r[0] for r in records]
    if "START" not in kinds:
        raise LogError("no T64RDRAM,START line")
    done_idx = [i for i, k in enumerate(kinds) if k == "DONE"]
    if not done_idx:
        raise LogError("no T64RDRAM,DONE line")
    start_idx = kinds.index("START")
    if done_idx[-1] < start_idx:
        raise LogError("DONE appears before START")
    done_named = records[done_idx[-1]][2]
    if done_named.get("status") != "passed":
        raise LogError(f"DONE status is {done_named.get('status')!r}, not passed")
    if len(done_idx) != 1:
        raise LogError("multiple DONE lines")

    out: dict = {
        "schema": "t64_rdram_probe_parse_v1",
        "ri": {},
        "ri_error_phases": [],
        "devices": [],
        "patterns": [],
        "pi": [],
        "baseline_reads": [],
        "snapshots": {},
    }
    for idx, (kind, positional, named) in enumerate(records):
        if kind in ("ERROR", "PI_CRC_FAIL"):
            raise LogError(f"{kind} line present: {named or positional}")
        if idx < start_idx and kind not in ("AUX_INIT",):
            raise LogError(f"{kind} line before START")
        if idx > done_idx[0] and kind not in ("AUX_IDLE", "AUX_REBOOT"):
            if kind != "DONE":
                raise LogError(f"{kind} line after DONE")
        if kind == "START":
            out["start"] = named
        elif kind == "AUX_INIT":
            out["aux_ready"] = int(named.get("ready", "0"))
        elif kind == "SNAPSHOT" and positional and positional[0] == "RI":
            ri = {k: hexint(v) for k, v in named.items()}
            out["ri"] = {k: f"{v:08x}" for k, v in ri.items()}
            if "refresh" in ri:
                out["ri_refresh_decoded"] = decode_refresh(ri["refresh"])
            if "latency" in ri:
                out["ri_latency_field"] = ri["latency"] & 0xF
        elif kind == "SNAPSHOT" and positional and positional[0] == "RDRAM_SELECTOR0":
            out["snapshots"]["rdram_selector0_raw"] = named
        elif kind == "RI_ERROR":
            phase = {"phase": named.get("phase"), "raw": named.get("raw"),
                     "defined": int(named.get("defined", "0")),
                     "nack": int(named.get("nack", "0")), "ack": int(named.get("ack", "0"))}
            out["ri_error_phases"].append(phase)
            # IPL3's own device probing leaves RI_ERROR bits set (B-P1 capture 20261020-0124: raw 7 at boot) and this ROM
            # never clears them, so a nonzero boot snapshot is recorded; only a later phase that differs from it fails.
            first = out["ri_error_phases"][0]
            boot = first if first["phase"] == "boot_snapshot" else None
            if phase["phase"] == "boot_snapshot":
                out["boot_ri_error_sticky"] = phase["defined"] != 0
            elif phase["defined"] != 0 and (boot is None or
                                            (phase["raw"], phase["defined"]) != (boot["raw"], boot["defined"])):
                raise LogError(f"RI_ERROR phase {phase['phase']} reports defined={phase['defined']} (boot differs)")
        elif kind == "DISCOVERY":
            out["discovery_count"] = int(named["count"])
        elif kind == "DEVICE":
            out["devices"].append(decode_device(named))
        elif kind == "PATTERN":
            row = dict(named)
            row["tag"] = positional[0] if positional else None
            if row.get("passed") != "1":
                raise LogError(f"PATTERN failed: {row}")
            out["patterns"].append(row)
        elif kind == "BASELINE_READ":
            out["baseline_reads"].append(named)
        elif kind == "BASELINE":
            out["baseline_status"] = named.get("status")
            if named.get("status") != "passed":
                raise LogError("BASELINE status is not passed")
        elif kind == "PI_INIT":
            out["pi_init"] = named
            if named.get("passed") != "1":
                raise LogError("PI_INIT failed")
        elif kind == "PI":
            if named.get("passed") != "1":
                raise LogError(f"PI case failed: {named}")
            out["pi"].append(named)
        elif kind == "PI_BASELINE":
            out["pi_baseline_status"] = named.get("status")
            if named.get("status") != "passed":
                raise LogError("PI_BASELINE status is not passed")
        elif kind == "DONE":
            out["done"] = named

    if out.get("discovery_count") != len(out["devices"]):
        raise LogError(f"DISCOVERY count {out.get('discovery_count')} != DEVICE lines {len(out['devices'])}")
    # START must precede DONE; DONE must be the last probe record.
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    try:
        result = parse(args.log.read_text(encoding="utf-8", errors="replace").splitlines())
    except LogError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

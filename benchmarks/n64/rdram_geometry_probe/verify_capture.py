#!/usr/bin/env python3
"""Strict verifier + summarizer for a B-P2 (rdram_geometry_probe) USB log.

Fails unless: START first, META schema/build id match the build receipt,
every case of the build's case list is present exactly once with 7 reps and
the right n, ORDER matches the build's execution order, the DONE crc32 equals
the CRC-32 of every CASE and ROWREG line (text incl. newline, log order), DONE
status is passed, the PI CRC checks passed and the PI reference CRC equals the
host-computed CRC of the embedded payload window.  Output: summary JSON with
per-case median/p10/p90 ticks per access, ns per access, MB/s and the
overhead-subtracted median.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zlib
from pathlib import Path

TOKEN = "T64RDGEO,"
COUNT_HZ = 46_875_000
SCHEMAS = {"t64_rdram_geometry_v1", "t64_rdram_geometry_v2"}
PI_ASSET_BYTES = 327_680
PI_BYTES = 256 * 1024


class VerifyError(ValueError):
    pass


def fields(text: str) -> dict[str, str]:
    out = {}
    for part in text.split(","):
        if "=" in part:
            k, _, v = part.partition("=")
            out[k] = v
    return out


def payload(size: int) -> bytes:
    """Same generator as benchmarks/n64/gen_pi_payload.py."""
    out = bytearray()
    counter = 0
    while len(out) < size:
        out += hashlib.sha256(b"Tensor64-PI-benchmark-v1" + counter.to_bytes(8, "big")).digest()
        counter += 1
    return bytes(out[:size])


def quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def stats(values: list[float]) -> dict:
    return {"median": quantile(values, 0.5), "p10": quantile(values, 0.1), "p90": quantile(values, 0.9)}


def parse_series(text: str, reps: int, what: str) -> list[int]:
    parts = text.split(":")
    if len(parts) != reps:
        raise VerifyError(f"{what}: expected {reps} values, got {len(parts)}")
    try:
        return [int(p) for p in parts]
    except ValueError as exc:
        raise VerifyError(f"{what}: non-integer value") from exc


def verify(lines: list[str], receipt: dict, case_list: dict) -> dict:
    recs = []
    for line in lines:
        pos = line.find(TOKEN)
        if pos < 0:
            continue
        raw = line[pos:].rstrip("\r\n")
        body = raw[len(TOKEN):]
        kind, _, rest = body.partition(",")
        recs.append((kind, rest, raw + "\n"))
    if not recs or recs[0][0] != "START":
        raise VerifyError("log does not begin with T64RDGEO,START")
    if sum(1 for r in recs if r[0] == "START") != 1:
        raise VerifyError("multiple START lines")
    kinds = [r[0] for r in recs]
    try:
        mi = kinds.index("META")
        ai = kinds.index("ADDR")
        oi = kinds.index("ORDER")
    except ValueError as exc:
        raise VerifyError("strict header requires START, META, ADDR and ORDER") from exc
    if not (0 < mi < ai < oi):
        raise VerifyError("strict header lines are out of order")
    errors = [r for r in recs if r[0] == "ERROR"]
    if errors:
        raise VerifyError("ERROR line(s): " + "; ".join(r[1] for r in errors))
    done = [r for r in recs if r[0] == "DONE"]
    if len(done) != 1:
        raise VerifyError("expected exactly one DONE line")
    done_idx = next(i for i, r in enumerate(recs) if r[0] == "DONE")
    for r in recs[done_idx + 1:]:
        if r[0] != "AUX_IDLE":
            raise VerifyError(f"{r[0]} line after DONE")

    metas = [r for r in recs if r[0] == "META"]
    if len(metas) != 1:
        raise VerifyError("expected exactly one META line")
    meta = fields(metas[0][1])
    schema = meta.get("schema")
    if schema not in SCHEMAS:
        raise VerifyError(f"unsupported META schema {schema!r}")
    if meta.get("build_id") != receipt["build_id"]:
        raise VerifyError(f"META build_id {meta.get('build_id')!r} != receipt {receipt['build_id']!r}")
    if int(meta.get("count_hz", 0)) != COUNT_HZ:
        raise VerifyError("count_hz mismatch")
    cases = case_list["cases"]
    reps = case_list["reps"]
    if int(meta.get("reps", 0)) != reps or int(meta.get("cases", 0)) != len(cases):
        raise VerifyError("META reps/cases mismatch")
    if int(meta.get("memory_size", 0)) != 8 * 1024 * 1024 or meta.get("expanded") != "1":
        raise VerifyError("console is not an 8 MiB expanded system")
    if int(meta["seed"], 0) != case_list["seed"]:
        raise VerifyError("seed mismatch")
    if schema.endswith("_v2") and any(k not in meta for k in
                                         ("vi_control", "vi_origin", "vi_width", "vi_v_current", "vi_moving", "mi_version")):
        raise VerifyError("v2 META is missing VI or MI register fields")

    order: list[str] = []
    for kind, rest, _ in recs:
        if kind == "ORDER":
            f = fields(rest)
            if int(f["start"]) != len(order):
                raise VerifyError("ORDER lines out of sequence")
            order += f["names"].split(":")
    shuffled_count = case_list.get("shuffled_count", len(cases))
    if order != [c["name"] for c in cases[:shuffled_count]]:
        raise VerifyError("ORDER does not match the build case list")

    seen: dict[str, dict] = {}
    crc = 0
    rowreg_lines = 0
    for kind, rest, text in recs:
        if kind == "CASE":
            f = fields(rest)
            name = f.get("name", "")
            if name in seen:
                raise VerifyError(f"duplicate CASE {name}")
            seen[name] = f
            crc = zlib.crc32(text.encode(), crc)
        elif kind == "ROWREG":
            rowreg_lines += 1
            crc = zlib.crc32(text.encode(), crc)
        elif kind == "VIBLANK":
            crc = zlib.crc32(text.encode(), crc)
    expected_names = {c["name"] for c in cases}
    missing = sorted(expected_names - set(seen))
    extra = sorted(set(seen) - expected_names)
    if missing or extra:
        raise VerifyError(f"case list mismatch: missing={missing[:5]} extra={extra[:5]}")

    d = fields(done[0][1])
    if d.get("status") != "passed":
        raise VerifyError(f"DONE status {d.get('status')!r}")
    if int(d.get("cases", -1)) != len(cases):
        raise VerifyError("DONE case count mismatch")
    if int(d["crc32"], 16) != crc:
        raise VerifyError(f"DONE crc32 {d['crc32']} != computed {crc:08x}")

    pi = [fields(r[1]) for r in recs if r[0] == "PI"]
    if len(pi) != 1 or int(pi[0]["failed"]) != 0 or pi[0]["dom1_restored"] != "1":
        raise VerifyError("PI summary line missing or reports failures")
    addr = {fields(r[1])["name"]: fields(r[1]) for r in recs if r[0] == "ADDR"}
    src = addr.get("pi_src_rom")
    if not src:
        raise VerifyError("missing ADDR pi_src_rom")
    off = int(src["phys"], 16) - int(src["asset_base"], 16)
    window = payload(PI_ASSET_BYTES)[off:off + PI_BYTES]
    if len(window) != PI_BYTES:
        raise VerifyError("PI source offset outside the asset")
    host_crc = zlib.crc32(window)
    if int(src["ref_crc32"], 16) != host_crc or int(pi[0]["ref_crc32"], 16) != host_crc:
        raise VerifyError(f"PI reference crc differs from host payload crc {host_crc:08x}")

    # per-case summaries
    by_name = {c["name"]: c for c in cases}
    summary_cases: dict[str, dict] = {}
    for name, f in seen.items():
        c = by_name[name]
        if int(f["n"]) != c["n"] or int(f["reps"]) != reps:
            raise VerifyError(f"{name}: n/reps mismatch")
        totals = parse_series(f["t"], reps, f"{name}.t")
        entry: dict = {"group": c["group"], "n": c["n"], "raw_total_ticks": totals}
        if "phase" in c:
            entry["phase"] = c["phase"]
        if c["kind"] == "CONTEND":
            pi_t = parse_series(f.get("pi_t", ""), reps, f"{name}.pi_t")
            busy = parse_series(f.get("pi_busy_at_sp_end", ""), reps, f"{name}.pi_busy")
            ok = parse_series(f.get("pi_crc_ok", ""), reps, f"{name}.pi_crc_ok")
            if c["dev2"] != 255 and any(v != 1 for v in ok):
                raise VerifyError(f"{name}: PI CRC mismatch in a repetition")
            entry.update(raw_pi_ticks=pi_t, pi_busy_at_sp_end=busy)
            if c["dev"] != 255:
                sp_ns = [t / COUNT_HZ * 1e9 for t in totals]
                entry["sp_ticks"] = stats(totals)
                entry["sp_MBps"] = stats([c["bytes"] / (t / COUNT_HZ) / 1e6 for t in totals])
                entry["sp_ns_per_1k_transfer"] = stats([x / c["n"] for x in sp_ns])
            if c["dev2"] != 255:
                entry["pi_ticks"] = stats(pi_t)
                entry["pi_MBps"] = stats([c["pi_bytes"] / (t / COUNT_HZ) / 1e6 for t in pi_t])
            entry["pi_busy_fraction"] = sum(busy) / reps
        else:
            per = [t / c["n"] for t in totals]
            entry["ticks_per_access"] = stats(per)
            entry["ns_per_access"] = stats([p / COUNT_HZ * 1e9 for p in per])
            if c["bytes"]:
                entry["MBps"] = stats([c["bytes"] / (t / COUNT_HZ) / 1e6 for t in totals])
            entry["seconds_per_rep_median"] = quantile(totals, 0.5) / COUNT_HZ
        summary_cases[name] = entry
    for name, entry in summary_cases.items():
        o = by_name[name]["ovh"]
        if o and "ticks_per_access" in entry:
            ov = summary_cases[o]["ticks_per_access"]["median"]
            sub = entry["ticks_per_access"]["median"] - ov
            entry["overhead_case"] = o
            entry["overhead_subtracted_ticks_per_access_median"] = sub
            entry["overhead_subtracted_ns_per_access_median"] = sub / COUNT_HZ * 1e9

    rowreg = [{"raw_line": r[1]} for r in recs if r[0] == "ROWREG"]
    rowmap = next((fields(r[1]) for r in recs if r[0] == "ROWREG" and r[1].startswith("map,")), {})
    aliases = [fields(r[1]) for r in recs if r[0] == "ROWREG" and r[1].startswith("alias,")]
    if schema.endswith("_v2") and len(aliases) != 8:
        raise VerifyError(f"expected 8 alias ROWREG lines, got {len(aliases)}")
    if schema.endswith("_v2") and not all(k in rowmap for k in ("slices", "expected", "ids")):
        raise VerifyError("v2 ROWREG slice map is missing")
    viblank = [fields(r[1]) for r in recs if r[0] == "VIBLANK"]
    if schema.endswith("_v2") and len(viblank) != 2:
        raise VerifyError(f"expected before/after VIBLANK lines, got {len(viblank)}")
    return {
        "schema": f"t64_rdram_geometry_summary_{schema[-2:]}",
        "build_id": receipt["build_id"],
        "meta": meta,
        "pi_reference_crc32": f"{host_crc:08x}",
        "case_count": len(cases),
        "rowreg_line_count": rowreg_lines,
        "rowreg_lines": rowreg,
        "slice_map": rowmap,
        "alias_lines": aliases,
        "vi": {"meta": {k: meta.get(k) for k in ("vi_control", "vi_origin", "vi_width", "vi_v_current", "vi_moving", "mi_version", "memory_size")},
               "viblank": viblank},
        "cases": summary_cases,
        "evidence_class": "MEASURED-PHYS when captured on the console; otherwise synthetic",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True, help="build_receipt.json from the builder")
    ap.add_argument("--case-list", type=Path, help="default: case_list.json next to the receipt")
    ap.add_argument("-o", "--output", type=Path)
    args = ap.parse_args()
    receipt = json.loads(args.receipt.read_text())
    cl = args.case_list or args.receipt.with_name("case_list.json")
    if receipt.get("case_list_sha256") and hashlib.sha256(cl.read_bytes()).hexdigest() != receipt["case_list_sha256"]:
        print("FAIL: case_list.json does not match the build receipt", file=sys.stderr)
        return 1
    try:
        result = verify(args.log.read_text(encoding="utf-8", errors="replace").splitlines(), receipt,
                        json.loads(cl.read_text()))
    except (VerifyError, KeyError, ValueError) as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

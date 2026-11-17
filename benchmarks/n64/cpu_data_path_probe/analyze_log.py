#!/usr/bin/env python3
"""Turn a cpu_data_path_probe log (Ares ISViewer or SC64 USB) into MB/s tables.

Usage: analyze_log.py LOG --evidence {EMU,PHYS} [--json OUT] [--md OUT]
MB/s are decimal; ticks are CP0 Count at the logged ticks_per_sec. The
evidence label is carried through untouched: EMU numbers are never timing
evidence for the physical console.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

SAMPLE = re.compile(r"T64CPU,S,(.*)$")
START = re.compile(r"T64CPU,START,(.*)$")
DONE = re.compile(r"T64CPU,DONE,ok=(\d+),fail=(\d+),conflict_bad=(\d+)(?:,expected_invalid=(\d+))?")
ROW = re.compile(r"T64CPU,ROW,id=(\d+),name=([a-z0-9_]+),bytes=(\d+),desc=(.*)$")
CONDS = ("solo", "pi", "sp", "sp_compute", "pisp")
SP_DMA_BYTES = 2048


def kv(text: str) -> dict:
    out = {}
    for part in text.strip().split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


def parse(log: Path) -> dict:
    start, done, rows, samples = None, None, {}, []
    for line in log.read_text(errors="replace").splitlines():
        if m := START.search(line):
            start = kv(m.group(1))
        elif m := ROW.search(line):
            rows[m.group(2)] = {"id": int(m.group(1)), "bytes": int(m.group(3)), "desc": m.group(4).strip()}
        elif m := SAMPLE.search(line):
            d = kv(m.group(1))
            samples.append({
                "row": d["row"], "cond": d["cond"], "rep": int(d["rep"]), "bytes": int(d["bytes"]),
                "ticks": int(d["ticks"]), "ok": int(d["ok"]), "pi_busy_end": int(d["pi_busy_end"]),
                "pi_dram_delta": int(d["pi_dram_delta"]), "sp_dmas": int(d["sp_dmas"]),
                "sp_ok": int(d["sp_ok"]), "pi_data_ok": int(d["pi_data_ok"]), "conflict": int(d["conflict"]),
                "sp_compute_iters": int(d.get("sp_compute_iters", "0")),
                "expected_invalid": int(d.get("expected_invalid", "0")),
                "invalid_reason": d.get("invalid_reason", "none"),
            })
        elif m := DONE.search(line):
            done = {"ok": int(m.group(1)), "fail": int(m.group(2)), "conflict_bad": int(m.group(3)),
                    "expected_invalid": int(m.group(4) or 0)}
    if start is None:
        raise ValueError("no T64CPU,START line")
    return {"start": start, "done": done, "rows": rows, "samples": samples,
            "expected_invalid_count": sum(s["expected_invalid"] for s in samples)}


def summarize(parsed: dict) -> dict:
    tps = int(parsed["start"]["ticks_per_sec"])
    groups: dict[tuple[str, str], list[dict]] = {}
    for s in parsed["samples"]:
        groups.setdefault((s["row"], s["cond"]), []).append(s)
    table = []
    for (row, cond), ss in groups.items():
        ticks = [s["ticks"] for s in ss]
        med = statistics.median(ticks)
        nbytes = ss[0]["bytes"]
        with_pi = cond in ("pi", "pisp")
        with_sp_dma = cond in ("sp", "pisp")
        with_sp = with_sp_dma or cond == "sp_compute"
        expected_invalid = any(s["expected_invalid"] for s in ss)
        invalid_reasons = sorted({s["invalid_reason"] for s in ss if s["expected_invalid"]})
        entry = {
            "row": row, "cond": cond, "n": len(ss), "bytes": nbytes,
            "ticks_median": med, "ticks_min": min(ticks), "ticks_max": max(ticks),
            "mbps_median": (nbytes * tps / med / 1e6) if nbytes and med else None,
            "data_ok": all(s["ok"] for s in ss),
            "expected_invalid": expected_invalid,
            "expected_invalid_reason": ",".join(invalid_reasons) if invalid_reasons else None,
            "conflict_row": bool(ss[0]["conflict"]),
            "pi_busy_whole_window": all(s["pi_busy_end"] for s in ss) if with_pi else None,
            "pi_data_ok": all(s["pi_data_ok"] for s in ss) if with_pi else None,
            "sp_active_whole_window": all(s["sp_ok"] for s in ss) if with_sp else None,
            "sp_dma_zero": all(s["sp_dmas"] == 0 for s in ss) if cond == "sp_compute" else None,
            "sp_compute_iters_median": statistics.median(s["sp_compute_iters"] for s in ss) if cond == "sp_compute" else None,
            "pi_window_mbps_median": statistics.median(s["pi_dram_delta"] * tps / s["ticks"] / 1e6 for s in ss) if with_pi else None,
            "sp_window_mbps_median": statistics.median(s["sp_dmas"] * SP_DMA_BYTES * tps / s["ticks"] / 1e6 for s in ss) if with_sp_dma else None,
        }
        table.append(entry)
    solo = {e["row"]: e["ticks_median"] for e in table if e["cond"] == "solo"}
    for e in table:
        base = solo.get(e["row"])
        e["cpu_time_vs_solo"] = (e["ticks_median"] / base) if base and e["row"] != "idle" else None
    order = {name: meta["id"] for name, meta in parsed["rows"].items()}
    table.sort(key=lambda e: (order.get(e["row"], 99), CONDS.index(e["cond"])))
    return {"ticks_per_sec": tps, "table": table}


def markdown(summary: dict, evidence: str) -> str:
    by = {(e["row"], e["cond"]): e for e in summary["table"]}
    rows = []
    for e in summary["table"]:
        if e["row"] not in [r[0] for r in rows]:
            rows.append((e["row"], e["bytes"]))

    def cell(row: str, cond: str) -> str:
        e = by.get((row, cond))
        if not e:
            return "-"
        if e["mbps_median"] is None:
            return "n/a"
        if e["expected_invalid"]:
            flag = f" (EXPECTED INVALID: {e['expected_invalid_reason']})"
        else:
            flag = "" if e["data_ok"] else (" (conflict: data bad)" if e["conflict_row"] else " (DATA BAD)")
        valid = ""
        if e["pi_busy_whole_window"] is False:
            valid += " (PI idle by end)"
        if e["sp_active_whole_window"] is False:
            valid += " (SP inactive)"
        if e["sp_dma_zero"] is True:
            valid += " (SP active; no DMA)"
        if e["sp_dma_zero"] is False:
            valid += " (unexpected SP DMA)"
        return f"{e['mbps_median']:.2f}{flag}{valid}"

    out = [f"| row ({evidence}) | bytes | solo MB/s | +PI MB/s | +SP DMA MB/s | +SP compute MB/s | +PI+SP MB/s | PI+SP CPU time vs solo |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row, nbytes in rows:
        e = by.get((row, "pisp"))
        slow = f"{e['cpu_time_vs_solo']:.3f}x" if e and e["cpu_time_vs_solo"] else "-"
        out.append(f"| {row} | {nbytes} | {cell(row, 'solo')} | {cell(row, 'pi')} | {cell(row, 'sp')} | {cell(row, 'sp_compute')} | {cell(row, 'pisp')} | {slow} |")
    out += ["", f"| row ({evidence}) | PI MB/s in window (+PI) | PI MB/s (+PI+SP) | SP DMA MB/s (+SP) | SP DMA MB/s (+PI+SP) | SP compute iterations (+SP compute) |",
            "|---|---:|---:|---:|---:|---:|"]

    def f(v):
        return "-" if v is None else f"{v:.2f}"
    for row, _ in rows:
        a, b = by.get((row, "pi"), {}), by.get((row, "pisp"), {})
        c, d, compute = by.get((row, "sp"), {}), by.get((row, "pisp"), {}), by.get((row, "sp_compute"), {})
        out.append(f"| {row} | {f(a.get('pi_window_mbps_median'))} | {f(b.get('pi_window_mbps_median'))} | "
                   f"{f(c.get('sp_window_mbps_median'))} | {f(d.get('sp_window_mbps_median'))} | {f(compute.get('sp_compute_iters_median'))} |")
    return "\n".join(out) + "\n"


def analyze(log: Path, evidence: str, rom: Path | None = None) -> dict:
    parsed = parse(log)
    summary = summarize(parsed)
    return {
        "evidence": evidence,
        "log": str(log),
        "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
        "rom_sha256": hashlib.sha256(rom.read_bytes()).hexdigest() if rom and rom.is_file() else None,
        "start": parsed["start"], "done": parsed["done"], "rows": parsed["rows"],
        "sample_count": len(parsed["samples"]), "expected_invalid_count": parsed["expected_invalid_count"], **summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--evidence", required=True, choices=("EMU", "PHYS"))
    ap.add_argument("--rom", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--md", type=Path)
    a = ap.parse_args()
    res = analyze(a.log, a.evidence, a.rom)
    md = markdown(res, a.evidence)
    if a.json:
        a.json.write_text(json.dumps(res, indent=2) + "\n")
    if a.md:
        a.md.write_text(md)
    print(md)


if __name__ == "__main__":
    main()

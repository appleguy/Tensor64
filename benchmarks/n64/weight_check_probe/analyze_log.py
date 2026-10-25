#!/usr/bin/env python3
"""Validate a weight-check probe log against the pre-registered predictions (fail closed).

Predictions: docs/research_notes/2026-10-24_fast_pi_per_pack_check_design_v1.md, section "Predictions" (written before any
build). A log from Ares is EMULATOR evidence (functional counts only; ticks are not physical timing). A console capture
must start with the line `PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED` (written by run_console.py), which switches the label.
Exit status 0 only if every one of the 12 (kind, phase) cells equals the prediction and the PACK lines agree with the PHASE lines.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import sys

KINDS = ("crc32", "fl64", "sig16")
PHASES = ("C", "R", "U", "M")
TPS = 46875000
FAST_PI, SLOW_PI = "5.4.15.0", "5.5.15.1"
COUNTS = ("packs", "detected", "rereads", "recovered", "failed", "undetected", "false_pos")


def _cell(packs, detected, rereads, recovered, failed, undetected, false_pos, residual_words):
    return dict(packs=packs, detected=detected, rereads=rereads, recovered=recovered, failed=failed,
                undetected=undetected, false_pos=false_pos, residual_words=residual_words)


def predictions() -> dict:
    """Per-kind, per-phase counts from the note's table. sig16 misses the 16-byte-apart swap (2 residual words)."""
    p = {}
    for kind in KINDS:
        p[(kind, "C")] = _cell(6, 0, 0, 0, 0, 0, 0, 0)
        p[(kind, "R")] = _cell(6, 2, 2, 2, 0, 0, 0, 0)
        p[(kind, "U")] = _cell(5, 1, 1, 0, 1, 0, 0, 0)
        p[(kind, "M")] = _cell(3, 3, 3, 3, 0, 0, 0, 0)
    p[("sig16", "M")] = _cell(3, 2, 2, 2, 0, 1, 0, 2)
    return p


def _fields(line: str) -> dict:
    return dict(f.split("=", 1) for f in line.split(",")[2:])


def parse(path: Path):
    lines = path.read_text().splitlines()
    digests = [s.split("=", 1)[1] for s in lines if s.startswith("ROM_SHA256=")]
    if len(digests) != 1 or not re.fullmatch(r"[0-9a-f]{64}", digests[0]):
        raise ValueError("missing or malformed ROM SHA256 attestation")
    rom = Path(__file__).with_name("weight_check_probe.z64")
    if hashlib.sha256(rom.read_bytes()).hexdigest() != digests[0]:
        raise ValueError("stale log: ROM digest differs")
    starts = [s for s in lines if s.startswith("T64WC,START,")]
    if len(starts) != 1 or lines.count("T64WC,DONE,ok=1,dom1_bad=0") != 1:
        raise ValueError("missing/duplicate START or successful DONE marker")
    meta = _fields(starts[0])
    if (int(meta["packs"]), int(meta["pack_bytes"]), int(meta["kinds"]), int(meta["phases"])) != (6, 1378688, 3, 4):
        raise ValueError("unsupported pack geometry or configuration")
    phases = []
    packs = []
    for line in lines:
        if line.startswith("T64WC,PHASE,"):
            f = _fields(line)
            row = {k: int(v) for k, v in f.items() if k not in ("kind", "phase")}
            row["kind"], row["phase"] = f["kind"], f["phase"]
            phases.append(row)
        elif line.startswith("T64WC,PACK,"):
            f = _fields(line)
            row = {k: int(v) for k, v in f.items() if k not in ("kind", "phase", "pi")}
            row["kind"], row["phase"], row["pi"] = f["kind"], f["phase"], f["pi"]
            packs.append(row)
    if [(r["kind"], r["phase"]) for r in phases] != [(k, ph) for k in KINDS for ph in PHASES]:
        raise ValueError("PHASE lines incomplete, duplicated or out of order")
    return digests[0], lines, phases, packs


def cross_check(phase: dict, packs: list) -> None:
    """The PACK lines of a phase must reproduce its PHASE counters (the ROM prints both from the same state)."""
    mine = [p for p in packs if p["kind"] == phase["kind"] and p["phase"] == phase["phase"]]
    first = [p for p in mine if p["read"] == 1]
    second = [p for p in mine if p["read"] == 2]
    # DOM1 LAT.PWD.PGS.RLS read back at DMA issue: first reads fast (5,4,15,0), re-reads slow (5,5,15,1)
    if any(p["pi"] != FAST_PI for p in first) or any(p["pi"] != SLOW_PI for p in second):
        raise ValueError(f"{phase['kind']}/{phase['phase']}: a read ran at the wrong PI timing")
    derived = {
        "packs": len(first),
        "detected": sum(1 for p in first if p["check_ok"] == 0),
        "rereads": len(second),
        "false_pos": sum(1 for p in first if p["check_ok"] == 0 and p["truth_words"] == 0),
        "failed": sum(1 for p in second if p["check_ok"] == 0),
    }
    undetected = sum(1 for p in first if p["check_ok"] == 1 and p["truth_words"] > 0)
    undetected += sum(1 for p in second if p["check_ok"] == 1 and p["truth_words"] > 0)
    derived["undetected"] = undetected
    derived["recovered"] = sum(1 for p in second if p["check_ok"] == 1 and p["truth_words"] == 0)
    derived["residual_words"] = sum(p["truth_words"] for p in mine if p["check_ok"] == 1)
    for k, v in derived.items():
        if phase[k] != v:
            raise ValueError(f"{phase['kind']}/{phase['phase']}: PHASE {k}={phase[k]} but PACK lines give {v}")


def analyze(path: Path) -> dict:
    digest, lines, phases, packs = parse(path)
    console = any(l.startswith("PHYSICAL-CONSOLE-CAPTURE") for l in lines)
    evidence = "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED" if console else "ARES-EMU-v148; never MEASURED-PHYS"
    want = predictions()
    cells, mismatches = [], []
    for ph in phases:
        cross_check(ph, packs)
        if ph["dma_timeouts"] != 0 or ph["slow_final_ok"] != 1 or ph["fast_readback_ok"] != ph["fast_switches"]:
            raise ValueError(f"{ph['kind']}/{ph['phase']}: DMA timeout or PI timing readback failure")
        exp = want[(ph["kind"], ph["phase"])]
        got = {k: ph[k] for k in exp}
        ok = got == exp
        if not ok:
            mismatches.append((ph["kind"], ph["phase"], got, exp))
        n = max(ph["packs"], 1)
        cells.append({
            "kind": ph["kind"], "phase": ph["phase"], "matches_prediction": ok, "counts": got, "predicted": exp,
            "per_pack_first_read": {
                "dma_ms": round(ph["ticks_dma"] / TPS * 1000 / n, 3),
                "verify_ms": round(ph["ticks_verify"] / TPS * 1000 / n, 3),
            },
            "reread_ms_total": round(ph["ticks_reread"] / TPS * 1000, 3),
        })
    if mismatches:
        raise ValueError("counts differ from the pre-registered predictions: " + json.dumps(mismatches))
    return {
        "evidence": evidence, "rom_sha256": digest, "cells": len(cells), "all_cells_match_prediction": True,
        "pack_lines": len(packs), "cells_detail": cells,
        "warnings": [
            "Counts are functional (Ares) unless the evidence label says PHYSICAL; Ares ticks are not hardware timing",
            "Faults are injected through the uncached alias after a correct DMA; no real PI bit error has been observed (0 in 2,816 MiB)",
            "sig16 is the lane sum computed on the CPU (the value the RSP lqv+vaddc sequence would produce), not an RSP run",
        ],
    }


if __name__ == "__main__":
    log = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("ares_run.log")
    print(json.dumps(analyze(log), indent=2))

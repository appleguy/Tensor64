#!/usr/bin/env python3
"""Validate and summarize RSP DMA-stopwatch logs (fail closed); Ares is not physical evidence.

Variants: 0 nodma (A), 1 pf8, 2 pf, 3 pfact, 4 pfout, 5 all. Order per fixture: for arm 1..5,
for length 64/256/1024: A, arm, arm, A. Slopes are CPU Count ticks per 2,048-MAC tile (x4/3 =
nominal RSP-clock equivalents, wall time incl. setup, not an issue-cycle counter).
"""
from __future__ import annotations
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics as st

NAMES = {0: "nodma", 1: "pf8", 2: "pf", 3: "pfact", 4: "pfout", 5: "all"}
LENS = (64, 256, 1024)
FIXTURES = 4
T95 = 3.182  # Student t, df = FIXTURES - 1
EVIDENCE = ("ARES-EMU-v148; never MEASURED-PHYS", "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED")


def expected_sequence():
    for fixture in range(FIXTURES):
        for arm in range(1, 6):
            for tiles in LENS:
                for trial, variant in enumerate((0, arm, arm, 0)):
                    yield (fixture, arm, trial, variant, tiles)


def parse(path: Path):
    lines = path.read_text().splitlines()
    digests = [s.split("=", 1)[1] for s in lines if s.startswith("ROM_SHA256=")]
    if len(digests) != 1 or not re.fullmatch(r"[0-9a-f]{64}", digests[0]):
        raise ValueError("missing or malformed ROM SHA256 attestation")
    rom = Path(__file__).with_name("rsp_dma_stopwatch_probe.z64")
    if hashlib.sha256(rom.read_bytes()).hexdigest() != digests[0]:
        raise ValueError("stale log: ROM digest differs")
    starts = [s for s in lines if s.startswith("T64RSP,START,")]
    if len(starts) != 1 or lines.count("T64RSP,DONE,ok=1") != 1:
        raise ValueError("missing/duplicate START or successful DONE marker")
    meta = dict(p.split("=", 1) for p in starts[0].split(",")[2:])
    if int(meta["fixture_count"]) != FIXTURES or meta["mode"] != "SP_DMA_IN_TIMED_TILE":
        raise ValueError("unsupported version/fixture configuration")
    rows = []
    for line in lines:
        if not line.startswith("T64RSP,SAMPLE,"):
            continue
        f = dict(p.split("=", 1) for p in line.split(",")[2:])
        row = {k: int(f[k]) for k in ("fixture", "phase", "trial", "variant", "tiles", "ticks", "errors", "dmabad")}
        row["hash"] = f["hash"]
        if row["errors"] or row["dmabad"] or row["ticks"] <= 0 or not re.fullmatch(r"[0-9a-f]{8}", row["hash"]):
            raise ValueError(f"invalid sample: {row}")
        rows.append(row)
    actual = [(r["fixture"], r["phase"], r["trial"], r["variant"], r["tiles"]) for r in rows]
    if actual != list(expected_sequence()):
        raise ValueError(f"incomplete, duplicate or out-of-order ABBA: got={len(actual)}")
    by_fixture = defaultdict(set)
    for r in rows:
        by_fixture[r["fixture"]].add(r["hash"])
    if any(len(by_fixture[f]) != 1 for f in range(FIXTURES)):
        raise ValueError("same fixture yielded inconsistent output hashes")
    return digests[0], rows, by_fixture


def slope(rows, fixture, variant):
    med = {t: st.median([r["ticks"] for r in rows if r["fixture"] == fixture and r["variant"] == variant and r["tiles"] == t])
           for t in (LENS[0], LENS[-1])}
    return (med[LENS[-1]] - med[LENS[0]]) / (LENS[-1] - LENS[0])


def ci(values):
    m = st.mean(values)
    h = T95 * st.stdev(values) / math.sqrt(len(values))
    return {"per_fixture": [round(v, 4) for v in values], "mean_ticks": round(m, 4), "ci95_ticks": round(h, 4),
            "mean_rsp_clk": round(m * 4 / 3, 3), "ci95_rsp_clk": round(h * 4 / 3, 3)}


def analyze(path: Path, evidence: str = EVIDENCE[0]) -> dict:
    if evidence not in EVIDENCE:
        raise ValueError("invalid evidence label")
    digest, rows, by_fixture = parse(path)
    per = {NAMES[v]: [slope(rows, f, v) for f in range(FIXTURES)] for v in NAMES}
    mean = {n: st.mean(x) for n, x in per.items()}
    vs_a = {n: ci([per[n][f] - per["nodma"][f] for f in range(FIXTURES)]) for n in NAMES.values() if n != "nodma"}
    causes = {
        "dma_issue_path_pf8_minus_nodma": vs_a["pf8"],
        "1KiB_transfer_exposure_pf_minus_pf8": ci([per["pf"][f] - per["pf8"][f] for f in range(FIXTURES)]),
        "weight_prefetch_total_pf_minus_nodma": vs_a["pf"],
        "blocking_128B_activation_pfact_minus_pf": ci([per["pfact"][f] - per["pf"][f] for f in range(FIXTURES)]),
        "output_128B_dma_pfout_minus_pf": ci([per["pfout"][f] - per["pf"][f] for f in range(FIXTURES)]),
        "interaction_all_minus_pfact_minus_pfout_plus_pf": ci(
            [per["all"][f] - per["pfact"][f] - per["pfout"][f] + per["pf"][f] for f in range(FIXTURES)]),
        "all_dma_minus_nodma": vs_a["all"],
    }
    g = defaultdict(dict)
    for r in rows:
        g[(r["fixture"], r["phase"], r["tiles"])][r["trial"]] = r["ticks"]
    drift = {f"{NAMES[a]}_tiles{t}": [g[(f, a, t)][3] - g[(f, a, t)][0] for f in range(FIXTURES)]
             for a in range(1, 6) for t in LENS}
    return {
        "evidence": evidence, "rom_sha256": digest, "samples": len(rows), "errors": 0, "dma_proof_failures": 0,
        "fixtures": FIXTURES,
        "oracle_output_hash_by_fixture": {str(f): next(iter(by_fixture[f])) for f in range(FIXTURES)},
        "slope_ticks_per_tile_mean": {n: round(v, 4) for n, v in mean.items()},
        "slope_rsp_clk_equiv_per_tile_mean": {n: round(v * 4 / 3, 3) for n, v in mean.items()},
        "arm_minus_nodma": vs_a,
        "cause_deltas": causes,
        "abba_A_last_minus_A_first_ticks": drift,
        "warnings": [
            "CP0 Count wall is not an active RSP issue counter; tile includes harness reset/preload/store",
            "pfout is one 128 B output DMA per tile (1 group per chunk): production amortizes it over K/64 groups",
            ("Ares is an emulator; its DMA timing is not hardware evidence" if evidence.startswith("ARES-") else
             "Physical console USB capture; unreviewed until audit gaps in the note are closed"),
        ],
    }


if __name__ == "__main__":
    print(json.dumps(analyze(Path(__file__).with_name("ares_run.log")), indent=2))

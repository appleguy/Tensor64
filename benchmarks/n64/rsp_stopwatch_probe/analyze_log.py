#!/usr/bin/env python3
"""Summarize RSP stopwatch logs without promoting Ares to physical evidence."""
from __future__ import annotations
from collections import defaultdict
import json
from pathlib import Path
import re
import statistics as st

NAMES = {0: "baseline", 1: "early", 2: "hoist", 3: "empty"}


def analyze(path: Path) -> dict:
    lines = path.read_text().splitlines()
    if "T64RSP,DONE,ok=1" not in lines:
        raise ValueError("not a completed passing stopwatch capture")
    m = []
    for line in lines:
        if not line.startswith("T64RSP,SAMPLE,"):
            continue
        fields = dict(p.split("=", 1) for p in line.split(",")[2:])
        row = {k:int(fields[k], 0) for k in
               ("fixture", "phase", "trial", "variant", "tiles", "ticks", "errors")}
        row["hash"] = fields["hash"]
        if row["errors"]:
            raise ValueError(f"nonexact output: {row}")
        m.append(row)
    if len(m) != 81:
        raise ValueError(f"expected 81 samples, got {len(m)}")
    groups = defaultdict(list)
    for row in m:
        groups[(row["variant"], row["tiles"])].append(row["ticks"])
    medians = {name: {str(t): round(st.median(groups[(vid,t)]), 2)
                       for t in (64,256,1024)}
               for vid,name in NAMES.items()}
    slopes = {name: round((medians[name]["1024"] - medians[name]["64"]) / 960, 5)
              for name in NAMES.values()}
    # CPU Count is 46.875 MHz nominal. Translate slope to nominal RSP-equivalent
    # clocks at 62.5 MHz; this remains emulator WALL timing including outer setup.
    rsp_equiv = {name: round(slope * (4/3), 5) for name,slope in slopes.items()}
    paired = {}
    for vid in (1,2):
        differences = []
        for fixture in range(3):
            for length in (64,256,1024):
                values = {r["trial"]:r["ticks"] for r in m
                          if r["fixture"]==fixture and r["phase"]==vid
                          and r["tiles"]==length}
                assert len(values)==4
                differences.append({
                    "fixture":fixture, "length":length,
                    "candidate_minus_baseline_count_ticks":
                        round((values[1]+values[2]-values[0]-values[3])/2, 2),
                })
        paired[NAMES[vid]] = differences
    assert len({r["hash"] for r in m if r["variant"] != 3 and r["fixture"]==0}) == 1
    return {
        "evidence": "ARES-EMU-v148; never MEASURED-PHYS",
        "samples":len(m),
        "errors":0,
        "medians_cpu_count_ticks":medians,
        "slopes_cpu_count_ticks_per_2048mac_tile":slopes,
        "slope_nominal_rsp_equiv_clocks_per_tile_INCLUDES_outer_setup":rsp_equiv,
        "paired_candidate_minus_baseline_cpu_count_ticks":paired,
        "warnings":[
            "CP0 Count wall is not an active RSP issue counter",
            "Each 2048-MAC tile also repeats fixture reset/preload/output store; "
            "the empty-loop slope can bound setup overhead but does not prove "
            "which RSP hazards consume specific clocks",
            "Ares is an emulator, not hardware timing evidence",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(analyze(Path(__file__).with_name("ares_run.log")), indent=2))

#!/usr/bin/env python3
"""Read a C2K guest receipt and raw Ares RSP interpreter profile together."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.c2k_rsp_link_audit import get_blobs


def kernel_slots(audit, slots):
    """Attribute issue slots by the linked PC and opcode, not by PC alone."""
    linked = get_blobs(Path(audit["elf"]))
    owners = defaultdict(set)
    gemv_overlay = audit["blobs"]["rsp_scaled_i4"]
    if "rsp_attention_kv" in linked:
        names = dict(
            rsp_scaled_i4=("gemv_batch",) if len(gemv_overlay["commands"]) == 1 else ("gemv_run", "gemv_batch"),
            rsp_attention_kv=("key", "value"),
        )
    else:
        names = dict(rsp_scaled_i4=("gemv_batch", "key", "value"))
    for overlay, commands in names.items():
        image = linked[overlay][0]
        starts = [int(cmd["pc"], 16) for cmd in audit["blobs"][overlay]["commands"]]
        ends = starts[1:] + [len(image)]
        for name, start, end in zip(commands, starts, ends, strict=True):
            for pc in range(start, end, 4):
                owners[pc, image[pc:pc+4].hex()].add(name)
    info = defaultdict(lambda: dict(clocks=0, dual=0, slots=0))
    for row in slots:
        candidates = owners[int(row["pc"], 16), row["instruction"]]
        if not candidates:
            continue
        key = next(iter(candidates)) if len(candidates) == 1 else "shared_opcode_at_overlay_pc"
        info[key]["clocks"] += int(row["clocks"])
        info[key]["slots"] += int(row["count"])
        info[key]["dual"] += int(row["dual"])
    return {k: dict(local_issue_rsp_cycles=v["clocks"]/3, dual_issued_ops=v["dual"],
                    first_slots=v["slots"]) for k, v in info.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--linked", type=Path, required=True, help="c2k_rsp_link_audit JSON")
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True, help="T64_RSP_PROFILE prefix")
    p.add_argument("--expected-switches-per-step", type=int, required=True)
    p.add_argument("--cold-loads", type=int, default=1)
    a = p.parse_args()
    receipt = json.loads(a.receipt.read_text())
    audit = json.loads(a.linked.read_text())
    lines = a.log.read_text().splitlines()
    rom_hash = receipt["rom_sha256"]
    if (rom_hash != audit["rom_sha256"] or f"ROM_SHA256={rom_hash}" not in lines
            or "STATUS,heldout_x5_v6,passed" not in lines):
        raise ValueError("unbound or failed replay")
    n = sum(int(re.search(r",tokens=(\d+)", ln)[1])
            for ln in lines if ln.startswith("T64BENCH,CDB3_MAP,"))
    if n != len(receipt["prompts"]) * (receipt["prompt_len"] + receipt["decode_tokens"] - 1):
        raise ValueError("unexpected guest step count")
    table = {k: [] for k in ("wall", "rsp_wait", "pi_wait", "sd_io")}
    for ln in lines:
        if ln.startswith("T64BENCH,CDB3_TOK,"):
            for k, values in table.items():
                values.append(int(re.search(f",{k}=(\\d+)", ln)[1]))
    if [len(xs) for xs in table.values()] != [len(receipt["prompts"]) * receipt["decode_tokens"]] * 4:
        raise ValueError("timed token count differs")
    with Path(str(a.profile) + ".pc.tsv").open() as f:
        slots = list(csv.DictReader(f, dialect="excel-tab"))
    with Path(str(a.profile) + ".runs.tsv").open() as f:
        runs = list(csv.DictReader(f, dialect="excel-tab"))
    if not slots or not runs:
        raise ValueError("missing profiler records")
    entry = audit["load_overlay_entry"]
    exact = [int(r["count"]) for r in slots
             if r["pc"].lstrip("0") == entry["pc"].lstrip("0") and r["instruction"] == entry["opcode"]]
    if len(exact) != 1:
        raise ValueError(f"expected exactly one page-load profiler entry: {exact}")
    expected = n*a.expected_switches_per_step+a.cold_loads
    got = exact[0]
    slot_clocks = sum(int(r["clocks"]) for r in slots)
    run_clocks = sum(int(r["cycles"]) for r in runs)
    if not math.isclose(slot_clocks, run_clocks, rel_tol=.002):
        raise ValueError(f"unexpected issue/run clock disagreement: {slot_clocks} vs {run_clocks}")
    print(json.dumps(dict(evidence="EMU", rom_sha256=rom_hash,
                          ares_sha256=next(ln.split("=", 1)[1] for ln in lines if ln.startswith("ARES_SHA256=")),
                          model_steps=n, timed_tokens=len(table["wall"]),
                          expected_overlay_loads=expected, measured_overlay_loads=got,
                          warm_switches_per_step=(got-a.cold_loads)/n if expected == got else None,
                          profiler_coverage_matches_schedule=expected == got,
                          busy_rsp_cycles=run_clocks/3, issue_rsp_cycles=slot_clocks/3,
                          dual_issued_ops=sum(int(r["dual"]) for r in slots),
                          kernel_local=kernel_slots(audit, slots),
                          rsp_runs=len(runs),
                          mean_per_decode_token_cp0_ticks={k: statistics.mean(v) for k, v in table.items()},
                          median_per_decode_token_cp0_ticks={k: statistics.median(v) for k, v in table.items()}),
                     indent=2))


if __name__ == "__main__":
    main()

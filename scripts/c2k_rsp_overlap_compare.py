#!/usr/bin/env python3
"""Compare a matched stock/paired C2K overlap replay without pooling tokens across builds."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.check_cdb3_ares import verify

METRICS = ("wall", "rsp_wait", "pi_wait", "sd_io")
CP0_TICKS_PER_MS = 46_875


def read_rows(path: Path) -> dict:
    rows = {}
    for line in path.read_text().splitlines():
        if not line.startswith("T64BENCH,CDB3_TOK,"):
            continue
        row = dict(field.split("=", 1) for field in line.split(",")[2:])
        key = int(row["prompt"]), int(row["pos"])
        if key in rows:
            raise ValueError(f"{path}: duplicate token {key}")
        rows[key] = row
    return rows


def compare(args: argparse.Namespace) -> dict:
    receipt = [json.loads(path.read_text()) for path in (args.stock_receipt, args.paired_receipt)]
    st, pa = receipt
    for field in ("config_sha256", "manifest_sha256", "tokenizer_sha256", "prompt_sha256",
                  "prompt_len", "ctx", "rom_bytes", "last_core_gap", "decode_tokens", "decode",
                  "prompts", "replay_unique_sectors"):
        if st[field] != pa[field]:
            raise ValueError(f"control mismatch at {field}")
    opts = pa["speed_options"].copy()
    if opts.pop("rsp_residency") != "paired" or opts != st["speed_options"]:
        raise ValueError("speed options outside residency differ")
    hashes = [r["rom_sha256"] for r in receipt]
    inputs = json.loads(args.matched_inputs.read_text())
    if (hashes != [inputs["baseline_rom_sha256"], inputs["candidate_rom_sha256"]]
            or not inputs["same_roots_by_sha256"]):
        raise ValueError("the matched cart-layout audit does not bind these ROMs")
    logs = args.stock_log, args.paired_log
    summaries = [verify(path, rec, None) for path, rec in zip(logs, receipt, strict=True)]
    if not all(s["passed"] for s in summaries):
        raise ValueError("bit-exact verification failed")
    raw = [read_rows(path) for path in logs]
    if raw[0].keys() != raw[1].keys():
        raise ValueError("decode time positions differ")
    profiles = [json.loads(path.read_text()) for path in (args.stock_profile, args.paired_profile)]
    if [p["rom_sha256"] for p in profiles] != hashes:
        raise ValueError("profiles do not measure the audited ROMs")
    if len({p["ares_sha256"] for p in profiles}) != 1:
        raise ValueError("emulator versions differ")
    if not all(p["profiler_coverage_matches_schedule"] for p in profiles):
        raise ValueError("RSP trace coverage is incomplete")
    if [p["warm_switches_per_step"] for p in profiles] != [40, 0]:
        raise ValueError("unexpected warm load counts")
    count = len(raw[0])
    if [p["timed_tokens"] for p in profiles] != [count, count]:
        raise ValueError("profile token count differs from matched replay")

    def measures(keys):
        ret = {}
        for field in METRICS:
            a = [int(raw[0][k][field]) for k in keys]
            b = [int(raw[1][k][field]) for k in keys]
            da = [y-x for x,y in zip(a, b, strict=True)]
            m0, m1 = (statistics.mean(x)/CP0_TICKS_PER_MS for x in (a, b))
            ret[field] = dict(stock_ms=m0, paired_ms=m1, relative_pct=(m1/m0-1)*100 if m0 else None,
                              median_token_delta_ms=statistics.median(da)/CP0_TICKS_PER_MS,
                              tokens_faster=sum(d < 0 for d in da), tokens=len(da))
        return ret

    clocks = [p["busy_rsp_cycles"] for p in profiles]
    return dict(evidence="EMU", rom_sha256=hashes, ares_sha256=profiles[0]["ares_sha256"],
                bit_exact_outputs=count, measured_overlay_loads=[p["measured_overlay_loads"] for p in profiles],
                busy_rsp_cycles=clocks, busy_rsp_cycles_delta_pct=(clocks[1]/clocks[0]-1)*100,
                all_tokens=measures(list(raw[0])),
                per_prompt={i:measures([k for k in raw[0] if k[0] == i]) for i in range(len(st["prompts"]))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("stock-receipt", "paired-receipt", "stock-log", "paired-log",
                "stock-profile", "paired-profile", "matched-inputs"):
        parser.add_argument("--" + arg, type=Path, required=True)
    print(json.dumps(compare(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()

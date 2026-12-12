#!/usr/bin/env python3
"""Verify a physical CDB3 console run against its host-oracle build receipt.

The SD build logs one compact parity row per generated token into the 32 KiB SRAM
telemetry payload, per-prompt timing sums, and STATUS over both SRAM and USB.
This checks ids/logit CRCs/Engram CRCs/read counts for every prompt, the SD
provider line, and reports ms/token from the guest's own tick sums.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__:
    from .check_cdb3_ares import pi_windows
else:
    from check_cdb3_ares import pi_windows


def parse(ln: str) -> dict[str, str]:
    return dict(field.split("=", 1) for field in ln.split(",")[2:] if "=" in field)


def as_int(d: dict[str, str]) -> dict[str, int]:
    return {k: int(v) for k, v in d.items() if k in
            ("prompt", "pos", "in", "id", "reads", "wall", "pi_wait", "sd_io", "rsp_wait", "n", "hz")}


def verify(telemetry: Path, receipt: dict, run_receipt: dict | None) -> dict:
    lines = [ln.strip() for ln in telemetry.read_text().splitlines() if ln.strip()]
    rows = [parse(ln) for ln in lines if ln.startswith("T64BENCH,CDB3_TOK,")]
    times = [parse(ln) for ln in lines if ln.startswith("T64BENCH,CDB3_TIME,")]
    maps = [parse(ln) for ln in lines if ln.startswith("T64BENCH,CDB3_MAP,")]
    sd = [parse(ln) for ln in lines if ln.startswith("T64BENCH,CDB3_SD,")]
    prompts = receipt["prompts"]
    n_prompts, prompt_len = len(prompts), receipt["prompt_len"]
    ctx, dtok = receipt["ctx"], receipt["decode_tokens"]
    problems = []
    try:
        profiles = pi_windows(lines, receipt)
    except ValueError as exc:
        profiles = []
        problems.append(str(exc))
    if len(rows) != n_prompts * dtok:
        problems.append(f"token rows {len(rows)} != {n_prompts * dtok}")
    if len(sd) != 1 or sd[0].get("provider") != "summer_cart_sd":
        problems.append(f"SD provider evidence missing: {sd}")
    if "STATUS,heldout_x5_v6,passed" not in lines:
        problems.append("STATUS,heldout_x5_v6,passed missing")
    if any(ln.startswith("ERROR,") for ln in lines):
        problems.append("ERROR line present")
    if run_receipt is not None:
        if run_receipt.get("status_passed") is not True or run_receipt.get("save_dma_complete") is not True:
            problems.append(f"run receipt not passed: {run_receipt.get('status_passed')}/{run_receipt.get('save_dma_complete')}")
        if run_receipt.get("rom_sha256") != receipt["rom_sha256"]:
            problems.append("run receipt ROM sha differs from build receipt")
    bad_id, bad_crc, bad_mem, bad_pos = [], [], [], []
    for pidx in range(n_prompts):
        for j, exp in enumerate(receipt["decode"][pidx]):
            if pidx * dtok + j >= len(rows):
                break
            g = as_int(rows[pidx * dtok + j])
            outpos = prompt_len - 1 + j
            if (g.get("prompt"), g.get("pos"), g.get("reads")) != (pidx, outpos, 8):
                bad_pos.append((pidx, j, g.get("pos"), g.get("reads")))
                continue
            if (g.get("pos"), g.get("in"), g.get("id")) != (exp["pos"], exp["input"], exp["token_id"]):
                bad_id.append((pidx, j))
            if rows[pidx * dtok + j].get("crc") != exp["logits_crc32"]:
                bad_crc.append((pidx, j))
            if rows[pidx * dtok + j].get("mem") != exp["engram_crc32"]:
                bad_mem.append((pidx, j))
    hz = int(maps[0]["hz"]) if maps else 46875000
    timing = {}
    for t in times:
        d = as_int(t)
        timing[d["prompt"]] = {k: d[k] for k in ("wall", "pi_wait", "sd_io", "rsp_wait") if k in d}
    ms_per_token = {}
    if len(timing) == n_prompts:
        for key in ("wall", "pi_wait", "sd_io", "rsp_wait"):
            total = sum(timing[p].get(key, 0) for p in range(n_prompts))
            ms_per_token[key] = total * 1000 / (n_prompts * dtok * hz)
    return dict(
        pi_windows=profiles,
        evidence="PHYS", rom_sha256=receipt["rom_sha256"], prompts=n_prompts, prompt_len=prompt_len,
        generated_tokens=len(rows), reads_per_token=8,
        position_mismatch=bad_pos, token_mismatch_indices=bad_id,
        logit_crc_mismatch_indices=bad_crc, engram_crc_mismatch_indices=bad_mem,
        ms_per_token=ms_per_token, hz=hz,
        passed=not (problems or bad_pos or bad_id or bad_crc or bad_mem),
        problems=problems)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--telemetry", type=Path, required=True)
    ap.add_argument("--run-receipt", type=Path)
    ap.add_argument("--summary", type=Path, required=True)
    args = ap.parse_args()
    receipt = json.loads(args.receipt.read_text())
    run_receipt = json.loads(args.run_receipt.read_text()) if args.run_receipt else None
    result = verify(args.telemetry, receipt, run_receipt)
    args.summary.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("passed", "generated_tokens", "problems",
                                             "token_mismatch_indices", "logit_crc_mismatch_indices",
                                             "engram_crc_mismatch_indices", "ms_per_token")}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

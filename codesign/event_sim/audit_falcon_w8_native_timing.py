"""Reconcile archived Falcon W8 native profiling with source byte scopes; not a Tick rate fit."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics

from codesign.event_sim.falcon_w8_source_tick import SOURCE_REV

PINNED = {
    "host": "d8b9c67f329fe24893cd4c3f3e6c83d79f6e05d5f505652221912a1290935d7a",
    "host-q15": "114016888cc604116969e05d45db5ae579c23e0c9b11c20f083f03c650fd2b6c",
}
PAYLOAD = 103071744
TICK_HZ = 46875000
PROFILE = re.compile(
    r"T64BENCH,SMOL_(PREFILL|STEP),n=(\d+),total_ticks=(\d+),dma_ticks=(\d+),"
    r"rsp_ticks=(\d+),epilogue_ticks=(\d+),quant_ticks=(\d+),attn_ticks=(\d+),"
    r"norm_act_ticks=(\d+),rom_bytes=(\d+),heap_used=(\d+)"
)
SPLIT = re.compile(r"T64BENCH,SMOL_STEP_SPLIT,n=(\d+),fwd=(\d+),head=(\d+)")
PREFILL_HEAD = re.compile(r"T64BENCH,SMOL_PREFILL_HEAD,head_ticks=(\d+)")
SAMPLED = [1, 2, *range(10, 128, 10)]


def require(test, message):
    if not test:
        raise ValueError(message)


def parse(data):
    require(data.endswith(b"\n"), "torn native log")
    lines = data.decode().splitlines()
    require(lines[:2] == [
        "T64BENCH,SMOL_INIT,ctx=192,max_prompt=1,heap_used=0,rdram=8388608",
        "T64BENCH,SMOL_PROMPT,index=1,tokens=1,label=What is gravity?",
    ] and lines[-3:] == [
        "T64BENCH,SMOL_TEXT_DONE,generated=128,prompt_tokens=1",
        "T64BENCH,SMOL_RUN_DONE,1",
        "native falcon decoder: ok",
    ], "not the complete archived native geometry")
    require(not any(l.startswith("T64BENCH,SMOL_ERROR") for l in lines), "native error marker")
    data_rows, prefill = [], None
    for i, line in enumerate(lines):
        if not line.startswith(("T64BENCH,SMOL_PREFILL,", "T64BENCH,SMOL_STEP,")):
            continue
        match = PROFILE.fullmatch(line)
        require(match is not None and i + 1 < len(lines), "malformed native profile row")
        kind, *values = match.groups()
        n, total, read, rsp, epi, quant, attn, norm, payload, heap = map(int, values)
        require(payload == PAYLOAD and rsp == epi == heap == 0 and 0 < read <= total
                and max(quant, attn, norm) <= total, "unexpected native measurement scope")
        row = dict(total=total, synchronous_read_wrapper=read, outside_read_wrapper=total-read)
        if kind == "PREFILL":
            head = PREFILL_HEAD.fullmatch(lines[i + 1])
            require(prefill is None and not data_rows and n == 1 and head is not None, "missing or duplicate prefill")
            row["head_inclusive"] = int(head[1])
            require(0 < row["head_inclusive"] < total, "invalid prefill head bound")
            prefill = row
        else:
            split = SPLIT.fullmatch(lines[i + 1])
            require(prefill is not None and split is not None, "missing native prefill or step split")
            step, fwd, head = map(int, split.groups())
            require(step == n and fwd > 0 and head > 0 and fwd + head == total, "inconsistent step split")
            data_rows.append(dict(step=n, **row, forward_inclusive=fwd, head_inclusive=head))
    require(prefill is not None and [r["step"] for r in data_rows] == SAMPLED, "wrong sparse step grid")
    require(sum(l.startswith("T64BENCH,SMOL_STEP_SPLIT,") for l in lines) == len(data_rows)
            and sum(l.startswith("T64BENCH,SMOL_PREFILL_HEAD,") for l in lines) == 1, "orphan split")
    return prefill, data_rows


def audit(root):
    result = {}
    for folder, expected in PINNED.items():
        data = (root / folder / "native.stderr").read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        require(actual == expected, f"native log pin mismatch: {folder}")
        prefill, rows = parse(data)
        shares = [r["synchronous_read_wrapper"] / r["total"] for r in rows]
        result[folder] = dict(log_sha256=actual, prefill_ticks=prefill, decode_ticks=rows,
                              sampled_read_fraction_min=min(shares), sampled_read_fraction_max=max(shares),
                              sampled_read_fraction_median=statistics.median(shares),
                              sampled_decode_total_median_ms=statistics.median(r["total"] for r in rows)*1000/TICK_HZ)
    return dict(scope="archived ctx192 native host; sparse steps; not Ares, SD, PI DMA, or Tick calibration",
                timing="nominal shim clock; read wrapper overlaps forward and head; durations not independently verified",
                source=SOURCE_REV, pinned_bank_payload_per_profile=PAYLOAD, nominal_native_tick_hz=TICK_HZ,
                runs=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

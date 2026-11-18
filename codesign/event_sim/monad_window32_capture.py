"""Recover valid timing scopes from Monad's retained window-32 console logs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[2] / "benchmarks/n64"
TICKS_HZ = 46_875_000
U32 = 1 << 32
SOURCE = "2fac07a8a1e6c6ffc628868efb5c2821f639ec2d"
WITNESSES = {
    "monad_fp32_rom/console_result/camp1_guest1.log": "49b35dc954ae22508823bf144b1128be39febff6e5477b76452a548ede48d47b",
    "monad_fp32_rom/console_result/guest1.log": "decbd9351ebdda78a309be60d73b40eb2a820744b019dedfc2c0114e9796fc4a",
    "monad_fp32_rom/console_result/guest2.log": "bf8535e2a3e6986cfb04d11e63e532a9800d20000978a61bb936225e11dedb37",
    "monad_fp32_rom/console_result/guest3.log": "26a33850dd7622caa7fd6484443d5cdbfce62f50f04eef04a0cb6ffafb66f132",
    "monad57m/fp32_host_w32_expected.txt": "05f116d9d840d9c378730753ac2148daeacd0d11707bd2e6aa7ce8786c802a24",
}


def read_plan(include_head):
    """Source-matched BF16 byte requests through the 64 KiB card bounce cap."""
    d, ffn = 256, 768
    requests = [2 * d]  # One input embedding row.
    for _ in range(64):
        requests.extend([2 * d, 2 * d])  # Two RMSNorm vectors.
        for rows, cols in [(d, d)] * 4 + [(ffn, d)] * 2 + [(d, ffn)]:
            stride = 2 * cols
            chunk = 65536 // stride
            requests.extend(min(chunk, rows - off) * stride for off in range(0, rows, chunk))
    requests.append(2 * d)  # Final RMSNorm vector.
    if include_head:
        requests.extend([65536] * (8192 * d * 2 // 65536))
    if any(n % 512 or not 0 < n <= 65536 for n in requests):
        raise ValueError("read sizes do not satisfy the aligned BF16 layout")
    return {"calls": len(requests), "sector_bytes": sum(requests)}


def unwrap(cumulative, walls):
    """The enclosing wall bounds each sample below one complete counter wrap."""
    if len(cumulative) != len(walls):
        raise ValueError("counter length mismatch")
    previous = 0
    out = []
    for counter, wall in zip(cumulative, walls):
        if not 0 <= counter < U32 or not 0 < wall < U32:
            raise ValueError("invalid counter or ambiguous wall")
        elapsed = (counter - previous) % U32
        if elapsed == 0 or elapsed > wall:
            raise ValueError("SD delta cannot fit within the body stopwatch")
        out.append(elapsed)
        previous = counter
    return out


def stats(samples):
    return {name: round(fn(samples) / TICKS_HZ, 6)
            for name, fn in (("min_s", min), ("median_s", statistics.median), ("max_s", max))}


def inspect(root=ROOT):
    payloads = []
    for name, digest in WITNESSES.items():
        raw = (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"wrong witness SHA: {name}")
        payloads.append(raw.decode())
    *logs, oracle = payloads
    begin = "T64BENCH,MONAD_BEGIN,bank_lba=9600000,window=32,n_prompt=28,n_new=128,bank_bytes=113312256"
    if any(log.count(begin) != 1 for log in logs) or "MONAD_FRESH,1" not in logs[0]:
        raise ValueError("unexpected run geometry")
    tokens = []
    segment_rows = []
    for k, log in enumerate(logs):
        rows = re.findall(r"^T64BENCH,MONAD_TOKEN,n=(\d+),id=(\d+),hidden_crc=([0-9a-f]{8}),step_ticks=(\d+)$", log, re.M)
        pos = len(tokens)
        if k and f"MONAD_RESUME,pos={27 + pos},n_ids={pos},gen=" not in log:
            raise ValueError("resume scope does not match previous token")
        if log.splitlines()[-1] != f"T64BENCH,MONAD_EXIT,{1 if k == 3 else 2}":
            raise ValueError("missing expected exit")
        tokens.extend((int(i), int(t), crc, int(w)) for i, t, crc, w in rows)
        segment_rows.append(len(rows))
    expected = [(int(i), int(t), crc) for i, t, crc in map(str.split, oracle.splitlines())]
    if [t[:2] for t in tokens] != [t[:2] for t in expected] or [t[0] for t in tokens] != list(range(128)):
        raise ValueError("retained capture does not cover the exact ordered oracle IDs")
    pf = [tuple(map(int, triplet)) for triplet in re.findall(
        r"MONAD_PREFILL,pos=(\d+),hidden_crc=[0-9a-f]{8},step_ticks=(\d+),sd_ticks=(\d+)", logs[0])]
    if [p[0] for p in pf] != list(range(27)) or any("MONAD_PREFILL" in log for log in logs[1:]):
        raise ValueError("incomplete or misplaced prefill window")
    _, walls, cumulative = zip(*pf)
    sd = unwrap(cumulative, walls)
    body, body_head = read_plan(False), read_plan(True)
    n = segment_rows[-1]
    done = f"MONAD_DONE,1,sd_reads={n * body_head['calls']},sd_bytes={n * body_head['sector_bytes']}"
    if done not in logs[-1]:
        raise ValueError("terminal segment read counts disagree with source")
    return {
        "scope": "MEASURED-PHYS FP32 W32 BODY ONLY; not whole-token timing or INT4 Tick validation",
        "historical_source_commit": SOURCE,
        "witness_sha256": WITNESSES,
        "oracle_ids_match": len(tokens),
        "oracle_hidden_crcs_match": sum(t[2] == e[2] for t, e in zip(tokens, expected)),
        "decode_segment_rows": segment_rows,
        "prefill_body_wall": stats(walls),
        "prefill_sd_callback": stats(sd),
        "prefill_outside_sd_callback_including_copies_and_cache": stats([w - t for w, t in zip(walls, sd)]),
        "prefill_aggregate_sd_callback_MB_per_s": round(len(sd) * body["sector_bytes"] * TICKS_HZ / sum(sd) / 1e6, 6),
        "prefill_u32_wraps": sum(b < a for a, b in zip(cumulative, cumulative[1:])),
        "emitted_token_body_wall_excluding_argmax": stats([t[3] for t in tokens]),
        "prefill_per_position_source_read_plan": body,
        "decode_per_token_source_read_plan": body_head,
        "decode_final_session_counters_match": True,
        "decode_argmax_and_run_overheads": "UNMEASURED",
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact-root", type=Path, default=ROOT)
    print(json.dumps(inspect(ap.parse_args().artifact_root), indent=2, sort_keys=True))

#!/usr/bin/env python3
"""Compare cache-writer gold-token NLLs against a separate llama.cpp reference pass."""
from __future__ import annotations

import argparse
import json
import math
import mmap
import struct
from pathlib import Path

import numpy as np


def ordered_rows(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out

def rows(path: Path) -> dict[tuple[str, int], dict]:
    out = {}
    for row in ordered_rows(path):
        key = (row["sample_id"], int(row["student_position"]))
        if key in out:
            raise ValueError(f"duplicate NLL row: {key}")
        out[key] = row
    return out


def verify_full_q(path: Path, sidecar_rows: list[dict], *, tolerance: float = 1e-6) -> int:
    with path.open("rb") as f:
        header = f.read(24)
        if len(header) != 24 or header[:8] != b"T64QF001":
            raise SystemExit("invalid full-q header")
        version, vocab, nrows = struct.unpack_from("<IIQ", header, 8)
        if version != 1 or nrows != len(sidecar_rows):
            raise SystemExit(f"full-q header mismatch: version={version} rows={nrows} sidecar={len(sidecar_rows)}")
        expected_bytes = 24 + nrows * vocab * 4
        if path.stat().st_size != expected_bytes:
            raise SystemExit(f"full-q byte count mismatch: got={path.stat().st_size} expected={expected_bytes}")
        q = np.memmap(path, dtype="<f4", mode="r", offset=24, shape=(nrows, vocab))
        for i, row in enumerate(sidecar_rows):
            if int(row.get("record", -1)) != i:
                raise SystemExit(f"full-q row order mismatch at {i}")
            values = q[i]
            if not bool(row.get("q_valid")):
                if row.get("q_gold") is not None or np.any(values != 0):
                    raise SystemExit(f"invalid q row is not zero-filled at {i}")
                continue
            if not np.isfinite(values).all() or np.any(values < 0):
                raise SystemExit(f"non-finite or negative projected q at row {i}")
            total = float(np.sum(values, dtype=np.float64))
            if abs(total - 1.0) > tolerance:
                raise SystemExit(f"projected q closure failed at row {i}: {total:.9g}")
            if abs(total - float(row["q_sum_fp32"])) > tolerance:
                raise SystemExit(f"projected q sum/sidecar mismatch at row {i}")
            gold = int(row["gold_student_id"])
            if gold < 0 or gold >= vocab or abs(float(values[gold]) - float(row["q_gold"])) > 1e-7:
                raise SystemExit(f"projected q(gold)/sidecar mismatch at row {i}")
            m, z = float(row["M_raw_projectable"]), float(row["Z_subset"])
            if m < 0 or z < 0 or z > m + tolerance:
                raise SystemExit(f"projectable/subset mass ordering failed at row {i}")
            if abs(float(row["subset16k_conditional_mass"]) - (z / m if m else 0.0)) > tolerance:
                raise SystemExit(f"16K conditional mass mismatch at row {i}")
            dropped = sum(float(v) for v in row["drop_reason_mass"].values())
            if abs(m + dropped - 1.0) > tolerance:
                raise SystemExit(f"projected plus dropped mass does not close at row {i}")
            if abs(float(row["native_special_mass"]) - float(row["eos_mass"]) - float(row["control_mass"])) > tolerance:
                raise SystemExit(f"native special mass mismatch at row {i}")
            top_n = min(128, vocab)
            largest = np.partition(values, vocab - top_n)[-top_n:]
            descending = np.sort(largest)[::-1]
            cumulative = np.cumsum(descending, dtype=np.float64)
            for k in (32, 64, 128):
                n = min(k, vocab)
                expected_s = float(cumulative[n - 1])
                expected_r = max(0.0, min(1.0, 1.0 - expected_s))
                if abs(expected_s - float(row[f"S{k}"])) > tolerance:
                    raise SystemExit(f"S{k} does not match full q at row {i}")
                if abs(expected_r - float(row[f"R{k}"])) > tolerance:
                    raise SystemExit(f"R{k} does not match full q at row {i}")
                if abs(float(row[f"S{k}"]) + float(row[f"R{k}"]) - 1.0) > tolerance:
                    raise SystemExit(f"S{k}/R{k} closure failed at row {i}")
                if abs(float(row[f"retained_top{k}_abs"]) - float(row[f"S{k}"]) * m) > tolerance:
                    raise SystemExit(f"absolute retained mass mismatch at K={k}, row {i}")
        return int(nrows)


def _canonical_top_ids(values: np.ndarray, k: int) -> np.ndarray:
    cutoff = np.partition(values, values.size - k)[values.size - k]
    greater = np.flatnonzero(values > cutoff)
    tied = np.flatnonzero(values == cutoff)
    selected = np.concatenate((greater, tied[:k - len(greater)]))
    return selected[np.lexsort((selected, -values[selected]))]


def verify_cache_replay(path: Path, sidecar_rows: list[dict], *, full_q_path: Path,
                        tolerance: float = 0.003) -> int:
    with path.open("rb") as f:
        raw = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if len(raw) < 64 or raw[:8] != b"T64PC001":
            raise SystemExit("invalid cache header")
        version, k, _teacher_vocab, student_vocab = struct.unpack_from("<IIII", raw, 8)
        nrows = struct.unpack_from("<Q", raw, 24)[0]
        if version != 1 or not k or not student_vocab or k > student_vocab or nrows != len(sidecar_rows):
            raise SystemExit(f"cache header mismatch: version={version} rows={nrows} sidecar={len(sidecar_rows)}")
        with full_q_path.open("rb") as qf:
            q_header = qf.read(24)
        if len(q_header) != 24 or q_header[:8] != b"T64QF001":
            raise SystemExit("invalid full-q header while verifying cache replay")
        q_version, q_vocab, q_rows = struct.unpack_from("<IIQ", q_header, 8)
        if q_version != 1 or q_vocab != student_vocab or q_rows != nrows:
            raise SystemExit("full-q and cache dimensions differ")
        q = np.memmap(full_q_path, dtype="<f4", mode="r", offset=24, shape=(nrows, q_vocab))
        payload = 4 * k + 3
        if len(raw) != 64 + nrows * payload:
            raise SystemExit("cache payload length mismatch")
        for i, row in enumerate(sidecar_rows):
            off = 64 + i * payload
            is_valid = raw[off + 4 * k + 2] == 1
            if is_valid != bool(row.get("cache_valid")):
                raise SystemExit(f"cache validity mismatch at row {i}")
            if is_valid:
                ids = np.asarray(struct.unpack_from(f"<{k}H", raw, off), dtype=np.int64)
                logps = struct.unpack_from(f"<{k}e", raw, off + 2 * k)
                tail = struct.unpack_from("<e", raw, off + 4 * k)[0]
                total = sum(math.exp(float(lp)) for lp in logps if math.isfinite(lp)) + float(tail)
                if not math.isfinite(total) or abs(total - 1.0) > tolerance:
                    raise SystemExit(f"fp16 cache replay closure failed at row {i}: {total:.9g}")
                if np.any(ids >= student_vocab) or np.unique(ids).size != k:
                    raise SystemExit(f"invalid or duplicate cached token id at row {i}")
                expected_ids = _canonical_top_ids(q[i], k)
                if not np.array_equal(ids, expected_ids):
                    raise SystemExit(f"cached top-k ids differ from full q at row {i}")
                for j, token_id in enumerate(ids):
                    probability = float(q[i, token_id])
                    stored_logp = float(logps[j])
                    if not math.isfinite(probability) or probability < 0:
                        raise SystemExit(f"invalid full-q probability for cached id at row {i}, slot {j}")
                    if probability == 0.0:
                        if stored_logp != -math.inf:
                            raise SystemExit(f"fp16 stored log-probability mismatch at row {i}, slot {j}: q=0 requires -inf")
                    else:
                        expected_logp = math.log(probability)
                        # The allowance is one fp16 relative-precision step, plus a small
                        # floor for the float32 log input: max(1e-5, |log(q)| / 1024) nats.
                        logp_tolerance = max(1e-5, abs(expected_logp) / 1024.0)
                        difference = abs(stored_logp - expected_logp)
                        if not math.isfinite(stored_logp) or difference > logp_tolerance:
                            raise SystemExit(
                                f"fp16 stored log-probability mismatch at row {i}, slot {j}, id {token_id}: "
                                f"stored={stored_logp:.9g} log(q)={expected_logp:.9g} "
                                f"difference={difference:.9g} tolerance={logp_tolerance:.9g} nats"
                            )
                expected_tail = max(0.0, min(1.0, 1.0 - float(np.sum(q[i, ids], dtype=np.float64))))
                if abs(float(tail) - expected_tail) > tolerance:
                    raise SystemExit(f"fp16 cached tail differs from full q at row {i}")
        raw.close()
        return int(nrows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache_sidecar", type=Path)
    ap.add_argument("reference_jsonl", type=Path)
    ap.add_argument("--tolerance", type=float, default=1e-4)
    ap.add_argument("--full-q", type=Path, help="optional fp32 full projected-q file to verify")
    ap.add_argument("--cache", type=Path, help="optional fp16 cache payload to verify after replay")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.cache and not a.full_q:
        ap.error("--cache requires --full-q so stored fp16 log-probabilities can be checked against q")
    sidecar_rows = ordered_rows(a.cache_sidecar)
    cache, ref = rows(a.cache_sidecar), rows(a.reference_jsonl)
    if set(cache) != set(ref):
        raise SystemExit(f"row-key mismatch: cache={len(cache)} reference={len(ref)}")
    max_abs, total = 0.0, 0.0
    for key, c in cache.items():
        r = ref[key]
        if int(c["gold_teacher_id"]) != int(r["gold_teacher_id"]):
            raise SystemExit(f"gold id mismatch at {key}")
        d = abs(float(c["teacher_gold_nll"]) - float(r["teacher_gold_nll"]))
        if not math.isfinite(d) or d > a.tolerance:
            raise SystemExit(f"teacher NLL mismatch at {key}: {d:.8g} > {a.tolerance}")
        max_abs = max(max_abs, d); total += d
    result = {"rows": len(cache), "tolerance_nats": a.tolerance, "max_abs_nll_difference_nats": max_abs,
              "mean_abs_nll_difference_nats": total / max(len(cache), 1), "status": "PASS"}
    if a.full_q:
        result["full_q_rows_verified"] = verify_full_q(a.full_q, sidecar_rows)
    if a.cache:
        result["cache_replay_rows_verified"] = verify_cache_replay(a.cache, sidecar_rows, full_q_path=a.full_q)
        result["cache_logp_tolerance_rule"] = "max(1e-5, abs(log(q))/1024) nats per stored fp16 log-probability"
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if a.out: a.out.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Strict verifier for the PI DOM1 timing sweep probe USB log.

Usage: verify_pi_timing_sweep.py guest_usb.log [--json OUT.json]
Exit 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

TPS = 46_875_000

# Set -> expected tuple list of (lat, pwd, pgs, rls)
SETS: dict[str, list[tuple[int, int, int, int]]] = {
    "A": [
        (5, 5, 15, 1),
        (5, 4, 15, 1),
        (5, 5, 15, 1),
    ],
    "B": [
        (5, 5, 15, 1),
        (5, 4, 15, 1),
        (5, 3, 15, 1),
        (5, 5, 15, 1),
    ],
    "C": [
        (5, 5, 15, 1),
        (5, 3, 15, 1),
        (5, 2, 15, 1),
        (5, 1, 15, 1),
        (5, 5, 15, 0),
        (2, 3, 15, 1),
        (5, 5, 15, 1),
    ],
    "D": [
        (5, 5, 15, 1),
        (5, 4, 15, 0),
        (5, 4, 15, 1),
        (2, 4, 15, 0),
        (5, 5, 15, 0),
        (5, 4, 15, 0),
        (5, 5, 15, 1),
    ],
    "E": [(5, 5, 15, 1)] + [(5, 4, 15, 0), (5, 5, 15, 1)] * 16,
    "F": [
        (5, 5, 15, 1),
        (5, 3, 15, 0),
        (4, 3, 15, 0),
        (3, 3, 15, 0),
        (5, 3, 14, 0),
        (5, 3, 15, 1),
        (5, 2, 15, 1),
        (5, 2, 15, 0),
        (7, 2, 15, 0),
        (9, 2, 15, 0),
        (5, 3, 15, 0),
        (5, 5, 15, 1),
    ],
}

LINE_RE = re.compile(r"T64BENCH,(PI_SWEEP_META|PI_SWEEP|PI_SWEEP_DONE),(.*)")


def parse_kv(rest: str) -> dict[str, str]:
    out = {}
    for part in rest.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def parse_log(text: str) -> dict[str, Any]:
    meta: dict[str, str] | None = None
    configs: list[dict[str, str]] = []
    done: dict[str, str] | None = None

    for raw in text.splitlines():
        m = LINE_RE.search(raw.strip())
        if not m:
            continue
        kind, rest = m.group(1), m.group(2)
        kv = parse_kv(rest)
        if kind == "PI_SWEEP_META":
            if meta is None:
                meta = kv
        elif kind == "PI_SWEEP":
            configs.append(kv)
        elif kind == "PI_SWEEP_DONE":
            done = kv

    return {"meta": meta, "configs": configs, "done": done}


def is_control_tuple(t: tuple[int, int, int, int]) -> bool:
    return t == (5, 5, 15, 1)


def verify(text: str) -> dict[str, Any]:
    parsed = parse_log(text)
    reasons: list[str] = []

    meta = parsed["meta"]
    done = parsed["done"]
    configs = parsed["configs"]

    if meta is None:
        reasons.append("missing PI_SWEEP_META")
        return {"verdict": "FAIL", "reasons": reasons, "meta": None, "configs": [], "done": done}

    sweep_set = meta.get("set", "")
    if sweep_set not in SETS:
        reasons.append(f"invalid or unknown sweep set in META: {sweep_set!r}")
        expected_tuples = []
    else:
        expected_tuples = SETS[sweep_set]

    if not meta.get("rom_build_id"):
        reasons.append("missing rom_build_id in META")

    try:
        chunks = int(meta.get("chunks", "0"))
        if chunks != 64:
            reasons.append(f"expected chunks=64, got {chunks}")
    except ValueError:
        reasons.append(f"invalid chunks in META: {meta.get('chunks')}")

    try:
        passes = int(meta.get("passes", "0"))
        if passes != 8:
            reasons.append(f"expected passes=8, got {passes}")
    except ValueError:
        reasons.append(f"invalid passes in META: {meta.get('passes')}")

    if done is None:
        reasons.append("missing PI_SWEEP_DONE")
    else:
        if done.get("pass") != "1":
            reasons.append(f"PI_SWEEP_DONE pass={done.get('pass')!r} != '1'")
        if done.get("dom1_bad") != "0":
            reasons.append(f"PI_SWEEP_DONE dom1_bad={done.get('dom1_bad')!r} != '0'")

    if len(configs) != len(expected_tuples):
        reasons.append(f"config count mismatch: expected {len(expected_tuples)} for set {sweep_set}, got {len(configs)}")

    enriched_configs: list[dict[str, Any]] = []
    for idx, cfg in enumerate(configs):
        c_info: dict[str, Any] = dict(cfg)
        try:
            cfg_num = int(cfg.get("cfg", str(idx)))
            lat = int(cfg.get("lat", "0"))
            pwd = int(cfg.get("pwd", "0"))
            pgs = int(cfg.get("pgs", "0"))
            rls = int(cfg.get("rls", "0"))
            dmas = int(cfg.get("dmas", "0"))
            timeouts = int(cfg.get("timeouts", "0"))
            ticks_total = int(cfg.get("ticks_total", "0"))
            ticks_min = int(cfg.get("ticks_min", "0"))
            ticks_med = int(cfg.get("ticks_med", "0"))
            ticks_max = int(cfg.get("ticks_max", "0"))
            bytes_transferred = int(cfg.get("bytes", "0"))
            bad_words = int(cfg.get("bad_words", "0"))
            bad_chunks = int(cfg.get("bad_chunks", "0"))
            first_bad_chunk = int(cfg.get("first_bad_chunk", "-1"))
            first_bad_word = int(cfg.get("first_bad_word", "-1"))
            shift_like = int(cfg.get("shift_like", "0"))
            readback_ok = int(cfg.get("readback_ok", "0"))
            bad_bits_or = cfg.get("bad_bits_or", "0x00000000")
        except ValueError as e:
            reasons.append(f"config {idx} field parse error: {e}")
            enriched_configs.append(c_info)
            continue

        # Emit MB/s: bytes * 46.875e6 / ticks_total / 1e6
        if ticks_total > 0:
            mb_s = round((bytes_transferred * float(TPS)) / (ticks_total * 1_000_000.0), 3)
        else:
            mb_s = 0.0
        c_info["rate_mb_s"] = mb_s
        c_info["parsed"] = {
            "lat": lat, "pwd": pwd, "pgs": pgs, "rls": rls,
            "dmas": dmas, "timeouts": timeouts, "ticks_total": ticks_total,
            "ticks_min": ticks_min, "ticks_med": ticks_med, "ticks_max": ticks_max,
            "bytes": bytes_transferred, "bad_words": bad_words, "bad_chunks": bad_chunks,
            "first_bad_chunk": first_bad_chunk, "first_bad_word": first_bad_word,
            "bad_bits_or": bad_bits_or, "shift_like": shift_like, "readback_ok": readback_ok,
        }

        # Check against expected tuple
        if idx < len(expected_tuples):
            exp_t = expected_tuples[idx]
            got_t = (lat, pwd, pgs, rls)
            if got_t != exp_t:
                reasons.append(f"config {idx} tuple mismatch: expected {exp_t}, got {got_t}")

            # Control config strict requirements
            if is_control_tuple(exp_t):
                c_info["is_control"] = True
                if bad_words != 0:
                    reasons.append(f"control config {idx} had bad_words={bad_words}")
                if timeouts != 0:
                    reasons.append(f"control config {idx} had timeouts={timeouts}")
                if readback_ok != 1:
                    reasons.append(f"control config {idx} had readback_ok={readback_ok}")
            else:
                c_info["is_control"] = False
                # Non-control errors are DATA, not ROM/verifier failure
                if bad_words > 0 or timeouts > 0:
                    c_info["has_timing_errors"] = True

        if dmas != 512:
            reasons.append(f"config {idx} dmas={dmas} != 512")
        if bytes_transferred != 33554432:
            reasons.append(f"config {idx} bytes={bytes_transferred} != 33554432")

        enriched_configs.append(c_info)

    verdict = "PASS" if not reasons else "FAIL"
    return {
        "verdict": verdict,
        "reasons": reasons,
        "meta": meta,
        "configs": enriched_configs,
        "done": done,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log_path", type=Path, help="path to guest_usb.log")
    ap.add_argument("--json", type=Path, dest="json_out", default=None, help="write JSON report")
    args = ap.parse_args()

    if not args.log_path.is_file():
        print(f"Error: {args.log_path} not found", file=sys.stderr)
        return 1

    text = args.log_path.read_text(errors="replace")
    report = verify(text)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")

    print(f"Verdict: {report['verdict']}")
    if report["reasons"]:
        for r in report["reasons"]:
            print(f"  Reason: {r}")
    for c in report.get("configs", []):
        p = c.get("parsed", {})
        mb = c.get("rate_mb_s", 0.0)
        ctrl = " (control)" if c.get("is_control") else ""
        print(f"  cfg={c.get('cfg')}{ctrl} ({p.get('lat')},{p.get('pwd')},{p.get('pgs')},{p.get('rls')}): "
              f"{mb:.3f} MB/s, bad_words={p.get('bad_words')}, timeouts={p.get('timeouts')}")

    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Parse guest-USB G3 attention DP-clock and SC64 FPGA-profiler records.

Attention calibration needs TWO distinct full 128-token physical captures and
an independently verified DP-clock frequency. Output is a candidate, not
an exclusive-service or calibrated full-token-wall claim.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

MASK = 0xFFFFFF
KIND_COUNTS = {"K": 16, "V": 8}
FIELDS = ("tok", "kind", "layer", "head", "half", "chunk", "begin", "end", "delta")


def tagged_lines(text: str, prefix: str):
    for original in text.splitlines():
        p = original.find(prefix + ",")
        if p >= 0:
            yield original[p:].strip()


def keyvals(fields: list[str]) -> dict[str, str]:
    result = {}
    for part in fields:
        if "=" not in part:
            raise ValueError("malformed key=value: " + part)
        key, val = part.split("=", 1)
        if key in result:
            raise ValueError("duplicate field: " + key)
        result[key] = val
    return result


def load_expected(path: Path) -> dict[int, tuple[int, str]]:
    expected = {}
    for line in path.read_text().splitlines():
        f = line.split()
        if not f:
            continue
        if len(f) < 4:
            raise ValueError("incomplete expected T75 row")
        t, token_id, crc = int(f[0]), int(f[2]), f[3].lower()
        if t in expected:
            raise ValueError("duplicate expected T75 row")
        expected[t] = (token_id, crc)
    if len(expected) != 128:
        raise ValueError(f"expected T75 has {len(expected)} tokens, not 128")
    return expected


def read_attention(path: Path, expected=None, *, t75_telemetry: Path | None = None,
                   layers=10, heads=8, required_tokens=128) -> dict:
    text = path.read_text(errors="replace")
    samples = {}
    token_crc = {}
    saw_errors = []
    for line in tagged_lines(text, "T64ATTN"):
        fields = line.split(",")
        if fields[1] == "ERROR":
            saw_errors.append(line)
            continue
        if fields[1] != "SAMPLE":
            continue
        kv = keyvals(fields[2:])
        if set(FIELDS).difference(kv) or kv.get("clock") != "dp24":
            raise ValueError("incomplete or unknown attention sample clock")
        tok = int(kv["tok"])
        kind = kv["kind"]
        if kind not in KIND_COUNTS or not 0 <= tok < required_tokens:
            raise ValueError("invalid token or sample kind")
        k = (tok, kind)
        if k in samples:
            raise ValueError("duplicate attention sample: " + str(k))
        row = {f: int(kv[f]) for f in FIELDS if f != "kind"}
        row["kind"] = kind
        for f in ("begin", "end"):
            if not 0 <= row[f] <= MASK:
                raise ValueError("unmasked DP_CLOCK")
        if row["layer"] != tok % layers or row["head"] != (tok // layers) % heads or \
           row["half"] != (tok // (layers * heads)) % 2 or \
           row["chunk"] != (tok + (3 if kind == "V" else 0)) % KIND_COUNTS[kind]:
            raise ValueError("attention sample schedule/identity drift")
        delta = (row["end"] - row["begin"]) & MASK
        if row["delta"] != delta or not 0 < delta < (1 << 23):
            raise ValueError("clock wrap ambiguity, invalid or inconsistent delta")
        samples[k] = row
    if saw_errors:
        raise ValueError(f"{len(saw_errors)} guest attention errors: " + saw_errors[0])
    # The physical runner stores T75 records in SRAM telemetry.txt, whereas
    # the sparse probes print over guest USB to avoid the 32-KiB SRAM log cap.
    t75_text = t75_telemetry.read_text(errors="replace") if t75_telemetry else text
    for original in tagged_lines(t75_text, "T64BENCH"):
        if not original.startswith("T64BENCH,G3_SUSTAINED_TOKEN,"):
            continue
        kv = keyvals(original.split(",")[2:])
        tok = int(kv["index"])
        if tok in token_crc:
            raise ValueError("duplicate G3 token summary")
        token_crc[tok] = (int(kv["id"]), kv["crc"].lower())
    if len(samples) != required_tokens * 2:
        missing = [(t, kind) for t in range(required_tokens) for kind in KIND_COUNTS
                   if (t, kind) not in samples]
        raise ValueError(f"missing {len(missing)} attention samples; present {len(samples)}")
    if expected is not None:
        if len(token_crc) != required_tokens:
            raise ValueError("missing G3_T75 token-ID/CRC proof in capture")
        for t in range(required_tokens):
            if token_crc.get(t) != expected.get(t):
                raise ValueError(f"T75 ID/CRC mismatch at token {t}")
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "samples": samples,
        "t75_verified": expected is not None,
        "t75_tokens": len(token_crc),
    }


def fit_affine(rows: list[dict]) -> dict:
    # y = intercept + slope*x, where x is chunk position within the command.
    n = len(rows)
    if n < 4:
        raise ValueError("too few samples")
    xbar = statistics.mean(r["chunk"] for r in rows)
    ybar = statistics.mean(r["delta"] for r in rows)
    den = sum((r["chunk"] - xbar) ** 2 for r in rows)
    if den == 0:
        raise ValueError("only one chunk index observed")
    slope = sum((r["chunk"] - xbar) * (r["delta"] - ybar) for r in rows) / den
    return {"intercept_dp_clocks": ybar - slope * xbar,
            "slope_dp_clocks_per_chunk_index": slope,
            "train_samples": n}


def prediction(fit: dict, index: int) -> float:
    return (fit["intercept_dp_clocks"] +
            fit["slope_dp_clocks_per_chunk_index"] * index)


def error_metrics(fit: dict, rows: list[dict]) -> dict:
    error = [prediction(fit, r["chunk"]) - r["delta"] for r in rows]
    return {
        "samples": len(rows),
        "mae_dp_clocks": statistics.mean(map(abs, error)),
        "rmse_dp_clocks": math.sqrt(statistics.mean(e * e for e in error)),
        "max_abs_dp_clocks": max(map(abs, error)),
    }


def calibrate(train: Path, heldout: Path, *, dp_hz: float, expected=None,
              train_t75: Path | None = None, heldout_t75: Path | None = None,
              layers=10, heads=8, required_tokens=128) -> dict:
    if train.resolve() == heldout.resolve():
        raise ValueError("held-out capture must be a distinct file")
    if not math.isfinite(dp_hz) or dp_hz <= 0:
        raise ValueError("DP-clock rate must be verified and positive")
    tr = read_attention(train, expected, t75_telemetry=train_t75,
                        layers=layers, heads=heads, required_tokens=required_tokens)
    ho = read_attention(heldout, expected, t75_telemetry=heldout_t75,
                        layers=layers, heads=heads, required_tokens=required_tokens)
    if tr["sha256"] == ho["sha256"]:
        raise ValueError("held-out capture must not duplicate training bytes")
    arms = {}
    for kind, n in KIND_COUNTS.items():
        a = [r for (_, k), r in tr["samples"].items() if k == kind]
        b = [r for (_, k), r in ho["samples"].items() if k == kind]
        fit = fit_affine(a)
        mean = statistics.mean(prediction(fit, i) for i in range(n))
        arms[kind] = {
            "operation": "rsp_attention_chunk",
            "shape": "key" if kind == "K" else "value",
            "chunk_positions": n,
            "affine_fit": fit,
            "train": error_metrics(fit, a),
            "heldout": error_metrics(fit, b),
            "mean_body_dp_clocks": mean,
            "mean_body_ms": mean * 1000.0 / dp_hz,
            "clock_wrap": "masked_mod_2^24; reject intervals >= 2^23",
        }
    return {
        "schema": "g3_attention_chunk_in_situ_v1",
        "status": "physical_candidate_requires_null_bracket_and_wall_validation",
        "scope": "RSP compute body incl. stalls; separately priced SP DMA excluded",
        "price_caveat": "not an exclusive RSP utilization measure; no subtraction of timestamp self-cost",
        "dp_clock_hz": dp_hz,
        "clock_frequency_source": "operator-supplied; must be validated on physical N64",
        "train_capture_sha256": tr["sha256"],
        "heldout_capture_sha256": ho["sha256"],
        "train_t75_exact": tr["t75_verified"],
        "heldout_t75_exact": ho["t75_verified"],
        "scheduled_token_counts": {"K": 5120, "V": 2560},
        "arms": arms,
        "projected_sum_body_ms_not_wall": (5120 * arms["K"]["mean_body_ms"] +
                                            2560 * arms["V"]["mean_body_ms"]),
    }


def merge_calibration(path: Path, candidate: dict) -> None:
    # Do not replace historical isolated KA/KO measurements in this file.
    current = json.loads(path.read_text()) if path.exists() else {}
    current["rsp_attention_chunk_in_situ"] = candidate
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")


def decode_fpga(path: Path) -> dict:
    from benchmarks.n64.sc64_profiler_probe.decode import decode
    text = path.read_text(errors="replace")
    grouped: dict[tuple[int, str], dict] = {}
    summary = None
    done = False
    errors = []
    skips = []
    for line in tagged_lines(text, "T64PROF"):
        f = line.split(",")
        if f[1] == "ERROR":
            errors.append(line)
        elif f[1] == "SKIP":
            item = keyvals(f[2:])
            item["tok"] = int(item["tok"])
            skips.append(item)
        elif f[1] == "SUMMARY":
            summary = keyvals(f[2:])
        elif f[1] == "DONE":
            done = True
        elif f[1] == "META":
            kv = keyvals(f[2:])
            tok, unit = int(kv.pop("tok")), kv.pop("unit")
            key = (tok, unit)
            if key in grouped:
                raise ValueError("duplicate FPGA unit " + repr(key))
            grouped[key] = {"meta": kv, "records": []}
        elif f[1] == "REC":
            kv = keyvals(f[2:4])
            key = (int(kv["tok"]), kv["unit"])
            if key not in grouped:
                raise ValueError("FPGA REC without META")
            if len(f) != 21:
                raise ValueError("FPGA record must have sixteen words")
            grouped[key]["records"].append("T64PROF,REC," + ",".join(f[4:]))
    if errors or not done or not summary or not grouped:
        raise ValueError("FPGA capture has errors, no DONE, no summary, or no records: " +
                         (errors[0] if errors else "incomplete"))
    if "skipped" in summary:
        if len(skips) != int(summary["skipped"]) or len(grouped) != int(summary["armed"]):
            raise ValueError("FPGA skip/armed summary does not match emitted samples")
        if len({(s["tok"], s["unit"]) for s in skips}) != len(skips) or any(
            (s["tok"], s["unit"]) in grouped for s in skips
        ):
            raise ValueError("FPGA duplicate or contradictory skipped sample")
    out = []
    for (tok, unit), item in sorted(grouped.items()):
        meta = item["meta"]
        if int(meta["records"]) > 4:
            raise ValueError("FPGA hardware record cap exceeded")
        native = "T64PROF,META," + ",".join(f"{k}={v}" for k, v in meta.items()) + "\n"
        native += "\n".join(item["records"]) + "\nT64PROF,DONE\n"
        if int(meta["records"]) == 0:
            continue  # Valid instrumented stage with no PI windows.
        for row in decode(native):
            row.update(tok=tok, unit=unit, duration_ms=row["duration_ticks"] * 1e-5,
                       complete_window_set=int(meta["loss"]) == 0)
            out.append(row)
    if int(summary["unarmed"]) < 1:
        raise ValueError("no unarmed profiler wall-time controls")
    hz = int(summary["ticks_per_sec"])
    return {
        "schema": "g3_fpga_unit_timeline_v1",
        "bitstream_sha_prefix": summary.get("bitstream"),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "unarmed_tokens": int(summary["unarmed"]),
        "unarmed_mean_ms": int(summary["unarmed_mean_ticks"]) * 1000 / hz,
        "armed_tokens": int(summary["armed"]),
        "skipped_samples": skips,
        "groups": len(grouped),
        "windows": out,
        "zero_pi_groups": sum(int(g["meta"]["records"]) == 0 for g in grouped.values()),
        "loss_groups": sum(int(g["meta"]["loss"]) != 0 for g in grouped.values()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="mode", required=True)
    a = sp.add_parser("attention")
    a.add_argument("--train", required=True, type=Path)
    a.add_argument("--heldout", required=True, type=Path)
    a.add_argument("--train-t75", required=True, type=Path, help="train run telemetry.txt (SRAM)")
    a.add_argument("--heldout-t75", required=True, type=Path, help="held-out run telemetry.txt (SRAM)")
    a.add_argument("--expected-t75", required=True, type=Path)
    a.add_argument("--dp-clock-hz", required=True, type=float)
    a.add_argument("--out", required=True, type=Path)
    f = sp.add_parser("fpga")
    f.add_argument("--capture", required=True, type=Path)
    f.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    try:
        if args.mode == "attention":
            result = calibrate(args.train, args.heldout,
                               dp_hz=args.dp_clock_hz,
                               expected=load_expected(args.expected_t75),
                               train_t75=args.train_t75, heldout_t75=args.heldout_t75)
            merge_calibration(args.out, result)
            print(json.dumps({"status": result["status"],
                              "K_ms": result["arms"]["K"]["mean_body_ms"],
                              "V_ms": result["arms"]["V"]["mean_body_ms"],
                              "out": str(args.out)}, sort_keys=True))
        else:
            result = decode_fpga(args.capture)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            print(json.dumps({"groups": result["groups"], "windows": len(result["windows"]),
                              "unarmed_mean_ms": result["unarmed_mean_ms"]}, sort_keys=True))
    except (ValueError, KeyError, OSError) as e:
        p.exit(1, f"probe parser: {e}\n")


if __name__ == "__main__":
    main()

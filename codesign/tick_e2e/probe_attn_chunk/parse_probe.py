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
import re
from pathlib import Path
import statistics
import sys

MASK = 0xFFFFFF
KIND_COUNTS = {"K": 16, "V": 8}
BRIDGE_ROM_SHA = "14eff13f4789be19cbf3b75d80af4d566fe29acd48492a1d4a68d24098d71274"
COUNT_HZ = 46_875_000
BRIDGE_PRINTED = (0, 1, 2, 3, 79)
BRIDGE_INTERVALS = 80
BRIDGE_MIN_COUNT = COUNT_HZ // 20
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


def parse_clock_bridge(text: str) -> dict:
    """Validate the retained mode-6 sparse printout; the 75 unprinted pairs
    are covered by aggregate consistency checks, not reconstructed."""
    samples = {}
    total = None
    done = False
    pattern = re.compile(r"(?:T64CLK|T64PROF),.*")
    for raw in text.splitlines():
        line = pattern.search(raw)
        if line is None:
            continue
        tag, kind, *parts = line.group().strip().split(",")
        if done or kind == "ERROR":
            raise ValueError("clock bridge error or data after DONE")
        if (tag, kind) == ("T64PROF", "DONE"):
            if total is None or parts:
                raise ValueError("clock bridge DONE without total")
            done = True
            continue
        kv = keyvals(parts)
        if any(not re.fullmatch(r"[0-9]+", value) for value in kv.values()):
            raise ValueError("invalid clock bridge counter syntax")
        if tag == "T64CLK" and kind == "SAMPLE" and total is None:
            if set(kv) != {"i", "dpc_delta", "count_delta"}:
                raise ValueError("invalid clock bridge sample fields")
            i, dp, ct = (int(kv[k]) for k in ("i", "dpc_delta", "count_delta"))
            if (len(samples) >= len(BRIDGE_PRINTED) or i != BRIDGE_PRINTED[len(samples)]
                    or not 0 < dp < (1 << 23)
                    or not BRIDGE_MIN_COUNT <= ct < 2 * BRIDGE_MIN_COUNT):
                raise ValueError("invalid clock bridge sample order or interval")
            samples[i] = (dp, ct)
        elif tag == "T64CLK" and kind == "TOTAL" and total is None:
            if list(samples) != list(BRIDGE_PRINTED) or set(kv) != {"dpc", "count", "dp_hz_x1000"}:
                raise ValueError("invalid or incomplete clock bridge total")
            total = {k: int(v) for k, v in kv.items()}
        else:
            raise ValueError("unexpected clock bridge marker")
    if not done:
        raise ValueError("clock bridge missing DONE")
    dp, ct = total["dpc"], total["count"]
    unseen = BRIDGE_INTERVALS - len(samples)
    rem_dp = dp - sum(d for d, _ in samples.values())
    rem_ct = ct - sum(c for _, c in samples.values())
    if (not unseen <= rem_dp < unseen * (1 << 23)
            or not unseen * BRIDGE_MIN_COUNT <= rem_ct < 2 * unseen * BRIDGE_MIN_COUNT):
        raise ValueError("clock bridge total inconsistent with visible intervals")
    if total["dp_hz_x1000"] != dp * COUNT_HZ * 1000 // ct:
        raise ValueError("clock bridge aggregate rate disagrees with counters")
    ratios = [d / c for d, c in samples.values()] + [rem_dp / rem_ct]
    if any(abs(r / (dp / ct) - 1) > 0.005 for r in ratios):
        raise ValueError("clock bridge interval and aggregate rates disagree")
    return dict(total, cpu_count_reference_hz=COUNT_HZ, intervals=BRIDGE_INTERVALS,
                printed_samples=len(samples))


def load_clock_bridge(capture: Path, rom: Path) -> dict:
    rom_sha = hashlib.sha256(rom.read_bytes()).hexdigest()
    if rom_sha != BRIDGE_ROM_SHA:
        raise ValueError("unrecognized DP clock bridge probe ROM")
    data = capture.read_bytes()
    return dict(parse_clock_bridge(data.decode(errors="replace")), rom_sha256=rom_sha,
                capture_sha256=hashlib.sha256(data).hexdigest())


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
    data = path.read_bytes()
    text = data.decode(errors="replace")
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
    t75_data = t75_telemetry.read_bytes() if t75_telemetry else data
    t75_text = t75_data.decode(errors="replace")
    done = False
    if expected is not None and any(line.startswith("ERROR,") for line in t75_text.splitlines()):
        raise ValueError("T75 telemetry contains guest errors")
    for original in tagged_lines(t75_text, "T64BENCH"):
        _, kind, *fields = original.split(",")
        if kind not in ("G3_SUSTAINED_TOKEN", "G3_SUSTAINED_DONE"):
            continue
        if done:
            raise ValueError("T75 token or duplicate terminal after DONE")
        kv = keyvals(fields)
        if kind == "G3_SUSTAINED_DONE":
            if int(kv["tokens"]) != required_tokens or len(token_crc) != required_tokens:
                raise ValueError("T75 terminal count or position mismatch")
            done = True
            continue
        tok, token_id, crc = int(kv["index"]), int(kv["id"]), kv["crc"].lower()
        if tok != len(token_crc) or token_id < 0 or not re.fullmatch(r"[0-9a-f]{8}", crc):
            raise ValueError("T75 token index, ID or CRC invalid")
        token_crc[tok] = (token_id, crc)
    if len(samples) != required_tokens * 2:
        missing = [(t, kind) for t in range(required_tokens) for kind in KIND_COUNTS
                   if (t, kind) not in samples]
        raise ValueError(f"missing {len(missing)} attention samples; present {len(samples)}")
    if expected is not None:
        if not done or len(token_crc) != required_tokens:
            raise ValueError("missing complete G3_T75 token-ID/CRC and DONE proof in capture")
        for t in range(required_tokens):
            if token_crc.get(t) != expected.get(t):
                raise ValueError(f"T75 ID/CRC mismatch at token {t}")
    # The fit only consumes delta by scheduled key. Framing, order, and
    # translating both endpoints must not make a duplicate fit input look new.
    vector = [[tok, kind, samples[tok, kind]["delta"]] for tok, kind in sorted(samples)]
    return {
        "path": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "timing_vector_sha256": hashlib.sha256(json.dumps(vector).encode("ascii")).hexdigest(),
        "t75_telemetry_sha256": hashlib.sha256(t75_data).hexdigest(),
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
    if expected is None:
        raise ValueError("a pinned expected T75 token/CRC stream is required")
    tr = read_attention(train, expected, t75_telemetry=train_t75,
                        layers=layers, heads=heads, required_tokens=required_tokens)
    ho = read_attention(heldout, expected, t75_telemetry=heldout_t75,
                        layers=layers, heads=heads, required_tokens=required_tokens)
    if tr["sha256"] == ho["sha256"]:
        raise ValueError("held-out capture must not duplicate training bytes")
    if tr["timing_vector_sha256"] == ho["timing_vector_sha256"]:
        raise ValueError("held-out capture duplicates the training timing vector")
    if tr["t75_telemetry_sha256"] == ho["t75_telemetry_sha256"]:
        raise ValueError("held-out T75 telemetry must not duplicate training telemetry")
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
        "schema": "g3_attention_chunk_in_situ_v2",
        "status": "physical_candidate_requires_null_bracket_and_wall_validation",
        "scope": "RSP compute body incl. stalls; separately priced SP DMA excluded",
        "price_caveat": "not an exclusive RSP utilization measure; no subtraction of timestamp self-cost",
        "dp_clock_hz": dp_hz,
        "clock_frequency_source": "operator-supplied; must be validated on physical N64",
        "train_capture_sha256": tr["sha256"],
        "heldout_capture_sha256": ho["sha256"],
        "train_timing_vector_sha256": tr["timing_vector_sha256"],
        "heldout_timing_vector_sha256": ho["timing_vector_sha256"],
        "train_t75_telemetry_sha256": tr["t75_telemetry_sha256"],
        "heldout_t75_telemetry_sha256": ho["t75_telemetry_sha256"],
        "provenance_limit": "distinct input data does not prove independent physical acquisition",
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
    from benchmarks.n64.sc64_profiler_probe.decode_multi import natural, parse_tagged
    data = path.read_bytes()
    capture = parse_tagged(data.decode(errors="replace"), require_summary=True)
    summary = capture.summary
    unarmed = natural(summary["unarmed"])
    hz = natural(summary["ticks_per_sec"])
    if not unarmed or not hz:
        raise ValueError("no unarmed profiler wall-time controls or missing clock")
    out = []
    for row in capture.windows:
        row = {k: v for k, v in row.items() if k != "tag"}
        row.update(tok=int(row["tok"]), duration_ms=row["duration_ticks"] * 1e-5,
                   complete_window_set=row["loss"] == 0)
        out.append(row)
    metas = [meta for meta, _ in capture.samples.values()]
    return {
        "schema": "g3_fpga_unit_timeline_v1",
        "bitstream_sha_prefix": summary.get("bitstream"),
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "unarmed_tokens": unarmed,
        "unarmed_mean_ms": natural(summary["unarmed_mean_ticks"]) * 1000 / hz,
        "armed_tokens": len(metas),
        "skipped_samples": capture.skips,
        "groups": len(metas),
        "windows": out,
        "zero_pi_groups": sum(meta["records"] == 0 and meta["loss"] == 0 for meta in metas),
        "loss_groups": sum(meta["loss"] != 0 for meta in metas),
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
    a.add_argument("--clock-capture", required=True, type=Path)
    a.add_argument("--clock-rom", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    f = sp.add_parser("fpga")
    f.add_argument("--capture", required=True, type=Path)
    f.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    try:
        if args.mode == "attention":
            clock = load_clock_bridge(args.clock_capture, args.clock_rom)
            result = calibrate(args.train, args.heldout,
                               dp_hz=clock["dp_hz_x1000"] / 1000,
                               expected=load_expected(args.expected_t75),
                               train_t75=args.train_t75, heldout_t75=args.heldout_t75)
            result.update(clock_bridge=clock,
                          clock_frequency_source="retained DP24/CPU Count bridge; "
                                                 "nominal 46.875 MHz CPU Count reference")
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

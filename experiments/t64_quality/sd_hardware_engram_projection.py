#!/usr/bin/env python3
"""Attribute physical SC64 SD timing to a ROM and project Engram miss traffic.

All physical timing comes from one strict schema-23 N64+SC64 capture. Cache
misses come from a separate HOST replay; their multiplication assumes a
matching SD access mix and serial demand access. These are NOT measured
generation times or a trained Engram quality result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

EXPECTED_ROM_ID = "t64rom1:85d0ebbce689b7753a03c8bb"
EXPECTED_ROM_SHA256 = "5dad00fd4b0a9d986df9a2982f2ff58187d388b3fb8809b91535450d9155a588"
EXPECTED_PROFILES = {
    "RDRAM_RND_512B", "RDRAM_RND_1KB", "RDRAM_RND_2KB",
    "RDRAM_RND_4KB", "RDRAM_SEQ_512B", "TOP2_ENGRAM_SIM_512B",
}
COUNT_HZ = 46_875_000
SAMPLE_COUNT = 1000


def attr_pairs(row: str) -> dict[str, str]:
    parts = row.split(",")[2:]
    if any("=" not in p for p in parts):
        raise ValueError("malformed key-value telemetry row")
    out = {}
    for part in parts:
        k, v = part.split("=", 1)
        if k in out:
            raise ValueError("duplicate telemetry attribute")
        out[k] = v
    return out


def read_physical_capture(folder: Path) -> dict[str, Any]:
    folder = Path(folder)
    m = json.loads((folder / "capture.json").read_text())
    a = m.get("rom_telemetry_association") or {}
    if (a.get("status") != "verified" or a.get("verified") is not True
            or a.get("method") != "embedded-rom-build-id-v1"
            or a.get("rom_build_id") != EXPECTED_ROM_ID
            or m.get("rom_sha256") != EXPECTED_ROM_SHA256
            or m.get("save_size") != 32768
            or m.get("telemetry_validation") != "validated-complete"):
        raise ValueError("capture is not attributable to the expected physical ROM")
    lines = (folder / "telemetry.txt").read_text().splitlines()
    for marker in (
        f"META,rom_build_id={EXPECTED_ROM_ID}",
        "STATUS,sd_geometry,validated",
        "STATUS,sd_repeat_read,passed",
        "STATUS,sd_engram_probe,passed",
        "T64BENCH,SD_ENGRAM_PROBES_DONE,1",
    ):
        if marker not in lines:
            raise ValueError(f"missing physical gate: {marker}")
    if not any(s.startswith("META,schema=23,kind=sd_engram_probe,") for s in lines):
        raise ValueError("wrong schema/kind")
    geometry = [r for r in lines if r.startswith("T64BENCH,SD_GEOMETRY,")]
    if len(geometry) != 1:
        raise ValueError("missing or duplicate MBR partition geometry")
    geo = attr_pairs(geometry[0])
    if (int(geo["start_lba"]) > 8192 or int(geo["last_lba"]) < 524544
            or int(geo["layout"]) not in (1, 2)):
        raise ValueError("SD physical partition range not verified")
    by_profile = {}
    for row in lines:
        if not row.startswith("T64BENCH,SD_ENGRAM_STAT,"):
            continue
        fields = attr_pairs(row)
        name = fields["test"]
        if name in by_profile:
            raise ValueError("duplicate SD profile")
        ints = {key: int(value) for key, value in fields.items() if key != "test"}
        if (ints["trials"] != SAMPLE_COUNT or
            ints["successes"] != SAMPLE_COUNT or
            ints["failures"] != 0):
            raise ValueError(f"failed SD observations: {name}")
        if not (0 < ints["min_ticks"] <= ints["med_ticks"]
                <= ints["p95_ticks"] <= ints["p99_ticks"]
                <= ints["max_ticks"]):
            raise ValueError(f"invalid timed SD profile: {name}")
        ints["avg_us_exact_nominal"] = 1e6 * ints["avg_ticks"] / COUNT_HZ
        by_profile[name] = ints
    if set(by_profile) != EXPECTED_PROFILES:
        raise ValueError(f"incomplete SD profiles {sorted(set(by_profile) ^ EXPECTED_PROFILES)}")
    return {
        "hardware": "physical_N64_Expansion_Pak_SummerCart64_v2.20.2",
        "rom_build_id": a["rom_build_id"],
        "rom_sha256": EXPECTED_ROM_SHA256,
        "save_sha256": m["save_sha256"],
        "telemetry_sha256": m["telemetry_sha256"],
        "captured_at": m["captured_at"],
        "filesystem_layout": {k: int(v) for k, v in geo.items()},
        "profiles": by_profile,
        "sample_count_per_profile": SAMPLE_COUNT,
    }


def project_sd_cost(physical: dict, replay: dict) -> dict:
    expected_classification = "HOST_TOKEN_TRACE_REPLAY_NO_PHYSICAL_SD_OR_MODEL_QUALITY"
    if replay.get("classification") != expected_classification:
        raise ValueError("unrecognized cache replay provenance")
    single = physical["profiles"]["RDRAM_RND_512B"]
    pair = physical["profiles"]["TOP2_ENGRAM_SIM_512B"]
    p50_ms = single["p50_us"] / 1000
    p99_ms = single["p99_us"] / 1000
    sd_mean_ms = single["avg_us_exact_nominal"] / 1000
    observed_pair_p50_ms = pair["p50_us"] / 1000
    observed_pair_p99_ms = pair["p99_us"] / 1000
    pi_floor_ms = replay["pi_only_floor_ms_per_token_shared_top2"]
    result = {}
    mapping = {
        "uncached_lru256": "256",
        "bloom128KiB_lru256": "prefilter_128KiB_cache256",
        "bloom128KiB_one_read_bigram_first": "one_read_prefer_bigram",
        "bloom128KiB_one_read_trigram_first": "one_read_prefer_trigram",
    }
    for domain, profiles in sorted(replay["results"].items()):
        strategies = {}
        for name, key in mapping.items():
            row = profiles[key]
            misses_per_tok = float(row["mean_reads_per_token"])
            # Mean model is conditional on similar sector random-access distribution.
            conditional_ms = misses_per_tok * sd_mean_ms
            strategies[name] = {
                "logical_sector_reads_per_token_host_replay": misses_per_tok,
                "p99_number_of_sector_reads_per_token_host_replay":
                    row["p99_reads_per_token"],
                "conditional_serial_sd_mean_ms_per_token":
                    conditional_ms,
                "conditional_serial_pi_plus_sd_mean_ms_per_token":
                    pi_floor_ms + conditional_ms,
                "conditional_serial_pi_plus_sd_upper_tok_s":
                    1000 / (pi_floor_ms + conditional_ms),
                "fraction_of_1_5_tok_s_budget_on_sd_mean":
                    conditional_ms / (1000 / 1.5),
                "stored_key_match_retention":
                    row.get("matched_record_retention_fraction", 1.0),
            }
        result[domain] = strategies
    return {
        "classification": "PHYSICAL_SD_MICROBENCH_PLUS_HOST_CACHE_REPLAY_NOT_NATIVE_INFERENCE",
        "physical_capture": physical,
        "host_replay_sha256": hashlib.sha256(
            json.dumps(replay, sort_keys=True).encode()).hexdigest(),
        "model_pi_only_floor_ms_per_token": pi_floor_ms,
        "observed_single_read_p50_ms": p50_ms,
        "observed_single_read_p99_ms": p99_ms,
        "observed_two_read_pair_p50_ms": observed_pair_p50_ms,
        "observed_two_read_pair_p99_ms": observed_pair_p99_ms,
        "observed_single_read_mean_ms": sd_mean_ms,
        "model": result,
        "limits": [
            "Physical SD latencies are real only for the defined 512B/1-8 sector operations on one card/firmware with 1000 attempts each",
            "Replay misses were recorded on the host and not executed on the physical console",
            "Multiplying host misses by measured mean SD cost assumes compatible access locality and demand-fetch semantics",
            "Cannot combine marginal p99 of cache-read counts and SD duration to infer actual p99 generation latency",
            "PI-only floor is a distinct historical primitive bound, not physically retested in this capture",
            "Serial additive PI/SD scenario is illustrative, without CPU/RSP/overlap/SD-PI arbitration",
            "Physical CSD capacity is not independently verified by on-media partition geometry",
            "No trained Engram values, retrieval quality, learned MoE routes, or generated-token timing in this study",
            "One capture/session, not a multi-run stability or temperature study",
        ],
    }


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--capture", type=Path, required=True)
    a.add_argument("--replay", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    options = a.parse_args()
    if options.output.exists():
        raise FileExistsError(options.output)
    p = read_physical_capture(options.capture)
    replay = json.loads(options.replay.read_text())
    results = project_sd_cost(p, replay)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(results, sort_keys=True, indent=2) + "\n")
    print(json.dumps({
        "physical_rom": p["rom_build_id"],
        "pair_p99_ms": results["observed_two_read_pair_p99_ms"],
        "results": {
            d: {s: round(v["conditional_serial_sd_mean_ms_per_token"], 4)
                for s, v in modes.items()}
            for d, modes in results["model"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()

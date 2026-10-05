#!/usr/bin/env python3
"""Compare paired Falcon telemetry captures with the status meter off/on."""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics


MATCHED_META = (
    "source",
    "ticks_per_sec",
    "rdram_bytes",
    "expansion_pak",
    "dom1_pwd",
    "dom1_rls",
    "smol_prompt",
    "smol_max_new",
    "smol_prompt_trunc",
    "falcon_pin_slabs",
    "libdragon",
    "gcc",
)


def key_values(fields: list[str]) -> dict[str, str]:
    values = {}
    for field in fields:
        key, sep, value = field.partition("=")
        if sep:
            values[key] = value
    return values


def read_capture(path: pathlib.Path) -> dict:
    capture = {"meta": {}, "steps": {}, "statuses": set(), "pack_bytes": None}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split(",")
        tag = fields[0]
        if tag == "META":
            capture["meta"].update(key_values(fields[1:]))
        elif tag == "STATUS" and len(fields) >= 3:
            capture["statuses"].add((fields[1], fields[2]))
        elif tag == "MODEL_PI" and len(fields) >= 3 and fields[1] == "PACK":
            capture["pack_bytes"] = key_values(fields[2:]).get("bytes")
        elif tag == "UI_STATUS_SUMMARY":
            capture["ui"] = key_values(fields[1:])
        elif tag == "T64BENCH" and len(fields) >= 3:
            event, values = fields[1], key_values(fields[2:])
            if event == "SMOL_STEP" and "n" in values and "total_ticks" in values:
                capture["steps"][values["n"]] = int(values["total_ticks"])
            elif event == "MODEL_OUTPUT":
                capture["output"] = values

    if ("capture", "passed") not in capture["statuses"]:
        raise ValueError(f"{path}: capture did not finish successfully")
    if ("model_pi_overall", "passed") not in capture["statuses"]:
        raise ValueError(f"{path}: real-pack PI phase did not finish successfully")
    for key in ("ui", "output"):
        if key not in capture:
            raise ValueError(f"{path}: missing {key} telemetry record")
    return capture


def require_same_configuration(off: dict, on: dict, off_path: pathlib.Path,
                               on_path: pathlib.Path) -> None:
    for key in MATCHED_META:
        if off["meta"].get(key) != on["meta"].get(key):
            raise ValueError(
                f"pair {off_path} / {on_path}: META {key} differs "
                f"({off['meta'].get(key)!r} vs {on['meta'].get(key)!r})"
            )
    if off["pack_bytes"] != on["pack_bytes"]:
        raise ValueError(f"pair {off_path} / {on_path}: model pack size differs")
    if off["ui"].get("indicator") != "0" or on["ui"].get("indicator") != "1":
        raise ValueError(f"pair {off_path} / {on_path}: expected indicator off then on")
    if off["output"].get("token_count") != on["output"].get("token_count"):
        raise ValueError(f"pair {off_path} / {on_path}: generated token counts differ")
    if off["output"].get("token_fnv1a32") != on["output"].get("token_fnv1a32"):
        raise ValueError(f"pair {off_path} / {on_path}: generated token hashes differ")


def median(values: list[int]) -> int | float | None:
    return statistics.median(values) if values else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--off", action="append", required=True,
                        type=pathlib.Path, help="extracted indicator-off capture; repeat for pairs")
    parser.add_argument("--on", action="append", required=True,
                        type=pathlib.Path, help="extracted indicator-on capture; repeat for pairs")
    args = parser.parse_args()
    if len(args.off) != len(args.on):
        parser.error("provide the same number of --off and --on captures")

    pairs = []
    step_deltas: dict[str, list[int]] = {}
    for off_path, on_path in zip(args.off, args.on):
        off = read_capture(off_path)
        on = read_capture(on_path)
        require_same_configuration(off, on, off_path, on_path)
        off_ticks = int(off["ui"]["live_render_ticks"])
        on_ticks = int(on["ui"]["live_render_ticks"])
        off_count = int(off["ui"]["live_updates"])
        on_count = int(on["ui"]["live_updates"])
        if off_count != on_count:
            raise ValueError(f"pair {off_path} / {on_path}: live update counts differ")
        common_steps = sorted(set(off["steps"]) & set(on["steps"]), key=int)
        step_deltas_this_pair = {}
        for step in common_steps:
            delta = on["steps"][step] - off["steps"][step]
            step_deltas.setdefault(step, []).append(delta)
            step_deltas_this_pair[step] = delta
        pairs.append({
            "off_file": str(off_path),
            "on_file": str(on_path),
            "token_count": int(off["output"]["token_count"]),
            "token_hash": off["output"]["token_fnv1a32"],
            "live_updates": off_count,
            "off_render_ticks": off_ticks,
            "on_render_ticks": on_ticks,
            "render_tick_delta": on_ticks - off_ticks,
            "render_delta_per_update": (on_ticks - off_ticks) / off_count if off_count else 0,
            "render_delta_per_output": (on_ticks - off_ticks) /
                max(1, int(off["ui"].get("output_tokens", "1"))),
            "model_step_tick_deltas": step_deltas_this_pair,
        })

    render_deltas = [pair["render_tick_delta"] for pair in pairs]
    output_deltas = [pair["render_delta_per_output"] for pair in pairs]
    report = {
        "paired_runs": len(pairs),
        "token_hashes_match_within_pairs": True,
        "median_added_live_render_ticks": median(render_deltas),
        "median_added_render_ticks_per_output": median(output_deltas),
        "median_model_step_tick_delta_by_n": {
            step: median(deltas) for step, deltas in sorted(step_deltas.items(), key=lambda item: int(item[0]))
        },
        "pairs": pairs,
        "note": "Guest CP0 Count ticks; interpret Ares and physical console captures separately.",
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

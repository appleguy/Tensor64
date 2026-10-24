"""Ingest physical N64 Neural Life stage windows without invented RSP timings.

Parses raw USB logs, verifies their stored SHA, reports measured per-tile CPU
windows and independently recorded end-to-end fine-stage interval, then
checks how much of that interval the windows explain. Never promotes
SIM-UNVALIDATED task graphs into physical predictions.

Usage: python -m codesign.event_sim.life_physical_profile
  --capture /path/to/physical-capture --arm 4_pipeline --out /tmp/life-phys
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

_TICKS_HZ = 46_875_000
_PIPE = re.compile(
    r"LIFE,PIPELINE,tiles=(\d+),submit_ticks=(\d+),"
    r"prepare_overlap_ticks=(\d+),post_prepare_join_ticks=(\d+),"
    r"scatter_ticks=(\d+)"
)
_PROFILE = re.compile(
    r"LIFE,PROFILE,frames=(\d+),bands=(\d+),macro_ticks_per_frame=(\d+),"
    r"fine_ticks_per_frame=(\d+),texture_ticks_per_frame=(\d+),"
    r"paint_flush_ticks_per_frame=(\d+)"
)
_SPLIT = re.compile(
    r"LIFE,CPU_SPLIT,steps=(\d+),neural=(\d+),snapshot=(\d+),"
    r"clear=(\d+),particle=(\d+),trail=(\d+),other=(\d+),"
    r"active_mean=(\d+),flags=(\d+):(\d+)"
)
_FINE = re.compile(
    r"LIFE,FINE,bands=(\d+),rows_per_band=(\d+),simulation_cells=(\d+),"
    r"phase_bytes=(\d+),energy_bytes=(\d+),screen_bytes=(\d+),"
    r"dirty_bytes_per_frame=(\d+)"
)
_LANES = re.compile(r"LIFE,V20_RSP_ENABLED,tiles_per_generation=(\d+),tiles_per_band=(\d+),")


def _parse(raw: str, pattern: re.Pattern, fields: tuple[str, ...]) -> list[dict]:
    return [dict(zip(fields, (int(n) for n in row)))
            for row in pattern.findall(raw)]


def analyze_capture(capture: Path, arm: str) -> dict:
    root = Path(capture)
    arm_dir = root / arm
    meta = json.loads((root / "meta.json").read_text())
    record = json.loads((arm_dir / "result.json").read_text())
    raw_bytes = (arm_dir / "usb_log.txt").read_bytes()
    if record.get("sha256_log") != sha256(raw_bytes).hexdigest():
        raise ValueError("raw USB log does not match saved SHA")
    if meta.get("state") != "passed_console_parked_on_teardown":
        raise ValueError("physical capture has no successful session teardown")
    if record.get("errors"):
        raise ValueError("guest errors in physical capture")
    if "SCv2" not in meta.get("identity", ""):
        raise ValueError("physical N64 SC64 identity not confirmed")
    raw = raw_bytes.decode("utf-8", errors="replace")
    timing = _parse(raw, _PIPE,
        ("tiles", "submit", "prepare", "join", "scatter"))
    profile = _parse(raw, _PROFILE,
        ("frame", "bands", "macro", "fine", "texture", "paint"))
    split = _parse(raw, _SPLIT,
        ("steps", "neural", "snapshot", "clear", "particle", "trail",
         "other", "active", "sparse", "list"))
    shape = _parse(raw, _FINE,
        ("bands", "rows_per_band", "cells", "phase_bytes", "energy_bytes",
         "screen_bytes", "dirty_bytes_per_frame"))
    lanes = _parse(raw, _LANES,
        ("tiles_per_generation", "tiles_per_band"))
    if not profile or not shape or not lanes:
        raise ValueError("missing physical stage/shape markers")
    dims, rsp = shape[0], lanes[0]
    if rsp["tiles_per_generation"] % dims["bands"]:
        raise ValueError("RSP tile and band counts disagree")
    if dims["cells"] != rsp["tiles_per_generation"] * 512:
        raise ValueError("RSP cell count does not match 64x8 tiles")
    if len({tuple(row.values()) for row in shape}) != 1:
        raise ValueError("inconsistent within-run geometry")
    if len({p["bands"] for p in profile}) != 1:
        raise ValueError("inconsistent profile band count")
    if not timing and not split:
        raise ValueError("missing independent pipeline/CPU split profiles")

    result = {
        "schema": "tick.life-physical-windows.v1",
        "source_evidence": "MEASURED-PHYS-USB",
        "prediction_evidence": "NONE: timing extraction is not a forecast",
        "physical_identity": meta["identity"],
        "rom_arm": arm,
        "raw_sha256": sha256(raw_bytes).hexdigest(),
        "source_rom_sha256": None,
        "ticks_per_second": _TICKS_HZ,
        "geometry": {**dims, **rsp},
        "physical_stage_median_ticks_per_display_iteration": {
            stage: median(p[stage] for p in profile)
            for stage in ("macro", "fine", "texture", "paint")
        },
        "profile_samples": len(profile),
        "usb_display_iterations_per_second": record.get("display_iter_per_s"),
        "usb_full_generations_per_second": (
            record["display_iter_per_s"] / dims["bands"]
            if record.get("display_iter_per_s") else None),
        "pipeline_samples": len(timing),
        "cpu_split_samples": len(split),
        "qualifiers": [
            "Physical USB CP0 Count stage windows, not RSP utilization samples",
            "Submit includes CPU cache and RSPQ host overhead",
            "Prepare is a CPU window overlapping unresolved SP/RSP work",
            "Join includes waiting and result-cache invalidation; not pure RSP stall",
            "Independent RSP compute and DMEM/DMA busy times remain UNKNOWN",
            "VI analog/video visibility is not measured by USB telemetry",
        ],
    }
    label=arm.split("_",1)[-1]
    if label in meta.get("roms", {}):
        result["source_rom_sha256"] = meta["roms"][label][1]
    if timing:
        keys = ("submit", "prepare", "join", "scatter")
        windows = {name: median(x[name] for x in timing) for name in keys}
        total = sum(windows.values())
        tiles = rsp["tiles_per_band"]
        fine_physical = result["physical_stage_median_ticks_per_display_iteration"]["fine"]
        result["pipeline"] = {
            "stage_window_medians_ticks_per_tile": windows,
            "serial_cpu_window_sum_ticks_per_tile": total,
            "fine_windows_scaled_ticks_per_display_iteration": total * tiles,
            "observed_fine_stage_ticks_per_display_iteration": fine_physical,
            "scaled_window_residual_ticks_per_display_iteration": fine_physical - total*tiles,
            "window_explained_fraction": (total*tiles/fine_physical),
            "rsp_execution_ticks": None,
            "rsp_wait_component_of_join_ticks": None,
            "rsp_service_after_submit_upper_bound_ticks": (windows["prepare"]+windows["join"]),
            "bound_kind": "CONDITIONAL: RSP starts no earlier than submit end",
            "pipeline_reports_each_n_tiles": timing[0]["tiles"],
            "unattributed_engine_time_warning": "RSP busy/wait and SP DMA cannot be recovered from aggregate windows",
        }
        if not 0 < result["pipeline"]["window_explained_fraction"] < 1.15:
            raise ValueError("physical pipeline window sum disagrees with fine-stage timing")
    if split:
        keys = ("neural", "snapshot", "clear", "particle",
                "trail", "other", "active")
        result["cpu_split"] = {
            "medians_ticks_per_macro_update": {
                name: median(row[name] for row in split) for name in keys[:-1]
            },
            "median_active_cells": median(row["active"] for row in split),
            "mote_sparse_clear": split[0]["sparse"],
            "mote_active_list": split[0]["list"],
            "sampling_windows": [row["steps"] for row in split],
        }
        if any((row["sparse"], row["list"]) !=
               (split[0]["sparse"], split[0]["list"]) for row in split):
            raise ValueError("mixed CPU algorithm flags in same physical capture")
    return result


def compare_physical_arms(capture: Path, control_arm: str, candidate_arm: str) -> dict:
    """Compare independent original-hardware observations at identical geometry.

    No forecast, statistical confidence band, or permission to transfer
    fitted timing constants into language-model Tick cases is implied.
    """
    c=analyze_capture(capture,control_arm)
    v=analyze_capture(capture,candidate_arm)
    if c["geometry"] != v["geometry"]:
        raise ValueError("cannot compare different cell/band/VI geometry")
    a=c["usb_display_iterations_per_second"]
    b=v["usb_display_iterations_per_second"]
    if not a or not b or a<=0 or b<=0:
        raise ValueError("both arms need physical timestamped frame rates")
    stages={}
    for stage in ("macro","fine","texture","paint"):
        old=c["physical_stage_median_ticks_per_display_iteration"][stage]
        new=v["physical_stage_median_ticks_per_display_iteration"][stage]
        stages[stage]={"control_ticks":old,"candidate_ticks":new,
            "delta_pct":(new/old-1)*100}
    return {
        "schema":"tick.life-physical-pair.v1",
        "evidence":"MEASURED-PHYS-USB",
        "prediction_evidence":"NONE",
        "control_arm":control_arm,
        "candidate_arm":candidate_arm,
        "control_raw_sha256":c["raw_sha256"],
        "candidate_raw_sha256":v["raw_sha256"],
        "geometry":c["geometry"],
        "display_iterations_per_second":{
            "control":a,"candidate":b,"gain_pct":(b/a-1)*100},
        "full_generations_per_second":{
            "control":a/c["geometry"]["bands"],
            "candidate":b/c["geometry"]["bands"]},
        "stage_comparison":stages,
        "cpu_split":{
            "control":c.get("cpu_split"),
            "candidate":v.get("cpu_split")},
        "qualifiers":[
            "Physical USB timestamp rates, not optical VI frames",
            "Paired short windows; no formal confidence interval",
            "All scheduler predictions remain SIM-UNVALIDATED separately",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--arm", type=str, required=True)
    p.add_argument("--against", type=str,
                   help="optional comparison candidate arm, same capture geometry")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = analyze_capture(args.capture, args.arm)
    pair = (compare_physical_arms(args.capture,args.arm,args.against)
            if args.against else None)
    if args.out.exists() and any(args.out.iterdir()):
        p.error("output directory must be empty")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "physical_windows.json").write_text(json.dumps(result, indent=2)+"\n")
    if pair:
        (args.out / "physical_pair.json").write_text(json.dumps(pair,indent=2)+"\n")
    print(json.dumps({
        "source_evidence": result["source_evidence"],
        "geometry": result["geometry"],
        "pipeline": result.get("pipeline"),
        "cpu_split": result.get("cpu_split"),
    }, indent=2))


if __name__ == "__main__":
    main()

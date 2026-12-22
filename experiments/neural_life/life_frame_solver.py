#!/usr/bin/env python3
"""Neural Life frame solver: measured stages -> Tick resource DAG.

This is an analysis tool, not a ROM builder. It takes the latest measured
original-N64 stage means (143-A b8: b7 + hand-scheduled MIPS batch kernel
fusing neural second-layer apply with blend and snapshot, build-lineage tag
V31; lowest physical STG mean) and builds a deterministic CPU/RSP/DP/VI task
graph, plus a small design-space table.

Evidence:
  * stage totals: MEASURED-PHYS (143-A b8 STG, 64 display iterations, ROM
    SHA-256 3492154b...). This supersedes 141-A b7 (18.317151 ms/frame,
    d19f49ff...), 138-A b6 (18.564461 ms/frame, 3a74fca8...), 129-A b1
    (18.616259 ms/frame, 04899e90...), 121-A (19.190854 ms/frame, 25d8452b...),
    119-A (19.202), 111-A (21.710), 107-A (22.048), 105-A (22.246) and 102-A
    (22.412).
  * macro sub-stage split: MEASURED-PHYS proportions from the 140-A
    CPU_SPLIT + RSP_NEURAL_PIPE capture (instrumented STG twin of b6, steady
    last 8 of 18 blocks) scaled to the 141-A b7 macro total, then the b8
    delta assigned to apply because b8 only replaces the apply/blend kernel.
    The 140-A capture shows fused snapshot cost folded into neural/apply
    (snapshot counter ~0.004 ms/step) and gather down to ~2.44 ms/step. No
    fresh instrumented profile of b8 has been captured yet.
  * fine sub-stage windows: SIM-PIPE-UNVALIDATED proportions from the V27
    same-geometry tile profile, scaled to the 143-A b8 fine total.
  * task schedule: SIM-UNVALIDATED. A simulated span is not an observed
    hardware stall and says nothing about TV visibility.
  * per-frame trace: MEASURED-PHYS-USB (143-A b8 64-frame STG rows).

Run from the repo root or this directory:
  python3 experiments/neural_life/life_frame_solver.py --out build/life_solver.json
  Add --stg-log <guest_usb.log> to embed the verified 64-frame STG trace.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from codesign.event_sim.resource_dag import Task, chrome_trace, schedule_tasks  # noqa: E402

TICKS_HZ = 46_875_000
TICKS_PER_MS = 46_875
BANDS = 10
TILES_PER_BAND = 24

# 143-A b8 fixed-safe physical STG stage means (ms per display iteration, 64
# frames). Exact STG-row means from the 256 rows (256 / 64 = 4 stages per frame).
MACRO_MS = 8.733373
FINE_MS = 2.876312
TEXTURE_MS = 5.868156
PAINT_MS = 0.000112
FRAME_MS = 17.477954
_PREV_B7_MACRO_MS = 9.606333

# 140-A physical diagnostic per macro step (Count ticks, steady last 8 of 18
# blocks reported by the CPU_PROFILE STG twin of b6); used as proportions
# scaled to the 141-A b7 macro mean, then shifted to the 143-A b8 macro mean
# with the b8 delta assigned to apply (b8 only replaces the apply/blend kernel).
# Fused snapshot work is folded into the neural/apply path, so the snapshot
# counter is near zero; neural 938,320 ticks/step ~= gather+teacher+wait+apply
# (938,318).
_PHYS_MACRO_STEP = {
    "gather": 114_476,
    "teacher": 362_830,
    "wait": 10_742,
    "apply": 450_270,
    "snapshot": 173,
    "clear": 30_016,
    "particle": 148_942,
    "trail": 160_720,
    "other": 313,
}

# V27 same-geometry per-tile pipeline windows (Count ticks). These were
# measured on the older 512x240 pack path; they are scaled as a whole to
# the 143-A b8 fine total, so only their relative proportions are used.
_V27_SUBMIT = 2_117
_V27_PREPARE = 13_410
_V27_JOIN = 893
_V27_SCATTER = 5_135
_OLD_FINE_TICKS = 11.574 * TICKS_PER_MS


def ms(value: float) -> int:
    return round(value * TICKS_PER_MS)


def _scale_macro() -> dict[str, int]:
    old_total = ms(_PREV_B7_MACRO_MS)
    raw_total = sum(_PHYS_MACRO_STEP.values())
    out = {k: round(old_total * v / raw_total) for k, v in _PHYS_MACRO_STEP.items()}
    out["apply"] += old_total - sum(out.values())
    total = ms(MACRO_MS)
    out["apply"] += total - old_total
    return out


def _fine_windows() -> tuple[dict[str, int], int]:
    total = ms(FINE_MS)
    scale = total / _OLD_FINE_TICKS
    raw = {
        "submit": round(_V27_SUBMIT * scale),
        "prepare": round(_V27_PREPARE * scale),
        "join": round(_V27_JOIN * scale),
        "scatter": round(_V27_SCATTER * scale),
    }
    old_cpu = (_V27_SUBMIT + _V27_PREPARE + _V27_JOIN + _V27_SCATTER) * TILES_PER_BAND
    old_tail = max(0, round(_OLD_FINE_TICKS) - old_cpu)
    tail = round(old_tail * scale)
    # Keep the modeled tail at the old residual fraction, with rounding
    # residual absorbed by prepare so the CPU total matches the stage total.
    cpu_total = sum(raw.values()) * TILES_PER_BAND + tail
    raw["prepare"] += max(0, total - cpu_total) // TILES_PER_BAND
    return raw, tail


MACRO = _scale_macro()
FINE, FINE_TAIL = _fine_windows()
TEXTURE = ms(TEXTURE_MS)
PAINT = ms(PAINT_MS)


def serial_tasks(*, texture_on: str = "cpu", paint_on: str = "cpu",
                 macro_factor: float = 1.0, fine_cpu_factor: float = 1.0,
                 texture_factor: float = 1.0, paint_factor: float = 1.0,
                 apply_factor: float = 1.0, teacher_factor: float = 1.0,
                 motes_factor: float = 1.0) -> list[Task]:
    """One average display iteration, in main.c: cpu_art_loop order.

    Macro tasks are the measured per-display-frame average (the macro step
    runs every third frame and is divided by three here). Apply, teacher and
    motes factors are explicit scenario levers.
    """
    tasks: list[Task] = []

    def add(name: str, ticks: int, resources: list[str], deps: list[str] = ()) -> None:
        if ticks < 0:
            raise ValueError(name)
        tasks.append(Task(name, ticks, tuple(resources), tuple(deps)))

    def scaled(value: int, factor: float) -> int:
        return max(1, round(value * factor))

    add("macro:gather", scaled(MACRO["gather"], macro_factor), ["cpu"])
    rsp_ticks = max(1, round((MACRO["teacher"] + MACRO["wait"]) * teacher_factor * macro_factor))
    add("rsp:neural", rsp_ticks, ["rsp"], ["macro:gather"])
    add("macro:teacher", scaled(MACRO["teacher"], teacher_factor * macro_factor), ["cpu"],
        ["macro:gather"])
    apply_ticks = round(MACRO["apply"] * macro_factor * apply_factor)
    add("macro:apply", apply_ticks, ["cpu"], ["rsp:neural", "macro:teacher"])
    prev = "macro:apply"
    for name, key in (("snapshot", "snapshot"), ("clear", "clear"),
                      ("particle", "particle"), ("trail", "trail")):
        factor = motes_factor if key in ("particle", "trail") else 1.0
        ticks = round(MACRO[key] * macro_factor * factor)
        add(f"macro:{name}", max(1, ticks), ["cpu"], [prev])
        prev = f"macro:{name}"
    add("macro:other", max(1, MACRO["other"]), ["cpu"], [prev])

    for tile in range(TILES_PER_BAND):
        pack_deps = ["macro:other"] if tile == 0 else [f"fine:pack:{tile-1}"]
        if tile >= 2:
            pack_deps.append(f"fine:scatter:{tile-2}")
        add(f"fine:pack:{tile}", scaled(FINE["prepare"], fine_cpu_factor), ["cpu"], pack_deps)
        submit_deps = [f"fine:pack:{tile}"]
        if tile:
            submit_deps.append(f"fine:scatter:{tile-1}")
        add(f"fine:submit:{tile}", scaled(FINE["submit"], fine_cpu_factor), ["cpu"], submit_deps)
        add(f"rsp:fine:{tile}", FINE["prepare"], ["rsp"], [f"fine:submit:{tile}"])
        add(f"fine:join:{tile}", scaled(FINE["join"], fine_cpu_factor), ["cpu"],
            [f"rsp:fine:{tile}"])
        add(f"fine:scatter:{tile}", scaled(FINE["scatter"], fine_cpu_factor), ["cpu"],
            [f"fine:join:{tile}"])

    add("rsp:fine:tail", FINE_TAIL, ["rsp"], [f"fine:join:{TILES_PER_BAND-1}"])
    add("texture", scaled(TEXTURE, texture_factor), [texture_on],
        [f"fine:scatter:{TILES_PER_BAND-1}", "rsp:fine:tail"])
    add("paint", scaled(PAINT, paint_factor), [paint_on], ["texture"])
    return tasks


def run(tasks: list[Task]) -> dict:
    schedule = schedule_tasks(tasks, {"cpu": 1, "rsp": 1, "dp": 1, "vi": 1})
    spans = []
    for span in schedule.spans:
        spans.append({
            "name": span.name,
            "start_ms": round(span.start / TICKS_PER_MS, 3),
            "end_ms": round(span.end / TICKS_PER_MS, 3),
            "duration_ms": round((span.end - span.start) / TICKS_PER_MS, 3),
            "resources": list(span.resources),
            "dependencies": list(span.dependencies),
            "wait_ms": round(span.wait_ticks / TICKS_PER_MS, 3),
        })
    # resource_dag returns ticks at TICKS_HZ; use its own conversion below.
    return {
        "makespan_ms": round(schedule.makespan_ticks / TICKS_HZ * 1000, 3),
        "lower_bound_ms": round(schedule.dependency_lower_bound_ticks / TICKS_HZ * 1000, 3),
        "utilization": {k: round(v * 100, 2) for k, v in schedule.resource_utilization.items()},
        "busy_ms": {k: round(v / TICKS_HZ * 1000, 3) for k, v in schedule.resource_busy_ticks.items()},
        "spans": spans,
        "trace": chrome_trace(schedule, TICKS_HZ, "Neural Life 143-A b8 measured-stage model"),
    }


def resource_totals(tasks: list[Task]) -> dict[str, float]:
    out = {"cpu": 0.0, "rsp": 0.0, "dp": 0.0, "vi": 0.0}
    for task in tasks:
        for resource in task.resources:
            out[resource] = out.get(resource, 0.0) + task.ticks
    return {k: round(v / TICKS_PER_MS, 3) for k, v in out.items()}


def scenario(name: str, description: str, *, label: str | None = None,
             texture_on: str = "cpu",
             paint_on: str = "cpu", macro_factor: float = 1.0,
             fine_cpu_factor: float = 1.0, texture_factor: float = 1.0,
             paint_factor: float = 1.0, apply_factor: float = 1.0,
             teacher_factor: float = 1.0, motes_factor: float = 1.0,
             evidence: str = "SIM-UNVALIDATED") -> dict:
    tasks = serial_tasks(texture_on=texture_on, paint_on=paint_on,
                         macro_factor=macro_factor, fine_cpu_factor=fine_cpu_factor,
                         texture_factor=texture_factor, paint_factor=paint_factor,
                         apply_factor=apply_factor, teacher_factor=teacher_factor,
                         motes_factor=motes_factor)
    totals = resource_totals(tasks)
    bound = max(totals["cpu"], totals["rsp"], totals["dp"])
    one_frame = run(tasks)["makespan_ms"]
    return {
        "id": name,
        "name": label or name,
        "description": description,
        "cpu_ms": totals["cpu"],
        "rsp_ms": totals["rsp"],
        "dp_ms": totals["dp"],
        "steady_state_bound_ms": round(bound, 3),
        "steady_state_it_s": round(1000 / bound, 2),
        "one_frame_makespan_ms": one_frame,
        "evidence": evidence,
    }


def _read_stg_trace(path: Path) -> dict:
    rows = []
    meta = {}
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"STG,(\d+),(\w+),(\d+),(\d+)", line)
        if m:
            rows.append((int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))))
            continue
        if line.startswith("STG_META,"):
            meta = dict(kv.split("=", 1) for kv in line.split(",")[1:] if "=" in kv)
        elif line.startswith("S,"):
            meta["summary"] = line
    if len(rows) != 256:
        raise ValueError(f"expected 256 STG rows, got {len(rows)}")
    frames = sorted({r[0] for r in rows})
    by = {}
    for f, stage, start, end in rows:
        by.setdefault(f, {})[stage] = end - start
    out_frames = []
    for f in frames:
        d = by[f]
        out_frames.append({
            "frame": f,
            "macro_ms": round(d["macro"] / TICKS_PER_MS, 3),
            "fine_ms": round(d["fine"] / TICKS_PER_MS, 3),
            "texture_ms": round(d["texture"] / TICKS_PER_MS, 3),
            "paint_ms": round(d["paint"] / TICKS_PER_MS, 3),
            "total_ms": round(sum(d.values()) / TICKS_PER_MS, 3),
            "sim_frame": f % 3 == 0,
            "band": (f - 1) % BANDS,
        })
    sim = [r for r in out_frames if r["sim_frame"]]
    light = [r for r in out_frames if not r["sim_frame"]]
    band0 = [r for r in out_frames if r["band"] == 0]
    return {
        "ticks_hz": int(meta.get("ticks_hz", TICKS_HZ)),
        "first_frame": frames[0],
        "frame_count": len(frames),
        "bands": BANDS,
        "frames": out_frames,
        "classes": {
            "sim_frame": {"n": len(sim),
                          "total_ms": round(statistics.mean(r["total_ms"] for r in sim), 3),
                          "macro_ms": round(statistics.mean(r["macro_ms"] for r in sim), 3)},
            "light_frame": {"n": len(light),
                            "total_ms": round(statistics.mean(r["total_ms"] for r in light), 3),
                            "macro_ms": round(statistics.mean(r["macro_ms"] for r in light), 3)},
            "band0": {"n": len(band0),
                      "texture_ms": round(statistics.mean(r["texture_ms"] for r in band0), 3)},
        },
        "summary": meta.get("summary"),
        "evidence": "MEASURED-PHYS-USB",
    }


def build_report(stg_log: Path | None = None) -> dict:
    baseline_tasks = serial_tasks()
    baseline = run(baseline_tasks)
    totals = resource_totals(baseline_tasks)
    scenarios = [
        scenario("serial", "Measured 143-A b8 order; no overlap.", label="Serial 143-A b8 (measured)"),
        scenario("macro-apply-20", "Macro hidden apply/blend CPU cost 20% lower.",
                 label="Apply CPU −20%", apply_factor=0.8),
        scenario("macro-teacher-20", "Macro Gray-Scott teacher CPU cost 20% lower.",
                 label="Teacher CPU −20%", teacher_factor=0.8),
        scenario("macro-motes-20", "Macro particle+trail sparse CPU cost 20% lower.",
                 label="Motes CPU −20%", motes_factor=0.8),
        scenario("texture-minus20", "Fused texture+palette expansion cost 20% lower.",
                 label="Texture CPU −20%", texture_factor=0.8),
        scenario("fine-cpu-half", "Fine pack/submit/join/scatter CPU cost halved.",
                 label="Fine CPU cost halved", fine_cpu_factor=0.5),
        scenario("texture-rsp", "Texture expanded on the RSP (hypothetical).",
                 label="Texture on RSP", texture_on="rsp"),
        scenario("paint-dp", "Remaining framebuffer flush moved to the DP.",
                 label="Flush on DP", paint_on="dp"),
        scenario("all-cpu-minus", "Apply −20%, teacher −20%, texture −20%, fine CPU −50%, motes −20%.",
                 label="All CPU paths −20–50%", apply_factor=0.8, teacher_factor=0.8,
                 motes_factor=0.8, fine_cpu_factor=0.5, texture_factor=0.8),
    ]
    for row in scenarios:
        row["gain_pct"] = round((FRAME_MS / row["steady_state_bound_ms"] - 1) * 100, 2)
    report = {
        "schema": "neural-life.frame-solver.v2",
        "best_verified": {
            "id": "143-A",
            "variant": "b8: b7 + hand-scheduled MIPS batch kernel fusing neural apply with blend and snapshot (lowest STG mean)",
            "build_tag": "V31",
            "rom_sha256": "3492154b138bd60d4803f79b7a07a92e24e831e85453ac1e60f168f11b0be7e6",
            "gate_sha256": "d544b9f5882912e8e082a1ca8b4cd9d1bb3919436c38662791d90c33a76c59e3",
            "checked_reference": {
                "id": "129-A",
                "rom_sha256": "04899e90ed8c811c590415a5bd25fc2791181d715b656202478c3dc06b986a42",
                "gate_sha256": "f9a0ca1c7977bc16f8ee47b5dd847ba79609aa8240560dd6922245308d9d0ef4",
                "physical_checked_run": "131-A",
                "note": "b1 has the long checked physical oracle run; b8's checked twin passed the Ares gate (64 generations, 65,536 snapshot cells, 2,544,284 texture oracle pixels, zero errors) and b8's checked ROM ran on rev1.0 silicon in 144-A through step 272 with zero RSP/snapshot/V20/texture-oracle errors (bitwise apply output compare via ln_float_errors).",
            },
            "evidence": "MEASURED-PHYS-USB",
        },
        "evidence": {
            "stage_totals": "MEASURED-PHYS (143-A b8 fixed-safe STG, 64 display iterations)",
            "macro_split": "MEASURED-PHYS proportions from 140-A CPU_SPLIT/RSP_NEURAL_PIPE (steady last 8 of 18 blocks, instrumented b6 twin), scaled to 141-A b7 macro total then shifted to 143-A b8 macro total with the delta assigned to apply; no fresh b8 instrumented profile",
            "fine_windows": "SIM-PIPE-UNVALIDATED (V27 same-geometry proportions scaled to 143-A b8 fine total)",
            "schedule": "SIM-UNVALIDATED",
            "trace": "MEASURED-PHYS-USB (143-A b8 fixed-safe 64-frame STG)",
        },
        "measured": {
            "frame_ms": FRAME_MS,
            "display_iterations_per_s": round(1000 / FRAME_MS, 2),
            "stages_ms": {
                "macro": MACRO_MS,
                "fine": FINE_MS,
                "texture": TEXTURE_MS,
                "paint": PAINT_MS,
            },
            "stage_ticks": {
                "macro": ms(MACRO_MS),
                "fine": ms(FINE_MS),
                "texture": TEXTURE,
                "paint": PAINT,
            },
            "macro_split_ticks": MACRO,
            "macro_split_ticks_per_step_source": _PHYS_MACRO_STEP,
            "fine_windows_ticks_per_tile": FINE,
            "fine_tail_ticks": FINE_TAIL,
        },
        "baseline": baseline,
        "resource_totals_ms": totals,
        "scenarios": scenarios,
    }
    if stg_log is not None:
        report["stg_trace"] = _read_stg_trace(stg_log)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("build/life_solver.json"))
    p.add_argument("--stg-log", type=Path, default=None,
                   help="verified STG guest_usb.log to embed per-frame trace")
    args = p.parse_args()
    report = build_report(args.stg_log)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "out": str(args.out),
        "frame_ms": report["measured"]["frame_ms"],
        "baseline_makespan_ms": report["baseline"]["makespan_ms"],
        "baseline_utilization": report["baseline"]["utilization"],
        "resource_totals_ms": report["resource_totals_ms"],
        "has_trace": "stg_trace" in report,
        "scenarios": [
            {k: row[k] for k in ("id", "steady_state_bound_ms", "steady_state_it_s", "gain_pct")}
            for row in report["scenarios"]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()

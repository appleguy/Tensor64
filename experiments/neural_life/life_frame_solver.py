#!/usr/bin/env python3
"""Neural Life frame solver: measured stages -> Tick resource DAG.

This is an analysis tool, not a ROM builder. It takes the latest measured
original-N64 stage means (197-A oc16e: oc15pad plus split light-row upper/delta
arrays and direct detail-LUT indexing in the non-V2 texture path, build-lineage
tag V31; lowest physical STG mean) and builds a deterministic CPU/RSP/DP/VI
task graph, plus a small design-space table.

Evidence:
  * stage totals: MEASURED-PHYS (197-A oc16e STG, 64 display iterations, ROM
    SHA-256 1cb8f316...; fresh recheck 199-A 15.560655 ms/frame). Paired 128
    frames against oc15pad (196-A/197-A and 198-A/199-A pairs): total
    -0.163793 ms/frame (se 0.003884, 95% CI [-0.171479, -0.156107],
    128/128 frames); macro +0.004038 (CI crosses zero), fine -0.001732 (CI
    crosses zero), texture -0.166087 (se 0.002509, CI [-0.171053, -0.161121],
    128/128), paint -0.000012 ms. This supersedes 187-A oc15pad (15.723735
    ms/frame, d8fbf6a1...), 169-A oc11 (15.844672 ms/frame, b4590f70...), and
    earlier oc10 (16.017964), oc8 (16.601544), oc7 (16.661605), oc6
    (16.740586), oc5 (16.801138), oc4 rejected (17.195470), oc3 (17.182672),
    ocbb2 (17.295876), b8 (17.477954), b7 (18.317151), b6 (18.564461), b1
    (18.616259), 121-A (19.190854), 119-A (19.202), 111-A (21.710), 107-A
    (22.048), 105-A (22.246) and 102-A (22.412). Oc9 (V31_BOUND_FAST,
    7e64d28f...) passed its Ares STG gate but was not physically tested, has
    no checked twin, and was not promoted. Oc15 (int32 apply without layout
    pad) measured 15.799028 ms/frame but was not promoted: paired total vs
    oc11 was -0.044511 ms/frame (se 0.022790, CI [-0.090091, +0.001068],
    22/64) with reproducible fine (+0.069580, CI [0.064764,0.074395], 0/64)
    and texture (+0.013206) regressions; its .text was 512 B shorter, shifting
    every post-apply helper down by 512 B. Oc15pad adds 512 B of generated
    .text pad after life_apply_sparse2_batch, restoring oc11 post-apply helper
    addresses (lf2_init 0x80017900, lf2_submit_direct_slot 0x80017940,
    lf2_wait_direct_slot 0x80017a60, ln_init 0x80017d40, ln_wait 0x80017f80,
    data_cache_hit_writeback 0x80018020) and recovering fine/texture. Oc16e
    keeps that layout and replaces the packed light row with separate
    uint16_t upper / int16_t delta arrays plus direct detail-LUT indexing,
    cutting texture 5.550457 -> 5.384086 ms in the 196-A/197-A pair (-0.166371,
    se 0.003622, CI [-0.173608, -0.159134], 64/64) while macro and fine stayed
    flat.
  * macro sub-stage split: MEASURED-PHYS proportions from the fresh 189-A
    oc15pad CPU_PROFILE diagnostic (non-STG profiled twin SHA b86fce7e...,
    45 s deadline, 58 CPU_SPLIT / 57 RSP_NEURAL_PIPE blocks of 16 steps,
    46.875 MHz ticks): per macro step gather 90,068, teacher 314,526, fence
    wait 360, apply 342,856, snapshot 205, clear 0, particles 116,159, trail
    145,896, other 317 ticks; neural total = gather+teacher+wait+apply =
    747,810 ticks/step. The profile twin's macro_ticks_per_frame mean is
    340,340 vs the 187-A oc15pad STG physical 347,614 (~2.1% lower), so only
    the per-step proportions are used, scaled to the 197-A physical macro
    total (347,756 ticks/frame).
  * fine sub-stage windows: SIM-PIPE-UNVALIDATED proportions from the V27
    same-geometry tile profile, scaled to the 197-A oc16e fine total
    (2.754758 ms).
  * texture: MEASURED-PHYS stage decompositions. Oc16e's split light rows and
    direct detail-LUT index cut texture 5.550611 -> 5.384086 ms in the
    198-A/199-A pair (-0.165803, se 0.003503, CI [-0.172803, -0.158803],
    64/64) with macro/fine flat; 197-A vs 196-A gives the same texture result
    (-0.166371 ms). The remaining texture work is still CPU-serial. These are
    MEASURED-PHYS stage decompositions and are not modelled as separate tasks.
  * task schedule: SIM-UNVALIDATED. A simulated span is not an observed
    hardware stall and says nothing about TV visibility.
  * per-frame trace: MEASURED-PHYS-USB (197-A oc16e 64-frame STG rows).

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

# 197-A oc16e fixed-safe physical STG stage means (ms per display iteration,
# 64 frames). Exact STG-row means from the 256 rows (256 / 64 = 4 stages/frame).
MACRO_MS = 7.418801
FINE_MS = 2.754758
TEXTURE_MS = 5.384086
PAINT_MS = 0.000224
FRAME_MS = 15.557869

# Fresh 189-A oc15pad physical CPU_PROFILE per macro step (Count ticks, mean of
# 58 CPU_SPLIT / 57 RSP_NEURAL_PIPE blocks, steps=16, 46.875 MHz). The profiled
# non-STG twin ran ~2.1% below the STG physical macro total (340,340 vs 347,614
# ticks per display frame), so these raw per-step proportions are scaled to the
# 197-A physical macro total (347,756 ticks/frame). Snapshot is inline, clear is
# zero under packed motes, and neural = gather+teacher+wait+apply.
_PHYS_MACRO_STEP = {
    "gather": 90_068,
    "teacher": 314_526,
    "wait": 360,
    "apply": 342_856,
    "snapshot": 205,
    "clear": 0,
    "particle": 116_159,
    "trail": 145_896,
    "other": 317,
}

# V27 same-geometry per-tile pipeline windows (Count ticks). These were
# measured on the older 512x240 pack path; they are scaled as a whole to
# the 197-A oc16e fine total, so only their relative proportions are used.
_V27_SUBMIT = 2_117
_V27_PREPARE = 13_410
_V27_JOIN = 893
_V27_SCATTER = 5_135
_OLD_FINE_TICKS = 11.574 * TICKS_PER_MS


def ms(value: float) -> int:
    return round(value * TICKS_PER_MS)


def _scale_macro() -> dict[str, int]:
    """Scale fresh 189-A per-step profile proportions to the 197-A macro total."""
    total = ms(MACRO_MS)
    raw_total = sum(_PHYS_MACRO_STEP.values())
    out = {k: round(total * v / raw_total) for k, v in _PHYS_MACRO_STEP.items()}
    # Keep the exact total: absorb rounding residual on apply (largest part).
    out["apply"] += total - sum(out.values())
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
        "trace": chrome_trace(schedule, TICKS_HZ, "Neural Life 197-A oc16e measured-stage model"),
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
        scenario("serial", "Measured 197-A oc16e order; no overlap.", label="Serial 197-A oc16e (measured)"),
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
            "id": "197-A",
            "variant": "oc16e: oc15pad + split light-row upper/delta arrays and direct detail-LUT indexing in the non-V2 texture path (lowest STG mean)",
            "build_tag": "V31",
            "rom_sha256": "1cb8f3164ebafe907fd90248c2619ed0dbfdfaa54329c2b275ea9f07f08e2493",
            "gate_sha256": "bcdf08b4c9ea3254152dd2b57957e6abcea752e6309ea2ab887277690cc517d8",
            "previous_best": {
                "id": "187-A",
                "variant": "oc15pad: oc11 + int32 interleaved RSP accumulators/direct lw apply + 512 B post-apply .text layout pad",
                "rom_sha256": "d8fbf6a187c8cfe3dcf062db0e5378ecda82b568f079c8394a49ea8c48ad0a3c",
                "gate_sha256": "71f1c34e8df78b56ecba78e066b53123d917b06b3ef44856f1f6cc6f3e319698",
                "frame_ms": 15.723735,
            },
            "checked_reference": {
                "id": "129-A",
                "rom_sha256": "04899e90ed8c811c590415a5bd25fc2791181d715b656202478c3dc06b986a42",
                "gate_sha256": "f9a0ca1c7977bc16f8ee47b5dd847ba79609aa8240560dd6922245308d9d0ef4",
                "physical_checked_run": "131-A",
                "note": "b1 has the longest checked physical oracle run; oc16e's checked twin passed the Ares gate (64 generations, 65,536 snapshot cells, 4,903,580 texture oracle pixels including 2,359,296 odd-row comparisons, zero errors, all_rsp_ok=true, v20_scatter_ok=true, bad_cache=0) and ran on rev1.0 silicon in 200-A through a deadline-180 cut: 81 TEXTURE_ORACLE lines through frame 3888 (96,945,591 pixels, errors=0), 85 RSP_NEURAL_CHECK lines through step 1295 all ok=1/errors=0/quant_errors=0/float_errors=0, 84 SNAPSHOT_CHECK lines through step 1296 (1,327,104 cells, errors=0), V20 gen0/1 tiles=240 cells=122880 errors=0, no failure lines. 200-A did not reach its terminal marker; it is not a completed run.",
            },
            "evidence": "MEASURED-PHYS-USB",
        },
        "evidence": {
            "stage_totals": "MEASURED-PHYS (197-A oc16e fixed-safe STG, 64 display iterations; fresh 199-A recheck 15.560655 ms/frame; paired 128 frames across 196-A/197-A and 198-A/199-A vs oc15pad: total -0.163793 ms/frame, se 0.003884, 95% CI [-0.171479,-0.156107], 128/128 frames; macro +0.004038, fine -0.001732, texture -0.166087, paint -0.000012)",
            "macro_split": "MEASURED-PHYS fresh per-step proportions from 189-A oc15pad CPU_PROFILE/RSP_NEURAL_PIPE (non-STG profiled twin SHA b86fce7e6abbafae0a094027b6f45b729d79ac64002e7cd18a32a9dc88de64f1, 45 s deadline, 58 CPU_SPLIT / 57 RSP_NEURAL_PIPE blocks of 16 steps; mean gather 90,068, teacher 314,526, wait 360, apply 342,856, snapshot 205, clear 0, particle 116,159, trail 145,896, other 317 ticks/step), scaled to the 197-A physical macro total (347,756 ticks/frame; profile twin macro_ticks_per_frame mean 340,340 vs 187-A oc15pad STG physical 347,614, ~2.1% lower)",
            "fine_windows": "SIM-PIPE-UNVALIDATED (V27 same-geometry proportions scaled to 197-A oc16e fine total)",
            "texture_per_band": "MEASURED-PHYS decomposition: oc16e replaced the packed light row with separate uint16_t upper / int16_t delta arrays and direct life_texture_detail_lut[(phase<<8)|energy]-28 indexing; 196-A oc15pad vs 197-A oc16e texture 5.550457 -> 5.384086 ms (-0.166371, se 0.003622, 95% CI [-0.173608,-0.159134], 64/64), macro +0.003762 (CI crosses zero), fine -0.002786 (CI crosses zero), total 15.723289 -> 15.557869 ms/frame (-0.165420, se 0.005799, CI [-0.177008,-0.153832], 64/64). Fresh 198-A/199-A pair repeats it: texture -0.165803 (CI [-0.172803,-0.158803], 64/64), total -0.162166 (CI [-0.172572,-0.151760], 64/64). Oc15pad itself (187-A) had restored the post-apply .text layout after unpromoted oc15; oc16e keeps that layout (.text 0x273f0, helpers at oc11 addresses)",
            "schedule": "SIM-UNVALIDATED",
            "trace": "MEASURED-PHYS-USB (197-A oc16e fixed-safe 64-frame STG)",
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

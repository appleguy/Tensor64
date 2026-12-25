from pathlib import Path
p=Path('/Volumes/sNVM/workspaces/Tensor64/repo/experiments/neural_life/life_frame_solver.py')
s=p.read_text()

old_doc_start=s.index('"""Neural Life frame solver')
old_doc_end=s.index('"""\nfrom __future__ import annotations', old_doc_start)+4
new_doc='''"""Neural Life frame solver: measured stages -> Tick resource DAG.

This is an analysis tool, not a ROM builder. It takes the latest measured
original-N64 stage means (169-A oc11: oc10 plus the fixed full-row teacher CDE
loop, build-lineage tag V31; lowest physical STG mean) and builds a
deterministic CPU/RSP/DP/VI task graph, plus a small design-space table.

Evidence:
  * stage totals: MEASURED-PHYS (169-A oc11 STG, 64 display iterations, ROM
    SHA-256 b4590f70...). This supersedes 166-A oc10 (16.017964 ms/frame,
    2fa1fa90...), 163-A oc8 (16.601544 ms/frame, 637f4854...), 160-A oc7
    (16.661605 ms/frame, 4299c17e...), 157-A oc6 (16.740586 ms/frame,
    058514ad...), 154-A oc5 (16.801138 ms/frame, eeb1b2fd...), 151-A oc4
    (17.195470 ms, rejected), 148-A oc3 (17.182672 ms/frame, 2c67ab56...),
    146-A ocbb2 (17.295876 ms/frame, 44dd0196...), 143-A b8 (17.477954
    ms/frame, 3492154b...), 141-A b7 (18.317151 ms/frame, d19f49ff...),
    138-A b6 (18.564461 ms/frame, 3a74fca8...), 129-A b1 (18.616259
    ms/frame, 04899e90...), 121-A (19.190854 ms/frame, 25d8452b...), 119-A
    (19.202), 111-A (21.710), 107-A (22.048), 105-A (22.246) and 102-A
    (22.412). Oc9 (V31_BOUND_FAST, 7e64d28f...) passed its Ares STG gate but
    was not physically tested, has no checked twin, and was not promoted.
  * macro sub-stage split: MEASURED-PHYS proportions from the fresh 172-A
    oc11 CPU_PROFILE diagnostic (non-STG profiled twin, 45 s deadline, 58
    CPU_SPLIT / 57 RSP_NEURAL_PIPE blocks of 16 steps, 46.875 MHz ticks):
    per macro step gather 90,196, teacher 315,102, fence wait 363, apply
    361,787, snapshot counter 168 (work folded inline), clear 0, particles
    115,259, trail 145,477, other 338 ticks; neural total = gather+teacher+
    wait+apply = 767,448 ticks/step. The profile twin's macro_ticks_per_frame
    mean is 346,489 vs the 169-A STG physical 353,658 (~2% lower), so only
    the per-step proportions are used, scaled to the physical macro total.
    This replaces the older 140-A proportions that were scaled forward
    through b7/b8/oc3/oc5/oc6/oc7/oc8/oc10.
  * fine sub-stage windows: SIM-PIPE-UNVALIDATED proportions from the V27
    same-geometry tile profile, scaled to the 169-A oc11 fine total (2.758
    ms).
  * texture: MEASURED-PHYS stage decompositions. Ocbb2 bounded badge cut
    band-0 texture; oc3 chunked odd-row copy moved texture; oc5 packed motes
    moved texture 5.573135 -> 5.551365 ms (-0.022 ms/frame, paired se
    0.006). Oc6/oc7/oc8/oc10/oc11 RSP cache and CDE tuning moved texture
    within noise (oc11 vs oc10: 5.545370 -> 5.542115 ms, -0.003 ms, se
    0.004) while macro drove the gains. These are MEASURED-PHYS stage
    decompositions and are not modelled as separate tasks.
  * task schedule: SIM-UNVALIDATED. A simulated span is not an observed
    hardware stall and says nothing about TV visibility.
  * per-frame trace: MEASURED-PHYS-USB (169-A oc11 64-frame STG rows).

Run from the repo root or this directory:
  python3 experiments/neural_life/life_frame_solver.py --out build/life_solver.json
  Add --stg-log <guest_usb.log> to embed the verified 64-frame STG trace.
"""
'''
s=s[:old_doc_start]+new_doc+s[old_doc_end:]

# constants block
a=s.index('# 166-A oc10 fixed-safe physical STG stage means')
b=s.index('# V27 same-geometry per-tile pipeline windows')
new_const='''# 169-A oc11 fixed-safe physical STG stage means (ms per display iteration, 64
# frames). Exact STG-row means from the 256 rows (256 / 64 = 4 stages per frame).
MACRO_MS = 7.544698
FINE_MS = 2.757829
TEXTURE_MS = 5.542115
PAINT_MS = 0.000029
FRAME_MS = 15.844672

# Fresh 172-A oc11 physical CPU_PROFILE per macro step (Count ticks, mean of
# 58 CPU_SPLIT / 57 RSP_NEURAL_PIPE blocks, steps=16, 46.875 MHz). The profiled
# non-STG twin ran ~2% below the STG physical macro total (346,489 vs 353,658
# ticks per display frame), so these raw per-step proportions are scaled to the
# 169-A physical macro total. Snapshot work is folded inline (near zero), clear
# is zero under packed motes, and neural = gather+teacher+wait+apply.
_PHYS_MACRO_STEP = {
    "gather": 90_196,
    "teacher": 315_102,
    "wait": 363,
    "apply": 361_787,
    "snapshot": 168,
    "clear": 0,
    "particle": 115_259,
    "trail": 145_477,
    "other": 338,
}

'''
s=s[:a]+new_const+s[b:]

# _scale_macro body
a=s.index('def _scale_macro() -> dict[str, int]:')
b=s.index('def _fine_windows()', a)
new_scale='''def _scale_macro() -> dict[str, int]:
    """Scale fresh 172-A per-step profile proportions to the 169-A macro total."""
    total = ms(MACRO_MS)
    raw_total = sum(_PHYS_MACRO_STEP.values())
    out = {k: round(total * v / raw_total) for k, v in _PHYS_MACRO_STEP.items()}
    # Keep the exact total: absorb rounding residual on apply (largest part).
    out["apply"] += total - sum(out.values())
    return out


'''
s=s[:a]+new_scale+s[b:]

# build_report strings
def rep(old,new,count=1):
    global s
    assert s.count(old)==count,(old[:60],s.count(old))
    s=s.replace(old,new)

rep('"trace": chrome_trace(schedule, TICKS_HZ, "Neural Life 166-A oc10 measured-stage model"),',
    '"trace": chrome_trace(schedule, TICKS_HZ, "Neural Life 169-A oc11 measured-stage model"),')
rep('scenario("serial", "Measured 166-A oc10 order; no overlap.", label="Serial 166-A oc10 (measured)"),',
    'scenario("serial", "Measured 169-A oc11 order; no overlap.", label="Serial 169-A oc11 (measured)"),')

old_best_start=s.index('        "best_verified": {')
old_best_end=s.index('        "evidence": {', old_best_start)
new_best='''        "best_verified": {
            "id": "169-A",
            "variant": "oc11: oc10 plus fixed full-row teacher CDE loop (full 32 KiB/step teacher rows; lowest STG mean)",
            "build_tag": "V31",
            "rom_sha256": "b4590f70ab4a0a85f62562c69a170766b856421006ed358abe5e1013c7ba38d6",
            "gate_sha256": "2a83626ab71f058de95db107248a9ed20730fca8e22400e207fcf850f23262cd",
            "previous_best": {
                "id": "166-A",
                "variant": "oc10",
                "rom_sha256": "2fa1fa90a4c57be2dbdbd124545612322c4f9577ca2e9ad9873807c5ce28b24c",
                "gate_sha256": "627d2a140a10d8131487a02ffcc726e71c7b1515ae02d5916b8cc2e0b69f4510",
                "frame_ms": 16.017964,
            },
            "checked_reference": {
                "id": "129-A",
                "rom_sha256": "04899e90ed8c811c590415a5bd25fc2791181d715b656202478c3dc06b986a42",
                "gate_sha256": "f9a0ca1c7977bc16f8ee47b5dd847ba79609aa8240560dd6922245308d9d0ef4",
                "physical_checked_run": "131-A",
                "note": "b1 has the longest checked physical oracle run; oc11's checked twin passed the Ares gate (64 generations, 65,536 snapshot cells, 4,903,580 texture oracle pixels including 2,359,296 odd-row comparisons, zero errors, all_rsp_ok=true, v20_scatter_ok=true, bad_cache=0) and ran on rev1.0 silicon in 170-A through a deadline-180 cut: 80 TEXTURE_ORACLE lines through frame 3840 (95,750,615 pixels, errors=0), 84 RSP_NEURAL_CHECK lines through step 1279 all ok=1/errors=0/quant_errors=0/float_errors=0, 83 SNAPSHOT_CHECK lines through step 1280 (1,310,720 cells, errors=0), V20 gen0/1 tiles=240 cells=122880 errors=0, no failure lines. 170-A did not reach its terminal marker; it is not a completed run.",
            },
            "evidence": "MEASURED-PHYS-USB",
        },
'''
s=s[:old_best_start]+new_best+s[old_best_end:]

old_ev_start=s.index('        "evidence": {')
old_ev_end=s.index('        "measured": {', old_ev_start)
new_ev='''        "evidence": {
            "stage_totals": "MEASURED-PHYS (169-A oc11 fixed-safe STG, 64 display iterations)",
            "macro_split": "MEASURED-PHYS fresh per-step proportions from 172-A oc11 CPU_PROFILE/RSP_NEURAL_PIPE (non-STG profiled twin, 45 s deadline, 58 CPU_SPLIT / 57 RSP_NEURAL_PIPE blocks of 16 steps; mean gather 90,196, teacher 315,102, wait 363, apply 361,787, snapshot 168, clear 0, particle 115,259, trail 145,477, other 338 ticks/step), scaled to the 169-A physical macro total (profile twin macro_ticks_per_frame 346,489 vs STG physical 353,658, ~2% lower)",
            "fine_windows": "SIM-PIPE-UNVALIDATED (V27 same-geometry proportions scaled to 169-A oc11 fine total)",
            "texture_per_band": "MEASURED-PHYS decomposition: ocbb2 bounded badge cut band-0 texture 7.359 -> 5.741 ms; oc3 chunked copy moved texture 5.545706 -> 5.573135 ms (+0.027); oc5 packed motes moved texture 5.573135 -> 5.551365 (-0.022 ms/frame, paired se 0.006); oc6/oc7/oc8/oc10 RSP cache and CDE tuning left texture within noise; oc11 (fixed full-row teacher CDE) left texture 5.545370 -> 5.542115 (-0.003 ms, paired se 0.004), fine +0.000 ms (se 0.003) and macro -0.170 ms (se 0.030) drove total 16.017964 -> 15.844672 ms/frame (-0.173292 ms vs oc10, paired 95% CI [-0.231730,-0.114854], 47/64 frames)",
            "schedule": "SIM-UNVALIDATED",
            "trace": "MEASURED-PHYS-USB (169-A oc11 fixed-safe 64-frame STG)",
        },
'''
s=s[:old_ev_start]+new_ev+s[old_ev_end:]
p.write_text(s)
print('solver patched', len(s))

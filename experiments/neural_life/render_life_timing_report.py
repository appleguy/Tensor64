#!/usr/bin/env python3
"""Render the Neural Life CPU/RSP timing report from build/life_solver.json.

The page is self-contained. Measured stage totals and the 64-frame console
trace are embedded alongside the explicitly labelled SIM-UNVALIDATED schedule.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
DEFAULT_SOLVER = HERE.parent / "build" / "life_solver.json"
DEFAULT_OUT = REPO.parent / "reports" / "life-cpu-rsp-timing-20261218.html"

PROGRESSION = [
    ("69-A", "2953b1ff", 26.892, "RSP_META old layout physical baseline"),
    ("raw64", "10d94b50", 26.091, "Raw-phase 1280 B DMA packet + RSP raw layout"),
    ("89-A", "a1480bbf", 24.936, "Sparse mote row buckets (incremental overlay)"),
    ("90-A", "cd2aacfc", 24.685, "Sequential packed texture loop"),
    ("91-A", "24a7f293", 24.325, "Row-fused texture + palette paint"),
    ("92-A", "d327c1e5", 23.455, "Paired CACHE 0x0D dirty-allocate prepass"),
    ("93-A", "5e708d63", 23.303, "Early integer ReLU threshold in apply"),
    ("94-A", "e17847e9", 22.911, "Fuse band-0 version badge into row path"),
    ("95-A", "245ec7e7", 22.668, "64-bit paired scanout stores"),
    ("96-A", "de7ac677", 22.626, "Packed upper/lower light row (later found FUSE_64 index bug)"),
    ("97-A", "2b21d0c0", 22.630, "Scheduler barrier removal (tie, not promoted)"),
    ("98-A", "de7ac677", 22.632, "Restore 96-A and confirm repeatability"),
    ("99-A", "ae1f26ca", 22.215, "Raw-phase mno-fix probe (unsafe mul hazards; FUSE_64 bug)"),
    ("101-A", "2597ec42", 22.419, "FUSE_64 fixed; mulsafe + asmfix, -mno-fix4300"),
    ("102-A", "2597ec42", 22.412, "Repeat fixed-safe STG"),
    ("105-A", "ab0b7b67", 22.246, "Exact SPARSE2 apply, first pass; fixed-safe"),
    ("107-A", "2bec1dc6", 22.048, "Hoisted weights/bias/scale in SPARSE2"),
    ("111-A", "4a69e157", 21.710, "Fused-direct texture + extended clamped palette"),
    ("119-A", "e9a5109c", 19.202, "Uncached fused-direct (KSEG1 stores + cache 0x11 invalidation)"),
    ("121-A", "25d8452b", 19.190, "Palette/LUT D-cache coloring"),
    ("123-A", "9c5d44a0", 20.312, "Cached64 probe (slower; not promoted)"),
    ("124-A", "6f91b05f", 14.165, "No-store control (loop DCE'd; proves store/compute cost, not promoted)"),
    ("127-A", "56996a2e", 19.408, "Instrumented CPU_PROFILE twin for fresh macro split"),
    ("129-A", "04899e90", 18.616, "b1: gather-fast + fused apply/blend on 121-A; checked-physical reference"),
    ("133-A", "be251ffd", 19.317, "b3: LUT fold + snapshot fuse; regressed +0.700 ms, LUT fold cost"),
    ("135-A", "1a033fea", 18.649, "b4: snapshot fuse (teacher v1); neutral +0.033 ms vs b1"),
    ("137-A", "92390eb8", 18.581, "b5: teacher V2 (spill-reduced, bit-exact host test); -0.035 ms vs b1"),
    ("138-A", "3a74fca8", 18.564, "b6: teacher V2 + fused snapshot; near-noise edge over b1"),
    ("140-A", "ea2df1bd", 18.358, "Instrumented CPU_PROFILE STG twin of b6 (fresh macro split, not a candidate)"),
    ("141-A", "d19f49ff", 18.317, "b7: lean SPLIT64 direct 64-bit fused texture loop; previous best (-0.299 ms vs b1)"),
    ("143-A", "3492154b", 17.478, "b8: hand-scheduled MIPS apply+blend+snapshot batch kernel; new lowest STG mean (-0.839 ms vs b7, -1.138 ms vs b1)"),
]

# Recent candidate detail table (physical STG except b2 which is Ares-only).
RECENT = [
    ("b2", "29d43406 / ed378a21", "Ares only", "pass (64 gen; texture 2,544,284 px, 0 errors)",
     "—", "—", "—", "—", "not physically run",
     "LUT fold only (fold phase 15-p into 0-7 via XOR; 2 KiB hot half). Ares gate clean; superseded by b3."),
    ("b3", "be251ffd / 2201cc05", "133-A STG", "pass (64 gen; snapshot 65,536 cells, 0 errors)",
     "9.831", "2.886", "6.599", "19.317", "+0.700 ms vs b1",
     "Regressed: LUT fold added serial integer ops per pixel while the full 4 KiB LUT already fit D-cache; snapshot fuse included."),
    ("b4", "1a033fea / fcf9bf88", "135-A STG", "pass (64 gen; snapshot 65,536 cells, 0 errors)",
     "9.707", "2.879", "6.062", "18.649", "+0.033 ms vs b1",
     "Snapshot fuse only in teacher v1: neutral (micro-step mean 28.209 vs 28.217 ms); inlining snapshot writes into the register-pressured v1 teacher offsets the saved loop."),
    ("b5", "92390eb8 / e082bb24", "137-A STG", "pass (64 gen; texture 2,544,284 px, 0 errors)",
     "9.683", "2.823", "6.074", "18.581", "-0.035 ms vs b1",
     "Teacher V2 only: spill-reduced per-channel teacher, bit-exact host test (0.176 s, OK), small edge within noise."),
    ("b6", "3a74fca8 / fcf9bf88", "138-A STG", "pass (64 gen; snapshot 65,536 cells, 0 errors)",
     "9.607", "2.886", "6.070", "18.564", "-0.052 ms vs b1",
     "Teacher V2 + fused snapshot: macro big-step mean 27.920 vs 28.217 ms; checked twin is byte-identical to b4c because teacher V2 is disabled under LIFE_RSP_VALIDATE; near-noise edge over b1."),
    ("b7", "d19f49ff / bea795ed", "141-A STG", "pass (64 gen; snapshot 65,536 cells; texture 2,544,284 px, 0 errors)",
     "9.606", "2.856", "5.854", "18.317", "-0.299 ms vs b1",
     "Lean SPLIT64 direct 64-bit fused texture loop: branch-free aligned path lets GCC unroll 2x; unaligned rows fall back to rowbuf copy. Texture 6.070→5.854 ms (−0.216 ms); previous best physical STG mean, -0.247 ms vs b6, -0.299 ms vs b1; static erratum scan clean; checked twin Ares-gated."),
    ("b8", "3492154b / d544b9f5", "143-A STG", "pass (64 gen; snapshot 65,536 cells; texture 2,544,284 px, 0 errors); checked physical 144-A through step 272, 0 errors",
     "8.733", "2.876", "5.868", "17.478", "-1.138 ms vs b1",
     "Hand-scheduled MIPS apply+blend+snapshot batch kernel for all 256 neural cells per step (LIFE_APPLY_ASM=1): macro 9.606→8.733 ms/frame (−0.873 ms); new best physical STG mean, -0.839 ms vs b7 and -1.138 ms vs b1; static erratum scan clean; checked twin Ares-gated and physically checked in 144-A (zero RSP/snapshot/V20/texture errors)."),
]



def esc(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--solver", type=Path, default=DEFAULT_SOLVER)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    data = json.loads(args.solver.read_text())
    measured = data["measured"]
    stages = measured["stages_ms"]
    split = measured["macro_split_ticks"]
    trace = data.get("stg_trace")
    if not trace:
        raise SystemExit("solver JSON has no stg_trace; pass --stg-log to life_frame_solver.py")
    classes = trace["classes"]
    baseline = data["baseline"]
    totals = data["resource_totals_ms"]
    scenarios = data["scenarios"]
    best = data["best_verified"]
    best_id = best["id"]
    frame_ms = measured["frame_ms"]
    ips = measured["display_iterations_per_s"]
    sim_total = classes["sim_frame"]["total_ms"]
    light_total = classes["light_frame"]["total_ms"]

    def bar_rows(items, vmax, unit="ms"):
        out = []
        for label, val, color in items:
            pct = max(0.0, val / vmax * 100.0)
            out.append(
                f'<div class="br"><span>{esc(label)}</span><div class="t">'
                f'<i style="width:{pct:.2f}%;background:var({color})"></i></div>'
                f'<span class="v">{val:.3g} {unit}</span></div>')
        return "\n".join(out)

    stage_items = [
        ("Macro neural + chemistry", stages["macro"], "--macro"),
        ("Fine RSP tissue", stages["fine"], "--fine"),
        ("Fused texture + expand", stages["texture"], "--texture"),
        ("Framebuffer flush", stages["paint"], "--paint"),
    ]
    stage_bars = bar_rows(stage_items, max(stages.values()))
    split_items = [
        ("Apply + blend", split["apply"] / 46875 * 1000, "--macro"),
        ("Teacher (overlaps RSP L1)", split["teacher"] / 46875 * 1000, "--rsp"),
        ("Mote trail", split["trail"] / 46875 * 1000, "--fine"),
        ("Gather / submit", split["gather"] / 46875 * 1000, "--dma"),
        ("Mote particles", split["particle"] / 46875 * 1000, "--fine"),
        ("Snapshot", split["snapshot"] / 46875 * 1000, "--paint"),
        ("Clear / other", (split["clear"] + split["other"]) / 46875 * 1000, "--vi"),
        ("RSP fence wait", split["wait"] / 46875 * 1000, "--vi"),
    ]
    split_bars = bar_rows(split_items, max(v for _, v, _ in split_items))

    prog_rows = "\n".join(
        f'<tr class="{"best" if rid == best_id else ""}"><td>{rid}</td><td><code>{sha[:8]}</code></td>'
        f'<td class="n">{ms:.3f}</td><td>{esc(note)}</td></tr>'
        for rid, sha, ms, note in PROGRESSION)
    recent_rows = "\n".join(
        f'<tr><td><b>{esc(build)}</b></td><td><code>{esc(shas)}</code></td>'
        f'<td>{esc(run)}</td><td class="n">{esc(macro)}</td><td class="n">{esc(fine)}</td>'
        f'<td class="n">{esc(texture)}</td><td class="n">{esc(total)}</td>'
        f'<td class="n">{esc(delta)}</td><td>{esc(gate)}</td><td>{esc(note)}</td></tr>'
        for build, shas, run, gate, macro, fine, texture, total, delta, note in RECENT)

    scen_rows = []
    best_bound = min(r["steady_state_bound_ms"] for r in scenarios)
    for row in scenarios:
        cls = ' class="best"' if row["steady_state_bound_ms"] == best_bound else ""
        scen_rows.append(
            f'<tr{cls}><td>{esc(row["name"])}</td>'
            f'<td class="n">{row["cpu_ms"]:.2f}</td>'
            f'<td class="n">{row["rsp_ms"]:.2f}</td>'
            f'<td class="n">{row["dp_ms"]:.2f}</td>'
            f'<td class="n">{row["steady_state_bound_ms"]:.2f}</td>'
            f'<td class="n">{row["steady_state_it_s"]:.1f}</td>'
            f'<td class="n">{row["one_frame_makespan_ms"]:.2f}</td></tr>')
    scen_html = "\n".join(scen_rows)

    # Zoom presets derived from the modeled DAG spans.
    spans = baseline["spans"]
    def span_window(prefix: str):
        ss = [s for s in spans if s["name"] == prefix or s["name"].startswith(prefix)]
        return (min(s["start_ms"] for s in ss), max(s["end_ms"] for s in ss))
    macro_win = span_window("macro:gather")[0], span_window("macro:other")[1]
    fine_win = span_window("fine:pack:0")[0], span_window("texture")[0]
    texture_win = span_window("texture")
    paint_win = span_window("paint")
    zoom_specs = [
        ("Whole frame", baseline["makespan_ms"], 0.0),
        ("Macro", round(macro_win[1] - macro_win[0], 3), macro_win[0]),
        ("Fine", round(fine_win[1] - fine_win[0], 3), fine_win[0]),
        ("Texture", round(texture_win[1] - texture_win[0], 3), texture_win[0]),
        ("Flush", round(paint_win[1] - paint_win[0], 3), paint_win[0]),
    ]
    zoom_buttons = "\n".join(
        f'<button data-w="{w:.3f}" data-x="{x:.3f}" aria-pressed="{"true" if i == 0 else "false"}">{esc(label)}</button>'
        for i, (label, w, x) in enumerate(zoom_specs))
    presets = {str(round(w, 3)): round(x, 3) for _, w, x in zoom_specs}

    payload = {
        "solver": data,
        "progression": [
            {"id": rid, "sha": sha, "ms": ms, "note": note}
            for rid, sha, ms, note in PROGRESSION
        ],
        "presets": presets,
    }
    data_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")

    gap_html = f"""
<section class="band"><div class="wrap">
  <h2>What the run looks like; where the time goes; possible leaps</h2>
  <p class="note">The visible run is a 512×240 intrinsic fine tissue updated one 24-row band per display iteration by the RSP vector kernel (10 bands = one complete fine pass, about 5.7 passes/s at the measured average rate), while a 32×32 eight-channel neural + procedural macro chemistry steps every third iteration and feeds the tissue driver/light snapshots; 768 motes add sparse trails and afterglow, and the CPU expands each band directly into the single 512×480i RGBA16 framebuffer. The console averages {ips:.2f} display iterations/s, but the cadence is bimodal: about {light_total:.2f} ms on two frames and {sim_total:.2f} ms on the macro frame.</p>
  <p class="note"><strong>Bottleneck:</strong> CPU-serial work, not RSP or RDP. Modeled CPU busy is {totals['cpu']:.2f} ms of the {baseline['makespan_ms']:.2f} ms modeled average frame (measured mean {frame_ms:.3f} ms); the RSP is busy about {totals['rsp']:.2f} ms ({baseline['utilization']['rsp']:.1f}% model upper estimate) and is mostly hidden under CPU teacher/packing, while DP/RDP is 0% in this path. Stage shares: fused texture {stages['texture']:.2f} ms ({stages['texture']/frame_ms*100:.0f}%), macro {stages['macro']:.2f} ms average ({stages['macro']/frame_ms*100:.0f}%), fine {stages['fine']:.2f} ms, paint {stages['paint']:.3f} ms. Per macro step (~26 ms every third frame): teacher ≈ {split['teacher']/46875*1000:.2f} ms/frame average, apply ≈ {split['apply']/46875*1000:.2f}, motes ≈ {(split['particle']+split['trail'])/46875*1000:.2f}, gather ≈ {split['gather']/46875*1000:.2f}. The teacher model puts ~37% of its cycles in cache misses and the apply kernel model ~34%; both are SIM-UNVALIDATED.</p>
  <div class="scroll"><table>
    <thead><tr><th>Candidate lever</th><th class="n">Held now</th><th class="n">Expected saving (estimate)</th><th>Risk / gate</th></tr></thead>
    <tbody>
      <tr><td><strong>RSP motes offload</strong> — exact particle and sparse trail/afterglow work on the mostly idle RSP</td><td class="n">{(split['particle']+split['trail'])/46875*1000:.2f} ms/frame CPU average</td><td class="n">1.0–2.0 ms/frame<br>(trail-only 0.5–1.1)</td><td>Medium. Trail active-list scatter/gather and particle steering must stay bit-exact; RSP busy ~{baseline['utilization']['rsp']:.0f}% model upper estimate leaves room.</td></tr>
      <tr><td><strong>Texture → RDP CI8 palette expansion</strong> — write one CI8 byte per cell and let the idle RDP expand/upscale</td><td class="n">{stages['texture']:.2f} ms/frame CPU ({stages['texture']/frame_ms*100:.0f}%)</td><td class="n">2.0–3.4 ms/frame<br>(previous 3.42 ms Ares result invalid)</td><td>High reward, high risk. Existing <code>LIFE_RDP_PALETTE</code> path is off and incompatible with the current 480i build; needs a real pixel oracle, 480i scaling and RSPQ/V20 co-schedule qualification.</td></tr>
      <tr><td><strong>Macro layout + hand-scheduled teacher kernel</strong> — remove compiler nops/address/constant reloads and reduce D-cache misses while preserving exact FP order</td><td class="n">teacher ≈ {split['teacher']/46875*1000:.2f}, apply ≈ {split['apply']/46875*1000:.2f} ms/frame average</td><td class="n">~0.2 ms/frame teacher scheduling; ~0.4–0.9 ms/frame combined with layout/miss cuts</td><td>Low–medium. Existing <code>sim_teacher.py</code> model (717 cycles/cell at flat 60-cycle miss; removing nops/address/const reloads would save ~50 cycles/cell). Checked oracles gate every change.</td></tr>
      <tr><td><strong>Stage-pipeline macro across its 3 display frames</strong> — spread gather/teacher/apply/motes instead of one ~32–35 ms frame</td><td class="n">two ~{light_total:.1f} ms + one ~{sim_total:.1f} ms frame</td><td class="n">0 ms average by itself; uniform ~{frame_ms:.1f} ms iterations and removes 35 ms hitches</td><td>Algorithmic/scheduling change (same average work and evolution rate). Combined with any ≥0.9 ms/frame cut, crosses 16.7 ms. Changing macro period trades evolution speed for load (period 4 ≈ 15.3 ms average, 1.33× slower).</td></tr>
    </tbody>
  </table></div>
  <p class="note" style="margin-top:10px"><strong>Algorithmic / visual directions</strong> (sc64-dispatched nano ideation lanes, analytical operation estimates, not N64 timings; no approximation or quantization without owner approval, and finer intrinsic resolution rather than cosmetic blur): exact-integer conserved multi-species flow ecology with inherited rule tags (~100–180 ops/cell/frame); temporal multirate channels / coarse–fine slow fields with RSP-tiled 4×4-plus-halo small-rule mixtures (1.15 KiB per input buffer fits DMEM); compact Growing NCA 48→H→16 or µNCA for growth/repair; cheap renderer levers such as CI8 palette cycling, exact iso-contours, normal-index palette lighting and max-afterglow.</p>
</div></section>
"""
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Neural Life: {frame_ms:.1f} ms, the CPU is still the frame</title>
<meta name="claude:search" content="A measured and simulated CPU/RSP timing page for Neural Life on the Nintendo 64, including the detailed optimization log since the timing thread started. The latest fixed-safe 143-A b8 ROM (b7 plus hand-scheduled MIPS apply+blend+snapshot batch kernel, build tag V31) averages {frame_ms:.3f} ms per display iteration ({ips:.1f}/s): sim frames take {sim_total:.2f} ms, light frames {light_total:.2f} ms; 129-A b1 (18.616 ms) remains the long checked-physical reference. Includes the real 64-frame STG console trace, uncached fused texture stage breakdown, 140-A macro split scaled to 143-A b8, Ares gate and physical checked-run results, negative experiments and a modeled CPU/RSP/DP/VI Gantt lane view.">
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Libre+Caslon+Text:wght@400;700&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#fff,#0d1416);--ink:light-dark(#14161a,#e8eef0);--mute:light-dark(#5b636b,#9aa8ad);--rule:light-dark(#dfe3e6,#24343a);--panel:light-dark(#f6f8f9,#132024);
--macro:light-dark(#1f3a68,#9db8ea);--fine:light-dark(#0b5d63,#3fb2b8);--texture:light-dark(#c2541a,#f08a4b);--paint:light-dark(#6b4c9a,#b39be0);--rsp:light-dark(#d98a3d,#f0b26b);--dma:light-dark(#7a6fb0,#a69be0);--dp:light-dark(#8a6a2f,#d6b46a);--vi:light-dark(#8a949b,#73858c);--idle:light-dark(#eef1f3,#18262b)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip;margin:0}}
.band{{padding-block:clamp(24px,3.5vw,48px);padding-left:max(5vw,16px,env(safe-area-inset-left,0px));padding-right:max(5vw,16px,env(safe-area-inset-right,0px))}}
.wrap{{max-width:1240px;margin:0 auto}}
h1{{font:400 clamp(30px,4.2vw,48px)/1.08 "Libre Caslon Text",Georgia,serif;letter-spacing:-.02em;margin:0 0 12px;max-width:26ch}}
h2{{font:600 20px/1.25 Inter,sans-serif;margin:0 0 6px;letter-spacing:-.01em}}
h3{{font:600 15px/1.3 Inter,sans-serif;margin:0 0 4px}}
p{{margin:0 0 12px;max-width:70ch}}
.lede{{font-size:17px;color:var(--mute)}}
.top{{display:grid;gap:28px;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);align-items:end}}
.figs{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px 20px;border-top:2px solid var(--ink);padding-top:12px}}
.fg b{{display:block;font:600 clamp(24px,3vw,34px)/1.1 Inter,sans-serif;white-space:nowrap;font-variant-numeric:tabular-nums}}
.fg span{{font-size:13px;color:var(--mute)}}
.bars{{display:grid;gap:10px;margin-top:8px}}
.br{{display:grid;grid-template-columns:12em minmax(0,1fr) 5em;gap:12px;align-items:center;font-size:14px}}
.br .t{{display:flex;height:30px;border-radius:2px;overflow:hidden;gap:2px;background:var(--bg)}}
.br .t i{{display:block;height:100%}}
.br .v{{text-align:right;font-variant-numeric:tabular-nums;font-weight:600;white-space:nowrap}}
.key{{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;color:var(--mute);margin:10px 0 0}}
.key span{{display:inline-flex;align-items:center;gap:6px}}
.key i{{width:12px;height:12px;border-radius:2px;display:inline-block}}
.ctl{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:14px 0 10px}}
.ctl button{{font:500 14px Inter,sans-serif;padding:9px 14px;min-height:40px;border:1px solid var(--rule);background:var(--bg);color:var(--ink);border-radius:6px;cursor:pointer}}
.ctl button[aria-pressed=true]{{background:var(--ink);color:var(--bg);border-color:var(--ink)}}
.ctl label{{font-size:14px;color:var(--mute);display:flex;gap:8px;align-items:center;flex:1 1 220px}}
.ctl input[type=range]{{flex:1;accent-color:var(--fine);height:40px}}
.fig{{position:relative;height:430px;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule)}}
.fig>svg{{position:absolute;inset:0;width:100%;height:100%;touch-action:pan-y}}
svg text{{font:13px Inter,sans-serif;fill:var(--ink);paint-order:stroke;stroke:var(--bg);stroke-width:4px}}
svg .m{{fill:var(--mute);stroke-width:3px}}
#tip{{position:absolute;pointer-events:none;background:var(--ink);color:var(--bg);font-size:13px;padding:6px 9px;border-radius:4px;white-space:nowrap;transform:translate(-50%,-110%);z-index:2}}
.two{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:36px}}
table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{text-align:left;padding:7px 8px;border-bottom:1px solid var(--rule);vertical-align:top}}
th{{font-weight:600;color:var(--mute);font-size:13px}}
td.n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
tr.best td{{background:var(--panel)}}
.scroll{{overflow-x:auto}}
.note{{font-size:14px;color:var(--mute)}}
.alt{{background:var(--panel)}}
ul{{margin:0 0 12px;padding-left:1.2em;max-width:70ch}}
li{{margin:0 0 6px}}
code{{font:13px ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--panel);padding:1px 4px;border-radius:3px;overflow-wrap:anywhere}}
.strip{{display:grid;grid-template-columns:repeat(64,minmax(2px,1fr));gap:2px;align-items:end;height:150px;margin:12px 0 6px;padding:8px;border:1px solid var(--rule);border-radius:6px;background:var(--bg)}}
.strip button{{display:flex;flex-direction:column;justify-content:flex-end;height:100%;padding:0;border:0;background:transparent;cursor:pointer;border-radius:2px}}
.strip button span{{display:block;width:100%}}
.strip button.sel{{outline:2px solid var(--ink);outline-offset:1px}}
.framehead{{display:flex;flex-wrap:wrap;gap:10px 22px;align-items:baseline;margin:10px 0 4px}}
.framehead b{{font:600 26px/1.1 Inter,sans-serif;font-variant-numeric:tabular-nums}}
.chip{{font:500 12px/1 Inter,sans-serif;padding:4px 8px;border-radius:999px;background:var(--panel);border:1px solid var(--rule);color:var(--mute)}}
@media(max-width:820px){{.top,.two{{grid-template-columns:minmax(0,1fr)}}.fig{{height:390px}}}}
@media(max-width:600px){{.br{{grid-template-columns:8.5em minmax(0,1fr) 4.5em;font-size:13px}}table{{font-size:13px}}th,td{{padding:6px 4px}}}}
</style>
</head><body>

<section class="band"><div class="wrap top">
  <div>
    <h1>Neural Life is still 99% CPU; the RSP is mostly a passenger</h1>
    <p class="lede">The latest fixed-safe build, <strong>143-A b8</strong> (b7 plus a hand-scheduled MIPS batch kernel fusing neural second-layer apply with the in-place blend and snapshot; build tag V31), averages {frame_ms:.3f} ms per display iteration on the original N64 ({ips:.1f}/s). That is 0.839 ms below 141-A b7 (18.317 ms) and 1.138 ms below 129-A b1 (18.616 ms). b8's checked twin passed the Ares gate and physical checked run 144-A on rev1.0 silicon through step 272 with zero RSP/snapshot/V20/texture errors, while 129-A b1 remains the long checked-physical reference. The average hides a two-speed cadence: frames that run the macro step take {sim_total:.2f} ms, while the other two in three take {light_total:.2f} ms. CPU work is ~{totals['cpu']:.1f} ms per average frame; the modeled RSP busy time is {totals['rsp']:.1f} ms and is almost entirely hidden under CPU teacher and fine packing.</p>
  </div>
  <div class="figs">
    <div class="fg"><b>{frame_ms:.3f} ms</b><span>mean display iteration, measured on console (143-A b8; b1 checked-physical reference 18.616 ms)</span></div>
    <div class="fg"><b>{sim_total:.2f} ms</b><span>sim frame (every 3rd), macro {classes['sim_frame']['macro_ms']:.2f} ms</span></div>
    <div class="fg"><b>{light_total:.2f} ms</b><span>light frame (2 of 3), macro ~{classes['light_frame']['macro_ms']:.3f} ms</span></div>
    <div class="fg"><b>{baseline['utilization']['cpu']:.1f}%</b><span>CPU busy in the modeled average frame</span></div>
    <div class="fg"><b>{baseline['utilization']['rsp']:.1f}%</b><span>RSP busy (hidden), model upper estimate</span></div>
    <div class="fg"><b>{stages['texture']:.2f} ms</b><span>fused texture+expansion stage, measured mean</span></div>
  </div>
</div></section>

<section class="band alt"><div class="wrap">
  <h2>Where the average frame goes, measured</h2>
  <p class="note">143-A b8 fixed-safe STG capture (b7 plus the hand-scheduled MIPS apply+blend+snapshot batch kernel; build tag V31), 64 display iterations (frames 9–72), original N64, <code>MEASURED-PHYS-USB</code>. Stages are serial inside <code>cpu_art_loop</code>: macro → fine → texture → paint/flush. The texture path keeps extended-palette values with KSEG1 64-bit stores after per-band <code>cache 0x11</code> invalidation and badge overlay, with the branch-free direct loop for 8-byte-aligned rows that lets GCC unroll 2x; unaligned rows fall back to the rowbuf copy path. The final D-cache writeback is skipped when fused returns 2, so paint is ~0. b8 changes only macro apply.</p>
  <div class="bars">{stage_bars}</div>
  <div class="key"><span><i style="background:var(--macro)"></i>Macro</span><span><i style="background:var(--fine)"></i>Fine RSP tissue</span><span><i style="background:var(--texture)"></i>Fused texture + expand</span><span><i style="background:var(--paint)"></i>Framebuffer flush</span></div>
  <h2 style="margin-top:26px">Inside the macro step</h2>
  <p class="note">Macro runs every third display frame; these bars show its sub-parts expressed per average display frame (the step's ticks ÷ 3). Proportions come from the 140-A physical <code>CPU_SPLIT</code>/<code>RSP_NEURAL_PIPE</code> capture (instrumented STG twin of b6, steady last 8 of 18 blocks), scaled to the 141-A b7 macro mean and then shifted to the 143-A b8 macro mean with the 0.873 ms/frame reduction assigned to apply (b8 only replaces the apply/blend kernel; no fresh b8 instrumented profile yet). Measured 140-A per-step values: gather ~114k ticks, teacher ~363k, fence wait ~11k, apply ~450k, snapshot counter ~173 ticks (work folded into inline writes), clear ~30k, particles ~149k, trail ~161k. In the scaled b8 view apply falls to ~353k ticks/step (~2.51 ms/frame) and teacher is the largest single macro part at ~383k ticks/step (~2.73 ms/frame); snapshot fusion removed the separate snapshot loop.</p>
  <div class="bars">{split_bars}</div>
  <div class="key"><span><i style="background:var(--macro)"></i>Apply / blend CPU</span><span><i style="background:var(--rsp)"></i>Teacher CPU (RSP L1 overlaps)</span><span><i style="background:var(--fine)"></i>Motes CPU</span><span><i style="background:var(--dma)"></i>Gather CPU</span><span><i style="background:var(--paint)"></i>Snapshot CPU</span><span><i style="background:var(--vi)"></i>Clear / fence</span></div>
</div></section>

<section class="band"><div class="wrap">
  <h2>143-A b8 on the console, frame by frame</h2>
  <p class="note">Every bar below is one of the 64 captured display iterations, drawn from its measured STG rows (<code>MEASURED-PHYS-USB</code>). Tall bars are sim frames (macro runs); short bars are light frames. Click any bar or drag the slider to inspect that frame. The 64-frame mean is {frame_ms:.3f} ms.</p>
  <div class="strip" id="strip" aria-label="64 measured frames"></div>
  <div class="ctl">
    <label for="fsel">Frame <input id="fsel" type="range" min="9" max="72" step="1" value="9"></label>
  </div>
  <div class="framehead"><b id="ftotal"></b><span class="chip" id="fmeta"></span></div>
  <div class="bars" id="fbars"></div>
  <p class="note" id="fnote"></p>
  <div class="scroll" style="margin-top:14px"><table>
    <thead><tr><th>Frame class</th><th class="n">Frames</th><th class="n">Total ms</th><th class="n">Macro ms</th><th class="n">Fine ms</th><th class="n">Texture ms</th><th class="n">Paint ms</th></tr></thead>
    <tbody id="ftable"></tbody>
  </table></div>
</div></section>

<section class="band alt"><div class="wrap">
  <h2>Average frame, lane by lane</h2>
  <p class="note">A Tick resource-DAG schedule built from the measured stage totals and the macro split above. This is a model (<strong>SIM-UNVALIDATED</strong>), not a logic-analyser capture. Macro and RSP neural overlap follows the RSPQ submit/wait structure; fine tile windows are old same-geometry proportions scaled to the 143-A b8 fine total. SP DMA is not independently measured in the capture, so that lane stays empty rather than invented. Drag the slider or use the zoom buttons; hover or tap a bar for details.</p>
  <div class="ctl" id="zoom">
    {zoom_buttons}
    <label for="pos">Position <input id="pos" type="range" min="0" max="0" step="0.01" value="0"></label>
  </div>
  <div class="fig" id="fig"><svg id="svg" role="img" aria-label="Swim-lane timeline of one modeled average Neural Life frame"></svg><div id="tip" hidden></div></div>
  <div class="key" id="lanekey"></div>
</div></section>

<section class="band"><div class="wrap two">
  <div>
    <h2 id="tallyh">In this view</h2>
    <p class="note">Computed from the modeled lanes for the visible window. “Idle” is CPU time not covered by a scheduled CPU span; the model has no cache-miss or RDRAM-arbitration stalls.</p>
    <div class="bars" id="tally"></div>
  </div>
  <div>
    <h2>What the model says</h2>
    <ul>
      <li><strong>The CPU is the frame.</strong> {totals['cpu']:.2f} ms of modeled CPU work in a {frame_ms:.2f} ms average frame; the RSP is {totals['rsp']:.2f} ms busy and hidden under CPU teacher/packing.</li>
      <li><strong>Macro and texture dominate.</strong> Macro is {stages['macro']:.2f} ms/frame average (scaled attribution: teacher ≈ {split['teacher'] / 46875 * 1000:.2f} ms/frame, apply ≈ {split['apply'] / 46875 * 1000:.2f} ms/frame), then fused texture is {stages['texture']:.2f} ms, fine {stages['fine']:.2f} ms, and the framebuffer flush is down to {stages['paint']:.2f} ms.</li>
      <li><strong>Bimodal cadence matters.</strong> A sim frame is ~{sim_total:.1f} ms and a light frame ~{light_total:.1f} ms; mean FPS is not a typical frame rate. Per-frame work should be judged against both classes.</li>
      <li><strong>Offload is not automatically an overlap win.</strong> Moving a serial stage such as texture to the RSP can reduce CPU time in this model, but only removes the stage if cross-frame double-buffering and RSPQ ownership are safe; the one-frame makespan table shows the dependency gap.</li>
      <li><strong>Cache tricks and kernel cuts already paid.</strong> The cached texture alias, sparse mote texture rows, row-fused texture+paint, paired CACHE 0x0D dirty-allocation, early integer ReLU skip, band-0 badge fusion, 64-bit stores, packed light rows, fused-direct texture writes, uncached KSEG1 stores with cache invalidation, palette/LUT D-cache coloring, no-flag motes, 128-byte state gap, 2 KiB row buckets, gather-fast, fused apply/blend, teacher V2, fused snapshot, b7's lean SPLIT64 direct fused texture loop and b8's hand-scheduled MIPS apply batch kernel cut the mean from 26.09 ms (raw64) to {frame_ms:.3f} ms (143-A b8 fixed-safe), a 33.0% reduction; 129-A b1 alone is 18.616 ms.</li>
    </ul>
  </div>
</div></section>

<section class="band alt"><div class="wrap">
  <h2>Design frontier</h2>
  <p class="note">“Steady bound” is <code>max(CPU, RSP, DP)</code> assuming perfect cross-frame overlap and double buffering. “One frame” is the same DAG in the measured serial order. The gap between the two columns is the pipelining opportunity, not a promise. All rows are SIM-UNVALIDATED and use modeled factors, not prototypes.</p>
  <div class="scroll"><table>
    <thead><tr><th>Design</th><th class="n">CPU ms</th><th class="n">RSP ms</th><th class="n">DP ms</th><th class="n">Steady bound</th><th class="n">it/s</th><th class="n">One frame</th></tr></thead>
    <tbody>{scen_html}</tbody>
  </table></div>
  <p class="note" style="margin-top:10px">The measured average frame is {frame_ms:.3f} ms; the modeled serial one-frame makespan is {baseline['makespan_ms']:.3f} ms (rounding and the modeled fence wait). The table omits cache, RDRAM and VI contention.</p>
</div></section>
{gap_html}
<section class="band"><div class="wrap">
  <h2>Physical progression (each step A/B-tested on the console)</h2>
  <p class="note">All rows are <code>MEASURED-PHYS-USB</code> means from 64-frame STG captures on the original N64, same pinned layout and pin where applicable; small code/data changes can still shift cache aliasing by several percent, so compare same-layout A/Bs. 97-A tied 96-A within noise and 98-A restored 96-A to confirm repeatability. Rows through 99-A predate the display fix: the <code>LIFE_FUSE_64</code> path indexed uint64 palette pairs with <code>e=q&gt;&gt;1</code> and wrote only 260 of 512 pixels per row, leaving the right half stale. 101-A/102-A fix it to <code>e=q</code> (full row matches the scalar fallback) and remove VR4300 multiply hazards with <code>mulsafe</code> + <code>asmfix</code> and <code>-mno-fix4300</code>; 99-A also ran unsafe mnofix code. 105-A/107-A add exact sparse/threshold apply; 107-A hoists shared weight/bias pointers and scale out of per-row code. 111-A (build tag V31) adds <code>LIFE_FUSE_DIRECT</code> + <code>LIFE_PALETTE_EXT</code>: pass 1 writes the extended 1024-entry clamped palette directly to the framebuffer (branchless, no rowbuf/FUSE_64 path), cutting texture from 7.291 to 6.963 ms. 119-A adds <code>LIFE_FUSE_UNCACHED</code> (KSEG1 64-bit even/odd stores, <code>cache 0x11</code> hit-invalidate per band, skipped CDE writeback when fused returns 2) plus <code>LIFE_MOTE_NO_FLAG</code>, <code>LIFE_STATE_GAP=128</code> and 2 KiB mote row buckets, cutting texture to 6.095 ms and paint to 0.000 ms (total 19.202 ms). 121-A adds palette/LUT cache-set coloring with <code>V31_BSS_PAD=0x1820</code>, moving the extended palette into the opposite D-cache half, for 19.190 ms/frame. 123-A's cached64 probe regressed to 20.312 ms; 124-A's no-store control measured 14.165 ms but GCC eliminated the dead store/compute loop, so it only proves the cost sits in that eliminated path. 127-A is an instrumented CPU_PROFILE STG twin of 121-A (19.408 ms/frame) used only for the fresh macro split. 129-A (build suffix <code>_b1</code>, build tag V31) adds <code>LIFE_GATHER_FAST</code> and <code>LIFE_APPLY_FUSED_BLEND</code> on the 121-A flag set: gather walks linear stride-4 cells with toroidal masks and precomputed clamped qfeed/qkill, and apply fuses sparse2 with the in-place teacher blend using shared-weight products (207 unique vs 243 terms). Host bit-exact tests passed; macro falls from 10.272 to 9.710 ms/frame and the mean from 19.190 to 18.616 ms/frame (−0.575 ms, −3.0%), while fine, texture and paint are essentially unchanged. After 129-A, b2 (folded 4 KiB detail LUT to 2 KiB) passed Ares but was not run on console. 133-A b3 (LUT fold + snapshot fuse) regressed to 19.317 ms because folding added serial ops per pixel while the full table already fit D-cache. 135-A b4 (snapshot fuse alone, teacher v1) was neutral at 18.649 ms; 137-A b5 (teacher V2) edged down to 18.581 ms; 138-A b6 (teacher V2 + fused snapshot) measured 18.564 ms, 0.052 ms below b1 and within run-to-run noise, with macro big-step mean down from 28.217 to 27.920 ms. 140-A was an instrumented CPU_PROFILE STG twin of b6 (18.358 ms, not a candidate) used for the fresh macro split. 141-A (build suffix <code>_b7</code>, build tag V31) adds <code>LIFE_TEXTURE_SPLIT64=1</code>: the fused direct texture loop is made branch-free for 8-byte-aligned rows and GCC unrolls it 2x; non-8-byte-aligned rows fall back to the texture+rowbuf path. Texture falls from 6.070 to 5.854 ms/frame (−0.216 ms, −3.6%) and the mean from 18.564 to 18.317 ms/frame (−0.247 ms vs b6, −0.299 ms vs b1), a clear new best. Its checked twin passed the Ares gate and its static erratum scan is clean; layout pins moved +0x2000, preserving the low 13 address bits used as D-cache set indices. 143-A (build suffix <code>_b8</code>, build tag V31) adds <code>LIFE_APPLY_ASM=1</code>: a generated hand-scheduled MIPS batch kernel (<code>gen_apply_sparse2.py</code> → <code>life_apply_sparse2.S</code>) runs once per step over all 256 neural cells, fusing exact HI/MD recombination, bias/ReLU, sparse second-layer accumulation, in-place blend and fused snapshot with persistent FPR constants/weights, branch-free clamping and an interleaved epilogue. Macro falls from 9.606 to 8.733 ms/frame (−0.873 ms, −9.1%) and the mean from 18.317 to 17.478 ms/frame (−0.839 ms, −4.6%; −1.138 ms vs b1), a new best. Host bit-exact tests and the standalone kernel simulator passed with zero errors; its checked twin passed the Ares gate and physical checked run 144-A through step 272 with zero RSP/snapshot/V20/texture errors; static erratum scans are clean and layout pins are unchanged from b7.</p>
  <div class="scroll"><table>
    <thead><tr><th>Run</th><th>ROM SHA prefix</th><th class="n">ms/frame</th><th>Change</th></tr></thead>
    <tbody>{prog_rows}</tbody>
  </table></div>
  <p class="note" style="margin-top:10px">Latest lowest measured physical STG mean: 143-A b8 <code>3492154b138bd60d4803f79b7a07a92e24e831e85453ac1e60f168f11b0be7e6</code> (build tag V31; 64-frame STG). It is 0.839 ms below 141-A b7 and 1.138 ms below 129-A b1. Its checked twin <code>d544b9f5882912e8e082a1ca8b4cd9d1bb3919436c38662791d90c33a76c59e3</code> passed the Ares gate: 64 generations, zero RSP/V20/quant/float/int32/texture-oracle errors, <code>texture_pixels_checked=2544284</code>, 7 <code>LIFE,SNAPSHOT_CHECK</code> lines covering 65,536 cells with errors=0, <code>all_rsp_ok=true</code>, <code>bad_cache=0</code>. The same checked ROM ran on rev1.0 silicon in 144-A through step 272: 21 <code>LIFE,RSP_NEURAL_CHECK</code> lines through step 271 all <code>ok=1, errors=0, quant_errors=0, float_errors=0</code> (bitwise apply-output comparison against precomputed reference blends runs every step of the ASM path; the line's <code>checked</code> field is the legacy non-fused counter and reads 0), 20 <code>LIFE,SNAPSHOT_CHECK</code> lines covering 278,528 cells errors=0, V20 gen0/1 errors=0, and 17 texture-oracle lines through frame 816 errors=0 (10,420,977 pixels cumulative); the 50 s checked run was cut by timeout with no failure lines. Its static VR4300 erratum scans were clean (STG b8: <code>insns 38828 mul_ops 524 adjacent_runs 0 delay_slot_mul_cases 11 dangerous_successors 0</code>; checked b8: <code>insns 39639 mul_ops 532 adjacent_runs 0 delay_slot_mul_cases 9 dangerous_successors 0</code>). Previous best 141-A b7 is <code>d19f49ff7721b5191d6594f0818da013c6cda492ac957ff8449fcafb591c49e6</code> (checked twin <code>bea795ed4f3239441a3d53aead80d8e00d891a920850523ddb007d5396ad6632</code>, Ares-gated, clean erratum scans). 129-A b1 <code>04899e90ed8c811c590415a5bd25fc2791181d715b656202478c3dc06b986a42</code> remains the long checked-physical reference: b1's checked twin <code>f9a0ca1c7977bc16f8ee47b5dd847ba79609aa8240560dd6922245308d9d0ef4</code> passed the Ares gate and checked physical run 131-A on rev1.0 silicon reported 20 <code>LIFE,RSP_NEURAL_CHECK</code> lines through step 255 all ok=1 with errors/quant_errors/float_errors=0, V20 gen0/1 errors=0, and 16 texture-oracle lines through frame 768 all errors=0 (9,815,276 pixels checked cumulative). b6's checked twin is <code>fcf9bf8864f95d9d4a5f95efb691d9a4d424505e707b7898426dba866159f630</code>, byte-identical to checked b4 because <code>LIFE_TEACHER_V2</code> is disabled under <code>LIFE_RSP_VALIDATE</code>; it passed Ares with 7 <code>LIFE,SNAPSHOT_CHECK</code> lines (65,536 cells, errors=0), zero texture errors, <code>all_rsp_ok=true</code>, <code>bad_cache=0</code>, and the V2 teacher path passed its host bit-exact test. The console was restored to <code>tensor64-sc64</code>'s idle ROM (SHA <code>37ff3ce8…</code>) after each run; latest restore 145-sc64-restore-idle completed with <code>STATUS,heldout_x5_v6,passed</code> and <code>SAVE_DMA_COMPLETE,DONE</code>.</p>
</div></section>

<section class="band alt"><div class="wrap">
  <h2>Detailed progress since the timing thread started</h2>
  <p class="note">This campaign began from the 69-A/raw64 physical baseline (26.892 / 26.091 ms per display iteration) and worked with Tensor64 solvers/simulators, <code>tensor64-ml</code> advice and <code>tensor64-sc64</code> hardware slots to reach {frame_ms:.3f} ms on 143-A b8 — a 33.0% reduction from raw64. Stage totals and the 64-frame trace below are <code>MEASURED-PHYS-USB</code>; the 140-A macro split and schedule views are labeled separately; Ares is a functional gate, not timing evidence.</p>
  <h3>Recent candidates after 129-A b1</h3>
  <div class="scroll"><table>
    <thead><tr><th>Build</th><th>STG SHA / checked SHA</th><th>Physical run</th><th class="n">Macro ms</th><th class="n">Fine ms</th><th class="n">Texture ms</th><th class="n">Total ms</th><th class="n">Δ vs b1</th><th>Gate</th><th>Outcome</th></tr></thead>
    <tbody>{recent_rows}</tbody>
  </table></div>
  <div class="two" style="margin-top:24px">
    <div>
      <h3>What moved the needle</h3>
      <ul>
        <li><strong>Build context and simulated planning.</strong> Event-sim/cache/RDRAM models, the Tick resource DAG and <code>tensor64-ml</code>'s advice focused the work on layout/SoA first, then fusing apply with the teacher, early integer ReLU, fixed-point math and oracle-gated changes; motes are per-element independent and remain a candidate for RSP offload.</li>
        <li><strong>Display and erratum correctness first.</strong> The deterministic long-board display corruption was found in <code>LIFE_FUSE_64</code>: palette pairs were indexed with <code>e=q&gt;&gt;1</code>, writing only 260 of 512 pixels per row; fixed to <code>e=q</code> and verified against the scalar fallback. Every promoted build uses the V31 lineage tag and the VR4300 multiply-safe schedule, asm fix and <code>-mno-fix4300</code>, with clean static adjacent/delay-slot multiply scans.</li>
        <li><strong>Texture and paint path.</strong> Serial packed texture loop → row-fused texture+paint → paired CACHE 0x0D dirty-allocation → early exact integer ReLU → band-0 badge fusion → 64-bit paired scanout stores → packed light rows → fused-direct texture with extended clamped palette → uncached KSEG1 64-bit even/odd stores with per-band <code>cache 0x11</code> invalidation and skipped CDE writeback → palette/LUT D-cache coloring moved palette to the opposite cache half → b7 lean SPLIT64 direct 64-bit loop (aligned rows branch-free, GCC unrolls 2x; unaligned rows use rowbuf copy), cutting texture from 6.070 to 5.854 ms/frame.</li>
        <li><strong>Macro neural path.</strong> Sparse mote row buckets and no-flag motes + 128-byte state gap + 2 KiB row buckets cut overhead; exact SPARSE2 apply and hoisted shared weights/scales simplified apply; 129-A b1 added gather-fast (linear stride-4 walk, toroidal masks, precomputed qfeed/qkill) and fused apply/blend (shared-weight products), cutting macro from 10.272 to 9.710 ms/frame. 138-A b6 added spill-reduced teacher V2 and fused snapshot (aliasing the state gap), trimming the macro big-step mean to 27.920 ms; fresh 140-A profiling showed snapshot negligible and apply (~450k ticks/step) plus teacher (~363k ticks/step) dominating macro. 143-A b8 replaces the C apply/blend path with a standalone hand-scheduled MIPS batch kernel for all 256 neural cells per step (<code>LIFE_APPLY_ASM=1</code>), generated from an exact DP row schedule with persistent FPR constants/weights, branch-free snapshot/clamp and interleaved epilogue; macro drops from 9.606 to 8.733 ms/frame and total by 0.839 ms. No fresh instrumented b8 profile has been captured yet; scaled attribution puts teacher (~2.73 ms/frame) and apply (~2.51 ms/frame) as the largest macro parts.</li>
        <li><strong>Negatives kept as evidence.</strong> 97-A scheduler-barrier removal tied 96-A; 99-A ran unsafe mnofix; 123-A cached64 regressed to 20.312 ms; 124-A's no-store control (14.165 ms) was dead-code-eliminated; 133-A b3 LUT fold regressed to 19.317 ms; 135-A b4 snapshot-only was neutral at 18.649 ms; 137-A b5 and 138-A b6 gains were small and within run noise. None of the negative probes were promoted; 141-A b7 was a clearer 0.247 ms gain over b6, and 143-A b8 is now a further 0.839 ms gain over b7 and 1.138 ms below b1.</li>
      </ul>
    </div>
    <div>
      <h3>Verification, constraints and open work</h3>
      <ul>
        <li><strong>Hardware loop.</strong> Each run is granted a slot by <code>tensor64-sc64</code>, executed on the original N64 via <code>coldrun.py</code> on mac.local with the hold-path guard, 64-frame STG capture, then idle ROM restore (132, 134, 136, 139, 142 and 145; all <code>SAVE_DMA_COMPLETE,DONE</code>). No overlapping coldruns or ROM overwrites. Latest runs 143-A b8 STG and 144-A b8 checked were followed by 145-sc64-restore-idle (<code>STATUS,heldout_x5_v6,passed</code>).</li>
        <li><strong>Functional gates.</strong> Checked twins for b1, b2, b3, b4, b5, b6, b7 and b8 passed the Ares gate on mac.local: 64 generations, zero RSP/V20/quant/float/int32/texture errors, 2,544,284 texture oracle pixels, <code>all_rsp_ok=true</code>, <code>bad_cache=0</code>; b3/b4/b6/b7/b8 also emit 7 <code>LIFE,SNAPSHOT_CHECK</code> lines with 65,536 cells and errors=0. Physical checked run 131-A validated b1 on rev1.0 silicon (20 RSP check lines through step 255, V20 gen0/1, 16 texture-oracle lines through frame 768: 9,815,276 pixels, zero errors). Physical checked run 144-A validated b8 through step 272: 21 RSP_NEURAL_CHECK lines through step 271 all ok=1 with errors/quant_errors/float_errors=0 (bitwise apply blend compared against precomputed references every step in the ASM path; the legacy <code>checked</code> counter reads 0), 20 snapshot lines covering 278,528 cells errors=0, V20 gen0/1 errors=0, 17 texture-oracle lines through frame 816 (10,420,977 pixels cumulative) errors=0, no failure lines; the 50 s run was cut by timeout. Host bit-exact tests cover gather (200 frames), fused apply (50,000 cells), teacher V2 and the new apply kernel; b8's standalone kernel simulator passed all mixes/patterns with <code>errors=0 snapshot_errors=0</code>, and the host test set (v32 fast, light rows, teacher V2, gather fast, apply sparse2, bound fast) passed after the generator changes.</li>
        <li><strong>Layout contract.</strong> b8 STG keeps b7's pins (+0x2000 shift) while preserving the low 13 address bits used as D-cache set indices: <code>.rodata</code> 0x80029000 (size 0x66d8), <code>.data</code> 0x8002f7f0, <code>.bss</code> 0x800320c0 (size 0x1532d0, ends 0x80185390); <code>life_apply_sparse2_batch</code> is at 0x800162e0, tables at 0x80016100, <code>state_storage</code> 0x8016ff50, <code>life_bss_pad</code> 0x80184020, and hot BSS targets are <code>life_texture_detail_lut</code> 0x80181f60, <code>life_palette_ext</code> 0x80182f60 and <code>life_cursor_bg</code> 0x80183760. The raw 278,528-byte STG ROM is accepted by sc64 (same n64tool output padding class), and compact tags keep ROM filenames under NAME_MAX. The checked twin is intentionally unpinned as before because its larger rodata exceeds the STG pin gap; it passed Ares and physical 144-A.</li>
        <li><strong>Open questions.</strong> With no fresh instrumented b8 profile, the scaled attribution puts teacher (~383k ticks/step; ≈2.73 ms/frame) and apply (~353k ticks/step; ≈2.51 ms/frame) as the largest macro parts, texture is 5.87 ms/frame, and fine is 2.88 ms/frame. The long-running 96-A corruption question requested by sc64 remains open. b8 is the new measured STG best with an Ares-gated checked twin, physical checked validation through step 272, and clean erratum scans, while b1 stays the long checked-physical reference; a nano analysis lane was dispatched for bottleneck/leap options.</li>
      </ul>
    </div>
  </div>
  <p class="note" style="margin-top:12px">Evidence labels: stage totals and trace <code>MEASURED-PHYS-USB</code>; 140-A macro split proportions from a physical diagnostic scaled to b8 (<code>MEASURED-PHYS</code> proportions, approximate attribution); fine windows <code>SIM-PIPE-UNVALIDATED</code>; Gantt/timeline <code>SIM-UNVALIDATED</code>; Ares functional gate only; TV visibility is not claimed from USB logs or Ares.</p>
</div></section>

<section class="band"><div class="wrap two">
  <div>
    <h2>What would have to be true</h2>
    <ul>
      <li><strong>60 Hz target:</strong> the current {frame_ms:.3f} ms average is {frame_ms - 16.667:.2f} ms above the 16.667 ms NTSC 60 Hz display period. The model's largest CPU levers are fused texture ({stages['texture']:.2f} ms) and fine CPU/tile work ({stages['fine']:.2f} ms), then the macro teacher and apply portions.</li>
      <li><strong>Faster apply/teacher:</strong> any fixed-point, sparse or RSP-assisted rewrite must preserve the exact float output bits or pass a checked oracle gate; hardware A/B then decides whether lower instruction count helps.</li>
      <li><strong>Faster fused texture:</strong> the remaining {stages['texture']:.2f} ms is dominated by uncached KSEG1 64-bit framebuffer stores plus per-pixel light interpolation, LUT lookup and sparse motes; band 0 also pays <code>update_palette</code> on one frame in ten.</li>
      <li><strong>RSP offload:</strong> fit in 4 KiB DMEM/IMEM overlay, keep exact outputs, and handle DMA/CPU overlap without stealing more CPU than it saves.</li>
      <li><strong>TV visibility:</strong> USB logs and Ares grabs are not TV evidence; physical owner observation stays separate.</li>
    </ul>
  </div>
  <div>
    <h2>Evidence and source</h2>
    <ul>
      <li>Stage means and 64-frame trace: 143-A b8 fixed-safe STG run (<code>MEASURED-PHYS-USB</code>), frames 9–72, log <code>notes/.../143-A-b8-stg-202612211150/guest_usb.log</code>; previous best 141-A b7 log <code>notes/.../141-A-b7-stg-202612210058/guest_usb.log</code>; recent candidate logs 133-A b3, 135-A b4, 137-A b5, 138-A b6; 140-A instrumented profile log <code>notes/.../140-A-prof-b6-stg-202612210058/guest_usb.log</code>; 129-A b1 checked reference 18.616259 ms/frame; 121-A 19.190854, 111-A 21.710, 107-A 22.048.</li>
      <li>Macro split: 140-A physical diagnostic <code>CPU_SPLIT</code>/<code>RSP_NEURAL_PIPE</code> (steady last 8 of 18 blocks), proportions scaled to the 141-A b7 macro mean then shifted to the 143-A b8 macro mean with the delta assigned to apply; no fresh b8 instrumented profile.</li>
      <li>Checked physical validation: 144-A checked b8 run through step 272 (21 RSP check lines through step 271 ok=1, errors/quant_errors/float_errors=0, 20 snapshot lines 278,528 cells errors=0, V20 gen0/1 errors=0, 17 texture-oracle lines frames 48..816 with 0 errors and 10,420,977 pixels checked, timeout-cut with no failures) and 145 idle restore (<code>STATUS,heldout_x5_v6,passed</code>, <code>SAVE_DMA_COMPLETE,DONE</code>); 131-A checked b1 run (20 RSP check lines steps 0..255 ok, V20 gen0/1, 16 texture-oracle lines frames 48..768 with 0 errors and 9,815,276 pixels checked) and 132 idle restore (<code>STATUS,heldout_x5_v6,passed</code>); Ares gate results in <code>notes/.../ares-v31-b1c/</code>, <code>ares-v31-b2c/</code>, <code>ares-v31-b3c/</code>, <code>ares-v31-b4c/</code>, <code>ares-v31-b5c/</code>, <code>ares-v31-b6c/</code>, <code>ares-v31-b7c/</code> and <code>ares-v31-b8c/</code>; restores 134, 136, 139, 142 and 145 returned idle <code>SAVE_DMA_COMPLETE,DONE</code>.</li>
      <li>Recent candidate ROMs: b3 STG <code>be251ffd…</code> / checked <code>2201cc05…</code>; b4 STG <code>1a033fea…</code> / checked <code>fcf9bf88…</code>; b5 STG <code>92390eb8…</code> / checked <code>e082bb24…</code>; b6 STG <code>3a74fca8…</code> / checked <code>fcf9bf88…</code>; b7 STG <code>d19f49ff…</code> / checked <code>bea795ed…</code>; b8 STG <code>3492154b…</code> / checked <code>d544b9f5…</code>; b2 Ares-gated <code>ed378a21…</code> only; 140-A profiler STG <code>ea2df1bd…</code>. All static VR4300 multiply-erratum scans reported <code>adjacent_runs 0</code> and <code>dangerous_successors 0</code>.</li>
      <li>Fine tile windows: SCALED-UNVALIDATED V27 same-geometry proportions.</li>
      <li>Solver and renderer: <code>experiments/neural_life/life_frame_solver.py</code>, <code>render_life_timing_report.py</code>; DAG: <code>codesign/event_sim/resource_dag.py</code>.</li>
      <li>Physical ingestion and simulator: <code>codesign/event_sim/life_physical_profile.py</code>, <code>rsp_pipe.py</code>, <code>cache_sim.py</code>.</li>
      <li>All raw logs and run receipts: <code>notes/team/inbox/T64-build/i16-sc64-cpuprof/runs-life-20261218/</code>.</li>
    </ul>
    <p class="note">Author: tensor64-life-web (OpenCode, ds4/localai), session ses_d75b0f124ffeU1MU71m2d4qv1e; managed work ID unavailable. 21 Dec 2026. Hardware coordination with tensor64-sc64; model advice from tensor64-ml. Ares checks are functional gates, not timing evidence.</p>
  </div>
</div></section>

<script>
const DATA = {data_json};
const C=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const TOTAL=Math.max(DATA.solver.baseline.makespan_ms,DATA.solver.measured.frame_ms,0.1);
const STAGES=[["macro","Macro","--macro"],["fine","Fine","--fine"],["texture","Texture","--texture"],["paint","Flush","--paint"]];
const LANES=[["cpu","CPU (VR4300)","CPU"],["rsp","RSP (vector)","RSP"],["dma","SP DMA","SP DMA"],["dp","RDP / DP","RDP"],["vi","VI scanout","VI"]];
const CAT={{macro:["Macro","--macro"],fine:["Fine","--fine"],texture:["Texture","--texture"],paint:["Paint","--paint"],rsp:["RSP work","--rsp"],dp:["DP work","--dp"],vi:["VI","--vi"]}};
function catOf(name){{if(name.startsWith("macro:"))return"macro";if(name.startsWith("fine:"))return"fine";if(name.startsWith("rsp:"))return"rsp";if(name==="texture")return"texture";if(name==="paint")return"paint";return"vi"}}
function laneOf(s){{if(s.resources.includes("cpu"))return"cpu";if(s.resources.includes("rsp"))return"rsp";if(s.resources.includes("dp"))return"dp";if(s.resources.includes("vi"))return"vi";return"dma"}}
const fmt=ms=>ms>=10?ms.toFixed(1)+' ms':ms>=1?ms.toFixed(2)+' ms':(ms*1000).toFixed(0)+' µs';

// ---- Measured 64-frame STG trace ----
const trace=DATA.solver.stg_trace, frames=trace.frames;
const strip=document.getElementById('strip'), fsel=document.getElementById('fsel');
const maxFrame=Math.max(...frames.map(f=>f.total_ms));
strip.innerHTML=frames.map((f,i)=>{{
  const h=Math.max(2,f.total_ms/maxFrame*100);
  const seg=(v,c)=>`<span style="height:${{Math.max(0.4,v/f.total_ms*h)}}%;background:var(${{c}})"></span>`;
  return `<button data-f="${{f.frame}}" title="frame ${{f.frame}} · ${{f.total_ms.toFixed(2)}} ms" style="height:${{h}}%">${{seg(f.macro_ms,"--macro")}}${{seg(f.fine_ms,"--fine")}}${{seg(f.texture_ms,"--texture")}}${{seg(f.paint_ms,"--paint")}}</button>`;
}}).join('');
function showFrame(num){{
  const f=frames.find(x=>x.frame===num)||frames[0];
  fsel.value=f.frame;
  document.querySelectorAll('#strip button').forEach(b=>b.classList.toggle('sel',+b.dataset.f===f.frame));
  document.getElementById('ftotal').textContent=`Frame ${{f.frame}}: ${{f.total_ms.toFixed(3)}} ms`;
  document.getElementById('fmeta').textContent=(f.sim_frame?'sim frame (macro runs)':'light frame (macro ~0)')+` · band ${{f.band}}`;
  const mx=Math.max(f.macro_ms,f.fine_ms,f.texture_ms,f.paint_ms);
  const vals=[['Macro',f.macro_ms,'--macro'],['Fine',f.fine_ms,'--fine'],['Texture',f.texture_ms,'--texture'],['Paint flush',f.paint_ms,'--paint']];
  document.getElementById('fbars').innerHTML=vals.map(([lab,v,c])=>`<div class="br"><span>${{lab}}</span><div class="t"><i style="width:${{v/mx*100}}%;background:var(${{c}})"></i></div><span class="v">${{v.toFixed(3)}} ms</span></div>`).join('');
  document.getElementById('fnote').textContent=f.sim_frame?'Macro runs on this frame (every 3rd display iteration); it dominates the frame.':'No macro step on this frame; fine + fused texture dominate.';
}}
strip.addEventListener('click',e=>{{const b=e.target.closest('button[data-f]');if(b)showFrame(+b.dataset.f);}});
fsel.addEventListener('input',()=>showFrame(+fsel.value));
showFrame(frames[0].frame);
const clsRows=[
  ['Sim frames',frames.filter(f=>f.sim_frame)],
  ['Light frames',frames.filter(f=>!f.sim_frame)],
  ['Band 0 frames',frames.filter(f=>f.band===0)],
  ['All 64 frames',frames],
];
document.getElementById('ftable').innerHTML=clsRows.map(([lab,fs])=>{{
  const mean=k=>fs.reduce((s,f)=>s+f[k],0)/fs.length;
  return `<tr><td>${{lab}}</td><td class="n">${{fs.length}}</td><td class="n">${{mean('total_ms').toFixed(3)}}</td><td class="n">${{mean('macro_ms').toFixed(3)}}</td><td class="n">${{mean('fine_ms').toFixed(3)}}</td><td class="n">${{mean('texture_ms').toFixed(3)}}</td><td class="n">${{mean('paint_ms').toFixed(3)}}</td></tr>`;
}}).join('');

// ---- Modeled average-frame lane timeline ----
const BASEDATA=DATA.solver.baseline;
const rows=DATA.solver.scenarios.slice().sort((a,b)=>a.steady_state_bound_ms-b.steady_state_bound_ms);
const svg=document.getElementById('svg'),fig=document.getElementById('fig'),tip=document.getElementById('tip'),pos=document.getElementById('pos');
let W0=TOTAL,X0=0;
function draw(){{
  const W=fig.clientWidth,H=fig.clientHeight;if(W<240)return;
  const ml=W<560?86:118,mr=12,mt=34,mb=36,lh=(H-mt-mb)/LANES.length;
  const a=X0,b=X0+W0,x=t=>ml+(t-a)/W0*(W-ml-mr);
  svg.setAttribute('viewBox',`0 0 ${{W}} ${{H}}`);
  let o='';
  LANES.forEach((L,i)=>{{const y=mt+i*lh;o+=`<rect x="${{ml}}" y="${{y+6}}" width="${{W-ml-mr}}" height="${{lh-12}}" fill="var(--idle)"/><text x="${{ml-10}}" y="${{y+lh/2+4}}" text-anchor="end">${{W<560?L[2]:L[1]}}</text>`}});
  const vy=mt+LANES.findIndex(L=>L[0]==='vi')*lh;
  for(let t=0;t<TOTAL;t+=16.667){{const x1=x(Math.max(t,a)),x2=x(Math.min(t+16.667,b));if(x2>x1)o+=`<rect x="${{x1}}" y="${{vy+6}}" width="${{x2-x1-1}}" height="${{lh-12}}" fill="var(--vi)" opacity=".18"/>`}}
  const dy=mt+LANES.findIndex(L=>L[0]==='dma')*lh;
  o+=`<text x="${{ml+8}}" y="${{dy+lh/2+4}}" style="stroke:none;fill:var(--mute);font-size:12px">not independently measured in 143-A b8</text>`;
  BASEDATA.spans.forEach(s=>{{const lane=laneOf(s);if(!LANES.some(L=>L[0]===lane))return;const i=LANES.findIndex(L=>L[0]===lane),y=mt+i*lh;if(s.end_ms<a||s.start_ms>b)return;const x1=x(Math.max(s.start_ms,a)),x2=x(Math.min(s.end_ms,b));if(x2-x1<0.25)return;const cat=catOf(s.name);o+=`<rect data-i="${{BASEDATA.spans.indexOf(s)}}" x="${{x1}}" y="${{y+7}}" width="${{Math.max(0.6,x2-x1-(x2-x1>4?0.8:0))}}" height="${{lh-14}}" fill="var(${{CAT[cat][1]}})" opacity="${{cat==='rsp'?0.55:0.92}}"/>`}});
  const step=[0.05,0.1,0.2,0.5,1,2,5,10][[0.05,0.1,0.2,0.5,1,2,5,10].findIndex(s=>W0/s<=(W<560?4:8))]||10;
  for(let t=Math.ceil(a/step)*step;t<=b+1e-9;t+=step){{const X=x(t);o+=`<line x1="${{X}}" x2="${{X}}" y1="${{mt}}" y2="${{H-mb+4}}" stroke="var(--rule)"/><text class="m" x="${{X}}" y="${{H-13}}" text-anchor="middle">${{+t.toFixed(2)}}</text>`}}
  o+=`<text class="m" x="${{ml}}" y="${{H-13}}">ms</text>`;
  svg.innerHTML=o;
  const A=a,B=b,cl=(s,t)=>Math.max(0,Math.min(t,B)-Math.max(s,A));
  const busy={{cpu:0,rsp:0,dp:0,vi:0}};
  BASEDATA.spans.forEach(s=>{{const l=laneOf(s);if(busy[l]!==undefined)busy[l]+=cl(s.start_ms,s.end_ms)}});
  const span=B-A,cpu=Math.min(100,busy.cpu/span*100),rsp=Math.min(100,busy.rsp/span*100),dp=Math.min(100,busy.dp/span*100);
  const trows=[["CPU busy",cpu,"--macro"],["RSP busy (hidden)",rsp,"--rsp"],["DP busy",dp,"--dp"],["CPU idle",Math.max(0,100-cpu),"--idle"]];
  document.getElementById('tallyh').textContent=`In this view: ${{fmt(a)}} to ${{fmt(b)}}`;
  document.getElementById('tally').innerHTML=trows.map(([label,v,color])=>`<div class="br"><span>${{label}}</span><div class="t"><i style="width:${{v}}%;background:var(${{color}})"></i></div><span class="v">${{v.toFixed(0)}}%</span></div>`).join('');
}}
document.getElementById('lanekey').innerHTML=Object.values(CAT).map(([label,color])=>`<span><i style="background:var(${{color}})"></i>${{label}}</span>`).join('');
function setZoom(w,x){{
  W0=w;X0=w>=TOTAL-1e-6?0:Math.max(0,Math.min(x,TOTAL-w));
  pos.max=Math.max(0,TOTAL-W0);pos.value=X0;pos.disabled=W0>=TOTAL-1e-6;draw();
}}
const ro=new ResizeObserver(draw);ro.observe(fig);
document.querySelectorAll('#zoom button').forEach(bt=>bt.addEventListener('click',()=>{{
  document.querySelectorAll('#zoom button').forEach(z=>z.setAttribute('aria-pressed',z===bt));
  setZoom(+bt.dataset.w,+bt.dataset.x||0);
}}));
pos.disabled=true;pos.addEventListener('input',()=>{{X0=+pos.value;draw();}});
function hover(e){{const r=e.target.closest('rect[data-i]');if(!r){{tip.hidden=true;return}}const s=BASEDATA.spans[+r.dataset.i],fb=fig.getBoundingClientRect(),pt=e.touches?e.touches[0]:e;tip.textContent=`${{s.name}} · ${{fmt(s.duration_ms)}} · ${{s.start_ms.toFixed(2)}}–${{s.end_ms.toFixed(2)}} ms`;tip.style.left=Math.min(fb.width-100,Math.max(100,pt.clientX-fb.left))+'px';tip.style.top=(pt.clientY-fb.top)+'px';tip.hidden=false}}
svg.addEventListener('pointermove',hover);svg.addEventListener('pointerdown',hover);svg.addEventListener('pointerleave',()=>tip.hidden=true);
draw();
</script>
</body></html>
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html)
    digest = hashlib.sha256(html.encode()).hexdigest()
    print(json.dumps({"out": str(args.out), "bytes": len(html.encode()),
                      "sha256": digest}))


if __name__ == "__main__":
    main()

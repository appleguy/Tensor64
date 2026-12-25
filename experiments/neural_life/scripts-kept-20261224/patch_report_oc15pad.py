from pathlib import Path

p = Path('/Volumes/sNVM/workspaces/Tensor64/repo/experiments/neural_life/render_life_timing_report.py')
s = p.read_text()
orig = s

def rep(old, new, n=1):
    global s
    c = s.count(old)
    if c != n:
        raise SystemExit(f'expected {n} got {c}: {old[:90]!r}')
    s = s.replace(old, new)

# 1. PROGRESSION append
rep('''    ("169-A", "b4590f70", 15.845, "oc11: oc10 + fixed full-row teacher CDE loop (removed stray addiu in inline asm; full 64 lines/row = 32 KiB/step teacher rows); new lowest STG mean (-0.173 ms vs oc10, -2.771 ms vs b1)"),
]''', '''    ("169-A", "b4590f70", 15.845, "oc11: oc10 + fixed full-row teacher CDE loop (removed stray addiu in inline asm; full 64 lines/row = 32 KiB/step teacher rows); new lowest STG mean (-0.173 ms vs oc10, -2.771 ms vs b1)"),
    ("183-A", "83f4e8", 15.799, "oc15: int32 interleaved RSP accumulator/direct-lw apply path without layout pad; not promoted (paired total vs oc11 crossed zero; fine +0.0696 ms, texture +0.0132 ms regressions from 512 B shorter .text)"),
    ("187-A", "d8fbf6a1", 15.724, "oc15pad: oc15 + 512 B post-apply .text layout pad (restores oc11 helper addresses); new lowest STG mean (-0.121 ms vs 186-A oc11 recheck, -0.075 ms vs oc15; macro -0.128 ms, fine flat, texture +0.007 ms)"),
]''')

# 2. RECENT append
rep('''\n]\n\n\n\ndef esc''', '''    ("oc15", "83f4e8 / c9879a", "183-A STG", "pass (64 gen; snapshot 65,536 cells; texture 4,903,580 px incl. +2,359,296 odd rows, 0 errors); checked physical 181-A deadline-cut through frame 3840/step 1279, 0 errors",
     "7.416", "2.827", "5.554", "15.799", "-2.817 ms vs b1",
     "int32 interleaved RSP accumulator/direct-lw apply path on oc11 WITHOUT a post-apply layout pad; not promoted. Paired 182-A oc11 recheck vs 183-A oc15: total -0.044511 ms/frame (se 0.022790, 95% CI [-0.090091,+0.001068], 22/64) with fine +0.069580 ms (CI [0.064764,0.074395], 0/64) and texture +0.013206 ms regressions; its .text was 512 B shorter, shifting every post-apply helper down by 512 B. Checked twin passed Ares and physical checked 181-A through the 180 s deadline cut with zero errors; superseded by oc15pad."),
    ("oc15pad", "d8fbf6a1 / 71f1c34e", "187-A STG", "pass (64 gen; snapshot 65,536 cells; texture 4,903,580 px incl. +2,359,296 odd rows, 0 errors); checked physical 188-A deadline-cut through frame 3840/step 1279, 0 errors",
     "7.416", "2.758", "5.550", "15.724", "-2.893 ms vs b1",
     "oc15 + 512 B generated .text pad after life_apply_sparse2_batch (restores oc11 post-apply helper addresses and .text 0x273f0). Paired 186-A oc11 recheck (15.844789 ms) vs 187-A oc15pad: total -0.121054 ms/frame (se 0.023097, 95% CI [-0.167249,-0.074860], 37/64), macro 7.544→7.416 (-0.128486, se 0.022727, CI [-0.173940,-0.083033]), fine 2.757→2.758 (+0.000078, CI crosses zero), texture 5.543→5.550 (+0.007144, CI [0.000644,0.013643]), paint +0.000210. 183-A oc15 vs 187-A oc15pad confirms the layout effect: fine -0.069923 ms (se 0.003182, CI [-0.076288,-0.063558], 64/64), texture -0.004793 (CI crosses zero), total -0.075293 (CI [-0.085024,-0.065563], 61/64). Static scans clean: STG 39091/524/0/9/0, checked 40065/535/0/9/0; Ares checked gate passed; physical checked 188-A clean through frame 3840/step 1279 (95,750,615 px errors=0, 84 RSP checks ok=1/errors=0/quant=0/float=0, 83 snapshot lines 1,310,720 cells errors=0, V20 gen0/1 errors=0, no failures; deadline cut, not complete). New verified physical best."),
]\n\n\n\ndef esc''')

# 3. Bottleneck paragraph
rep('Fresh 172-A oc11 per-step profile (scaled to the 169-A physical macro total):',
    'Fresh 189-A oc15pad per-step profile (scaled to the 187-A physical macro total):')
rep('''169-A oc11 (MEASURED-PHYS vs 166-A oc10): fixing the <code>life_cde_lines</code> inline-asm stride bug so all 64 lines of each teacher row are dirty-allocated (2048 ops/step = 32 KiB, up from oc10's 1024 ops = 16 KiB) cut macro 7.715→7.545 ms/frame (−0.170 ms, paired se 0.030), with fine 2.757→2.758 and texture 5.545→5.542, total 16.018→15.845 ms/frame (−0.1733 ms, paired se 0.0298, 47/64 frames). Earlier oc10 dirty-line CDE cut macro 8.300→7.715 (−0.585 ms);''',
    '''187-A oc15pad (MEASURED-PHYS vs 186-A oc11 recheck): the int32 interleaved RSP accumulator/direct-lw apply path plus a 512 B post-apply <code>.text</code> pad (restoring oc11 post-apply helper addresses) cut macro 7.544→7.416 ms/frame (−0.128 ms, paired se 0.023), with fine 2.757→2.758 (+0.000078 ms, CI crosses zero), texture 5.543→5.550 (+0.007144 ms, CI [0.000644,0.013643]) and total 15.845→15.724 ms/frame (−0.1211 ms, paired se 0.0231, 37/64 frames). Without the pad, oc15 measured 15.799 ms but regressed fine +0.0696 ms and texture +0.0132 ms because every post-apply helper shifted down 512 B; oc15 was not promoted. Before oc15, oc11's fixed full-row teacher CDE cut macro 7.715→7.545 ms/frame (−0.170 ms, paired se 0.030) and total 16.018→15.845 ms/frame (−0.1733 ms, 47/64 frames). Earlier oc10 dirty-line CDE cut macro 8.300→7.715 (−0.585 ms);''')
rep('Remaining big levers are apply kernel table/miss cuts, exact teacher hand-schedule',
    'Remaining big levers are apply kernel hot-weight/table/miss cuts, exact teacher hand-schedule')

# 4. Candidate lever table rows
old_row_anchor = '      <tr><td><strong>Implemented in oc11 (current best)</strong>'
lines = s.splitlines(keepends=True)
new_lines = []
replaced = False
for ln in lines:
    if ln.startswith(old_row_anchor):
        new_lines.append('''      <tr><td><strong>Implemented in oc15pad (current best)</strong> — int32 interleaved RSP accumulator/direct-lw apply path plus a 512 B generated <code>.text</code> pad after <code>life_apply_sparse2_batch</code>. The apply path keeps exact float semantics with int32 teacher/intermediate accumulators; the pad restores oc11 post-apply helper addresses and the 0x273f0 <code>.text</code> end</td><td class="n">{frame_ms:.3f} ms/frame total; macro {stages['macro']:.2f}, fine {stages['fine']:.2f}, texture {stages['texture']:.2f} ms</td><td class="n">measured −0.1211 ms/frame vs 186-A oc11 recheck (paired se 0.0231, CI [−0.1672,−0.0749], 37/64; macro −0.1285, fine +0.0001, texture +0.0071); −0.0753 ms vs unpromoted oc15</td><td>Promoted in 187-A after Ares checked gate and physical checked 188-A deadline-cut run (0 errors through frame 3840/step 1279); static scans clean: STG 39091/524/0/9/0, checked 40065/535/0/9/0; STG .text/helper addresses restored to oc11 layout.</td></tr>
      <tr><td><strong>Tested in oc15 (not promoted)</strong> — int32 interleaved accumulator/direct-lw apply path without the layout pad</td><td class="n">15.799 ms/frame total; macro 7.416, fine 2.827, texture 5.554 ms</td><td class="n">paired total −0.0445 ms vs 182-A oc11 recheck (CI crossed zero); fine +0.0696, texture +0.0132 ms</td><td>183-A; regressions traced to the 512 B shift of all post-apply helpers; fixed by the 512 B pad in oc15pad (187-A). Checked twin Ares-gated and physical checked 181-A deadline-cut clean.</td></tr>
      <tr><td><strong>Implemented in oc11 (previous best)</strong> — fixed full-row teacher CDE: removed the stray <code>addiu %0,%0,256</code> from the input-only asm operand in <code>life_cde_lines</code>, so <code>q</code> advances 256 B per 16-line iteration instead of 512 B; 4 iterations/row now emit all 64 cache 0x0d ops (2048 lines = 32 KiB/step, fully overwritten before read)</td><td class="n">15.845 ms/frame total; macro 7.545, fine 2.758, texture 5.542 ms</td><td class="n">measured −0.1733 ms/frame vs oc10 (paired se 0.0298; macro −0.1705, fine +0.0004, texture −0.0033)</td><td>Promoted in 169-A after Ares checked gate and physical checked 170-A deadline-cut run; host bit-exact tests unchanged (cache-op only); static scans clean (STG 39210/524/0/9/0, checked 40184/535/0/9/0); STG section pins unchanged.</td></tr>
''')
        replaced = True
    else:
        new_lines.append(ln)
if not replaced:
    raise SystemExit('oc11 table row not found')
s = ''.join(new_lines)

# 5. Algorithmic directions closing paragraph
rep('Oc11 now averages {frame_ms:.3f} ms/frame, {16.667-frame_ms:.2f} ms below the 16.667 ms 60 Hz period, with a fresh 172-A macro split profile (apply ~2.65, teacher ~2.31, motes ~1.91, gather ~0.66 ms/frame average); the bimodal cadence (~{sim_total:.1f} ms sim / ~{light_total:.1f} ms light) remains and drives the next scheduling/algorithmic work.',
    "Oc15pad now averages {frame_ms:.3f} ms/frame, {16.667-frame_ms:.2f} ms below the 16.667 ms 60 Hz period, with a fresh 189-A macro split profile (apply ~{split['apply']/46875*1000:.2f}, teacher ~{split['teacher']/46875*1000:.2f}, motes ~{(split['particle']+split['trail'])/46875*1000:.2f}, gather ~{split['gather']/46875*1000:.2f} ms/frame average); the bimodal cadence (~{sim_total:.1f} ms sim / ~{light_total:.1f} ms light) remains and drives the next scheduling/algorithmic work.")

# 6. meta claude:search
import re
s, n = re.subn(r'<meta name="claude:search" content="[^"]*">',
    '<meta name="claude:search" content="A measured and simulated CPU/RSP timing page for Neural Life on the Nintendo 64, including the detailed optimization log since the timing thread started. The latest fixed-safe 187-A oc15pad ROM (oc11 plus the int32 interleaved RSP accumulator/direct-lw apply path and a 512 B post-apply .text layout pad, build tag V31) averages {frame_ms:.3f} ms per display iteration ({ips:.1f}/s): sim frames take {sim_total:.2f} ms, light frames {light_total:.2f} ms; 129-A b1 (18.616 ms) remains the long checked-physical reference and 169-A oc11 (15.845 ms) the previous best. Includes the real 64-frame STG console trace, fresh 189-A macro sub-stage profile (apply, teacher, motes, gather), texture/mote decomposition, bottleneck/candidate rankings, Ares gate and physical checked-run results, negative experiments including oc4, oc9 and non-promoted oc15, and a modeled CPU/RSP/DP/VI Gantt lane view.">', s)
if n != 1:
    raise SystemExit(f'meta replace {n}')

# 7. lede line
lines = s.splitlines(keepends=True)
for i, ln in enumerate(lines):
    if ln.strip().startswith('<p class="lede">The latest fixed-safe build,'):
        lines[i] = '''    <p class="lede">The latest fixed-safe build, <strong>187-A oc15pad</strong> (oc11 plus the int32 interleaved RSP accumulator/direct-lw apply path and a 512 B post-apply <code>.text</code> pad; build tag V31), averages {frame_ms:.3f} ms per display iteration on the original N64 ({ips:.1f}/s). That is 0.121 ms below 186-A oc11 recheck (15.845 ms), 0.294 ms below 166-A oc10 (16.018 ms), 0.878 ms below 163-A oc8 (16.602 ms), 0.938 ms below 160-A oc7 (16.662 ms), 1.017 ms below 157-A oc6 (16.741 ms), 1.077 ms below 154-A oc5 (16.801 ms), 1.459 ms below 148-A oc3 (17.183 ms), 1.572 ms below 146-A ocbb2 (17.296 ms), 1.754 ms below 143-A b8 (17.478 ms), 2.593 ms below 141-A b7 (18.317 ms) and 2.893 ms below 129-A b1 (18.616 ms), and {16.667-frame_ms:.2f} ms below the 16.667 ms 60 Hz display period (the bimodal cadence still means non-uniform frame times). Its paired 186-A oc11 vs 187-A oc15pad comparison gives total −0.121054 ms/frame (se 0.023097, 95% CI [−0.167249,−0.074860], 37/64 frames), macro −0.128486 ms, fine +0.000078 ms and texture +0.007144 ms; the 512 B pad restores oc11's post-apply helper addresses and recovers the fine regression seen in unpromoted oc15 (15.799 ms). oc15pad's checked twin passed the Ares gate (64 generations, 4,903,580 texture oracle pixels including 2,359,296 exact odd-row comparisons, snapshot errors=0, all_rsp_ok=true, v20_scatter_ok=true, bad_cache=0) and ran on rev1.0 silicon in physical checked run 188-A through frame 3840/step 1279 with zero RSP/apply/snapshot/V20/texture-oracle errors before the 180 s deadline cut (not a completed run); 129-A b1 remains the long checked-physical reference. The average hides a two-speed cadence: frames that run the macro step take {sim_total:.2f} ms, while the other two in three take {light_total:.2f} ms. CPU work is ~{totals['cpu']:.1f} ms per average frame; the modeled RSP busy time is {totals['rsp']:.1f} ms and is almost entirely hidden under CPU teacher and fine packing.</p>
'''
        break
else:
    raise SystemExit('lede line not found')
s = ''.join(lines)

# 8. fig label
rep('mean display iteration, measured on console (169-A oc11; oc10 previous 16.018 ms; oc8 16.602 ms; b1 checked-physical reference 18.616 ms)',
    'mean display iteration, measured on console (187-A oc15pad; oc11 previous 15.845 ms; oc10 16.018 ms; b1 checked-physical reference 18.616 ms)')

# 9. stage note
lines = s.splitlines(keepends=True)
for i, ln in enumerate(lines):
    if ln.strip().startswith('<p class="note">169-A oc11 fixed-safe STG capture'):
        lines[i] = '''  <p class="note">187-A oc15pad fixed-safe STG capture (oc11 plus the int32 interleaved RSP accumulator/direct-lw apply path and a 512 B post-apply <code>.text</code> pad; build tag V31), 64 display iterations (frames 9–72), original N64, <code>MEASURED-PHYS-USB</code>. Stages are serial inside <code>cpu_art_loop</code>: macro → fine → texture → paint/flush. The texture path keeps extended-palette values with KSEG1 64-bit even-row stores after per-band <code>cache 0x11</code> invalidation and badge overlay; the RSP copies each even-row result into the odd framebuffer row with 8 DMEM↔RDRAM transfers of 3 rows. The final D-cache writeback is skipped when fused returns 2, so paint stays near 0 (0.000243 ms in this capture). The oc15 apply rewrite (int32 interleaved RSP accumulators, direct lw) measured 15.799 ms/frame (macro 7.416, fine 2.827, texture 5.554) but was not promoted because its 512 B shorter <code>.text</code> shifted every post-apply helper down by 512 B, regressing fine +0.070 ms and texture +0.013 ms vs oc11. oc15pad adds a 512 B generated <code>.space</code> after <code>life_apply_sparse2_batch</code>, restoring oc11 post-apply helper addresses and the 0x273f0 <code>.text</code> end; paired 186-A oc11 recheck vs 187-A oc15pad: macro 7.544→7.416 ms/frame (−0.128486, se 0.022727, CI [−0.173940,−0.083033]), fine 2.757→2.758 (+0.000078, CI crosses zero), texture 5.543→5.550 (+0.007144, CI [0.000644,0.013643]), total 15.845→15.724 ms/frame (−0.121054, se 0.023097, CI [−0.167249,−0.074860], 37/64). Oc15 vs oc15pad confirms the pad recovered fine (−0.069923 ms, CI [−0.076288,−0.063558], 64/64) and total (−0.075293 ms, 61/64). Earlier oc11's fixed full-row teacher CDE cut total 16.018→15.845 ms/frame (−0.173 ms); oc10 CDE cut macro 8.300→7.715 ms/frame (−0.585 ms); oc6/oc7/oc8 RSP cache-maintenance cuts took 16.801→16.602 ms (−0.200 ms), and oc5 packed inline row-bucket motes took 17.183→16.801 ms (−0.382 ms).</p>
'''
        break
else:
    raise SystemExit('stage note not found')
s = ''.join(lines)

# 10. macro note
lines = s.splitlines(keepends=True)
for i, ln in enumerate(lines):
    if ln.strip().startswith('<p class="note">Macro runs every third display frame; these bars scale'):
        lines[i] = '''  <p class="note">Macro runs every third display frame; these bars scale the fresh 189-A oc15pad per-step profile proportions to the 187-A oc15pad physical macro mean ({stages['macro']:.3f} ms/frame). 189-A is a non-STG <code>CPU_PROFILE</code> twin captured in a 45 s deadline run: mean of 58 <code>CPU_SPLIT</code> / 57 <code>RSP_NEURAL_PIPE</code> blocks (steps=16) gives per macro step gather ~90,068 ticks, teacher ~314,526, fence wait ~360, apply ~342,856, snapshot ~205 (work folded into inline writes), clear 0, particles ~116,159, trail ~145,896, other ~317 (neural = gather+teacher+wait+apply = 747,810 ticks/step). The profiled twin's own <code>macro_ticks_per_frame</code> mean is 340,340 vs the 187-A STG physical 347,614 (~2.1% lower), so its per-step proportions are scaled to the physical total. In this scaled view apply is the largest macro part at ~{split['apply']/46875*1000:.2f} ms/frame (~{split['apply']/46875*1000*3:.2f} ms/macro step), teacher ~{split['teacher']/46875*1000:.2f} ms/frame, trail ~{split['trail']/46875*1000:.2f}, particles ~{split['particle']/46875*1000:.2f}, gather ~{split['gather']/46875*1000:.2f}, wait ~{split['wait']/46875*1000:.3f}, snapshot ~{split['snapshot']/46875*1000:.3f} ms/frame; the older 172-A/140-A proportion scaling is no longer used.</p>
'''
        break
else:
    raise SystemExit('macro note not found')
s = ''.join(lines)

# 11. frame heading
rep('<h2>169-A oc11 on the console, frame by frame</h2>', '<h2>187-A oc15pad on the console, frame by frame</h2>')

# 12. model note
rep('fine tile windows are old same-geometry proportions scaled to the 169-A oc11 fine total.',
    'fine tile windows are old same-geometry proportions scaled to the 187-A oc15pad fine total.')

# 13. cache tricks bullet closing
rep("and oc11's fixed full-row teacher CDE (32 KiB/step) cut the mean from 26.09 ms (raw64) to {frame_ms:.3f} ms (169-A oc11 fixed-safe), a 39.3% reduction; 129-A b1 alone is 18.616 ms.",
    "oc11's fixed full-row teacher CDE (32 KiB/step), and oc15pad's int32 interleaved accumulator apply path + 512 B post-apply layout pad cut the mean from 26.09 ms (raw64) to {frame_ms:.3f} ms (187-A oc15pad fixed-safe), a 39.7% reduction; 129-A b1 alone is 18.616 ms.")

# 14. physical progression long paragraph ending
rep('replacing the earlier scaled 140-A attribution.</p>',
    'replacing the earlier scaled 140-A attribution. 180-A/183-A oc15 (int32 interleaved accumulator apply path without the layout pad) measured 15.801/15.799 ms/frame (macro 7.415/7.416, fine 2.829/2.827, texture 5.556/5.554), but paired 182-A oc11 recheck (15.843539 ms) vs 183-A oc15 total −0.044511 ms/frame (se 0.022790, 95% CI [−0.090091,+0.001068], 22/64) crossed zero with fine +0.069580 ms (CI [0.064764,0.074395], 0/64) and texture +0.013206 ms regressions; not promoted. Oc15\'s checked twin ran physical checked 181-A through frame 3840/step 1279 with zero errors (deadline cut). 187-A oc15pad added a 512 B post-apply <code>.text</code> pad (generated <code>.space</code>) restoring oc11 helper addresses and the 0x273f0 <code>.text</code> end; paired 186-A oc11 recheck (15.844789 ms) vs 187-A oc15pad (15.723735 ms) total −0.121054 ms/frame (se 0.023097, 95% CI [−0.167249,−0.074860], 37/64), macro −0.128486 (se 0.022727, CI [−0.173940,−0.083033]), fine +0.000078 (CI crosses zero), texture +0.007144 (CI [0.000644,0.013643]), paint +0.000210; 183-A oc15 vs 187-A oc15pad fine −0.069923 ms (se 0.003182, CI [−0.076288,−0.063558], 64/64), texture −0.004793 (CI crosses zero), total −0.075293 (CI [−0.085024,−0.065563], 61/64). New physical best; static scans clean (STG 39091/524/0/9/0, checked 40065/535/0/9/0); Ares checked gate passed and physical checked 188-A clean through frame 3840/step 1279 (80 TEXTURE_ORACLE lines 95,750,615 px errors=0, 84 RSP_NEURAL_CHECK lines ok=1 errors=0 quant=0 float=0, 83 SNAPSHOT_CHECK lines 1,310,720 cells errors=0, V20 gen0/1 errors=0, no failures; deadline cut, not complete). Fresh 189-A oc15pad profile (non-STG twin SHA <code>b86fce7e…</code>, 45 s cut, 58 CPU_SPLIT / 57 RSP_NEURAL_PIPE blocks) measured per-step macro parts gather ~90,068, teacher ~314,526, wait ~360, apply ~342,856, snapshot ~205, clear 0, particles ~116,159, trail ~145,896, other ~317 ticks/step (neural 747,810), replacing the 172-A split used at oc11.</p>')

# 15. latest best paragraph: prepend new best and demote old
old_prefix = '  <p class="note" style="margin-top:10px">Latest lowest measured physical STG mean: 169-A oc11 <code>b4590f70ab4a0a85f62562c69a170766b856421006ed358abe5e1013c7ba38d6</code>'
new_best = '''  <p class="note" style="margin-top:10px">Latest lowest measured physical STG mean: 187-A oc15pad <code>d8fbf6a187c8cfe3dcf062db0e5378ecda82b568f079c8394a49ea8c48ad0a3c</code> (build tag V31; 278,528 B; 64-frame STG; <code>.text</code> 0x80000400/0x273f0, <code>.rodata</code> 0x80029000/0x6698, <code>.data</code> 0x8002f7b0/0x2460, <code>.sdata</code> 0x80031c10/0x228, <code>.bss</code> 0x800320c0/0x1532d0; post-apply helpers restored to oc11 addresses: <code>lf2_init</code> 0x80017900, <code>lf2_submit_direct_slot</code> 0x80017940, <code>lf2_wait_direct_slot</code> 0x80017a60, <code>ln_init</code> 0x80017d40, <code>ln_wait</code> 0x80017f80, <code>data_cache_hit_writeback</code> 0x80018020). It is 0.121 ms below 186-A oc11 recheck (15.845 ms), 0.294 ms below 166-A oc10, 0.878 ms below 163-A oc8, 0.938 ms below 160-A oc7, 1.017 ms below 157-A oc6, 1.077 ms below 154-A oc5, 1.459 ms below 148-A oc3, 1.572 ms below 146-A ocbb2, 1.754 ms below 143-A b8, 2.593 ms below 141-A b7 and 2.893 ms below 129-A b1; its {frame_ms:.3f} ms mean is {16.667-frame_ms:.3f} ms below the 16.667 ms 60 Hz period, though the cadence remains bimodal (~{sim_total:.1f} ms sim / ~{light_total:.1f} ms light). Its checked twin <code>71f1c34e8df78b56ecba78e066b53123d917b06b3ef44856f1f6cc6f3e319698</code> passed the Ares gate: 64 generations, zero RSP/V20/quant/float/int32/texture-oracle errors, <code>texture_pixels_checked=4,903,580</code> (includes +2,359,296 exact odd-row comparisons), <code>LIFE,SNAPSHOT_CHECK</code> covering 65,536 cells with errors=0, <code>all_rsp_ok=true</code>, <code>v20_scatter_ok=true</code>, <code>bad_cache=0</code>; checked sections are non-overlapping (<code>.text</code> 0x80000400/0x28370, <code>.rodata</code> 0x80028778/0x6878, <code>.data</code> 0x8002f020/0x2460, <code>.bss</code> 0x80031960/0x1910d0). The same checked ROM ran on rev1.0 silicon in 188-A through the 180 s deadline cut (status <code>no_pebble_done</code>, not complete): 80 <code>LIFE,TEXTURE_ORACLE</code> lines through frame 3840 (95,750,615 pixels, errors=0), 84 <code>LIFE,RSP_NEURAL_CHECK</code> lines through step 1279 all <code>ok=1, checked=0, errors=0, quant_errors=0, float_errors=0</code> (the line's <code>checked</code> field is the legacy non-fused counter and reads 0), 83 <code>LIFE,SNAPSHOT_CHECK</code> lines through step 1280 covering 1,310,720 cells errors=0, V20 gen0/1 tiles=240 cells=122880 errors=0, no failure lines. STG oc15pad static VR4300 erratum scan is clean (STG: <code>insns 39091 mul_ops 524 adjacent_runs 0 delay_slot_mul_cases 9 dangerous_successors 0</code>); checked <code>_oc15pad</code> scan is clean (<code>insns 40065 mul_ops 535 adjacent_runs 0 delay_slot_mul_cases 9 dangerous_successors 0</code>). Fresh 189-A oc15pad profile (non-STG twin SHA <code>b86fce7e6abbafae0a094027b6f45b729d79ac64002e7cd18a32a9dc88de64f1</code>, 45 s cut, 58 CPU_SPLIT / 57 RSP_NEURAL_PIPE blocks) measured per-step macro parts gather ~90,068, teacher ~314,526, wait ~360, apply ~342,856, snapshot ~205, clear 0, particles ~116,159, trail ~145,896, other ~317 ticks/step (neural 747,810). Unpromoted oc15 (no pad) measured 183-A 15.799028 ms/frame with fine 2.827 and texture 5.554, but paired total vs 182-A oc11 recheck −0.044511 ms/frame (se 0.022790, CI [−0.090091,+0.001068], 22/64) crossed zero and fine (+0.069580, CI [0.064764,0.074395]) and texture (+0.013206) regressed; oc15 checked 181-A passed physical oracles through frame 3840/step 1279. Latest restores 230-sc64-restore-idle (after 188-A checked) and 231-sc64-restore-idle (after 189-A profile) completed with <code>STATUS,heldout_x5_v6,passed</code> and <code>SAVE_DMA_COMPLETE,DONE</code>.</p>
  <p class="note" style="margin-top:10px">Previous best 169-A oc11'''
rep(old_prefix, new_best)

# 16. campaign note
lines = s.splitlines(keepends=True)
for i, ln in enumerate(lines):
    if ln.strip().startswith('<p class="note">This campaign began from the 69-A/raw64'):
        lines[i] = '''  <p class="note">This campaign began from the 69-A/raw64 physical baseline (26.892 / 26.091 ms per display iteration) and worked with Tensor64 solvers/simulators, <code>tensor64-ml</code> advice and <code>tensor64-sc64</code> hardware slots to reach {frame_ms:.3f} ms on 187-A oc15pad — a 39.7% reduction from raw64. Stage totals and the 64-frame trace below are <code>MEASURED-PHYS-USB</code>; the fresh 189-A macro split and schedule views are labeled separately; Ares is a functional gate, not timing evidence.</p>
'''
        break
else:
    raise SystemExit('campaign note not found')
s = ''.join(lines)

# 17. macro neural path bullet append
rep('a separate teacher buffer still needs the same read fills).</li>',
    'a separate teacher buffer still needs the same read fills). 183-A oc15 replaced the apply kernel\'s RSP int32 teacher accumulation with interleaved int32 accumulators and direct lw loads (exact outputs verified by checked Ares and physical 181-A/188-A oracles), cutting macro 7.543→7.416 ms/frame, but without a layout pad its 512 B shorter <code>.text</code> shifted all post-apply helpers and regressed fine (+0.0696 ms) and texture (+0.0132 ms). 187-A oc15pad adds a generated 512 B <code>.space</code> after <code>life_apply_sparse2_batch</code> in <code>gen_apply_sparse2.py</code>, restoring the oc11 post-apply helper addresses and the 0x273f0 <code>.text</code> end; fine returns to 2.758 ms and texture to 5.550 ms, giving paired total 15.845→15.724 ms/frame (−0.121 ms, se 0.023) with macro −0.128 ms. Fresh 189-A oc15pad profiling confirms apply (~342.9k ticks/step) and teacher (~314.5k) remain the dominant exact CPU paths.</li>')

# 18. hardware loop bullet append
rep('151-A/152-A/153 oc4 also completed.</li>',
    '151-A/152-A/153 oc4 also completed. Subsequent runs: 174-A/175-A/176 oc12 snapshot-CDE negative (passed checked gates, not promoted); 177-A/178-A/179 oc13 negative; 180-A/183-A oc15 STG (15.801/15.799 ms/frame, not promoted) with checked 181-A and restore 224; 182-A oc11 recheck STG (15.843539 ms) with restore 226; 186-A oc11 recheck STG (15.844789 ms) and 187-A oc15pad STG (15.723735 ms) paired with restore 229; 188-A oc15pad checked (deadline-cut clean) with restore 230; 189-A oc15pad profile (45 s cut) with restore 231. Console is idle and no coldrun/run_console is active.</li>')

# 19. functional gates bullet
rep('oc10 and oc11 passed the Ares gate', 'oc10, oc11, oc15 and oc15pad passed the Ares gate')
rep('170-A (oc11) all ran through', '170-A (oc11) and 188-A (oc15pad) all ran through')
rep('the most recent 170-A oc11 reported', 'physical checked 188-A (oc15pad) and 170-A (oc11) reported the same pass counts:')
rep('The oc10/oc11 CDE changes are cache-op only; checked Ares and physical checked 167-A/170-A oracles verified outputs bit-exactly.</li>',
    'The oc10/oc11 CDE changes are cache-op only; checked Ares and physical checked 167-A/170-A oracles verified outputs bit-exactly. The oc15/oc15pad apply change rewrites int32 accumulation and load order while keeping exact outputs; its checked twin passed Ares (64 generations, 4,903,580 texture pixels incl. 2,359,296 odd rows, snapshot 65,536 cells, all_rsp_ok=true, v20_scatter_ok=true, bad_cache=0, zero int32/quant/float errors) and physical checked 188-A ran through frame 3840/step 1279 with 80 texture-oracle lines (95,750,615 pixels errors=0), 84 RSP_NEURAL_CHECK lines (ok=1, errors=0, quant_errors=0, float_errors=0), 83 snapshot lines (1,310,720 cells errors=0), V20 gen0/1 errors=0, no failure lines (deadline cut).</li>')

# 20. layout contract append
rep('for the proposed snapshot-array CDE.</li>',
    'for the proposed snapshot-array CDE. Oc15pad STG (187-A) keeps <code>.text</code> 0x80000400/0x273f0 (the generated 512 B pad restores the oc11 post-apply helper addresses exactly: <code>lf2_init</code> 0x80017900, <code>lf2_submit_direct_slot</code> 0x80017940, <code>lf2_wait_direct_slot</code> 0x80017a60, <code>ln_init</code> 0x80017d40, <code>ln_wait</code> 0x80017f80, <code>data_cache_hit_writeback</code> 0x80018020, <code>life_apply_sparse2_batch</code> 0x800165e0) with <code>.rodata</code> 0x80029000/0x6698, <code>.data</code> 0x8002f7b0/0x2460, <code>.sdata</code> 0x80031c10/0x228, <code>.sbss</code> 0x80031e38/0x25c, <code>.bss</code> 0x800320c0/0x1532d0; its checked twin sections are non-overlapping (<code>.text</code> 0x80000400/0x28370, <code>.rodata</code> 0x80028778/0x6878, <code>.data</code> 0x8002f020/0x2460, <code>.bss</code> 0x80031960/0x1910d0). Oc15pad\'s checked twin passed Ares and physical checked 188-A.</li>')

# 21. open questions bullet
rep('Fresh 172-A oc11 profiling measures per-step macro parts gather ~90k ticks, teacher ~315k, wait ~363, apply ~362k, particles ~115k, trail ~145k, snapshot ~168, other ~338; scaled to the 169-A physical macro mean',
    'Fresh 189-A oc15pad profiling measures per-step macro parts gather ~90k ticks, teacher ~315k, wait ~360, apply ~343k, snapshot ~205, clear 0, particles ~116k, trail ~146k, other ~317; scaled to the 187-A physical macro mean')
rep('Oc11 is the measured STG best with an Ares-gated checked twin, physical checked validation through step 1279, and clean STG/checked erratum scans, while b1 stays the long checked-physical reference;',
    'Oc15pad is the measured STG best with an Ares-gated checked twin, physical checked validation through step 1279, and clean STG/checked erratum scans, while b1 stays the long checked-physical reference;')

# 22. evidence labels
rep('Evidence labels: stage totals and trace <code>MEASURED-PHYS-USB</code> (169-A oc11); macro split <code>MEASURED-PHYS</code> fresh 172-A oc11 per-step profile proportions (non-STG profiled twin) scaled to the 169-A physical macro total;',
    'Evidence labels: stage totals and trace <code>MEASURED-PHYS-USB</code> (187-A oc15pad); macro split <code>MEASURED-PHYS</code> fresh 189-A oc15pad per-step profile proportions (non-STG profiled twin) scaled to the 187-A physical macro total;')

# 23. evidence sources
rep('Stage means and 64-frame trace: 169-A oc11 fixed-safe STG run (<code>MEASURED-PHYS-USB</code>), frames 9–72, log <code>notes/.../169-A-oc11-stg-202612231209/guest_usb.log</code>; previous best 166-A oc10 log',
    'Stage means and 64-frame trace: 187-A oc15pad fixed-safe STG run (<code>MEASURED-PHYS-USB</code>), frames 9–72, log <code>notes/.../187-A-oc15pad-padpair-stg-202612232358/guest_usb.log</code>; paired comparison logs <code>186-A-oc11-padpair-stg-202612232358</code>, <code>183-A-oc15-recheck-stg-202612232303</code>, <code>182-A-oc11-recheck-stg-202612232303</code>; 189-A oc15pad fresh profile log <code>189-A-oc15padprof-202612240013/guest_usb.log</code> (non-STG CPU_PROFILE twin SHA <code>b86fce7e6abbafae0a094027b6f45b729d79ac64002e7cd18a32a9dc88de64f1</code>, 45 s deadline cut); previous best 169-A oc11 log <code>169-A-oc11-stg-202612231209/guest_usb.log</code>; 166-A oc10 log')

lines = s.splitlines(keepends=True)
for i, ln in enumerate(lines):
    if ln.strip().startswith('<li>Macro split: fresh 172-A oc11 physical diagnostic'):
        lines[i] = '''      <li>Macro split: fresh 189-A oc15pad physical diagnostic <code>CPU_SPLIT</code>/<code>RSP_NEURAL_PIPE</code> (non-STG profiled twin, 45 s cut, 58 CPU_SPLIT / 57 RSP_NEURAL_PIPE blocks of 16 steps): per macro step gather 90,068, teacher 314,526, wait 360, apply 342,856, snapshot 205, clear 0, particle 116,159, trail 145,896, other 317 ticks (mean); neural gather+teacher+wait+apply = 747,810 ticks/step. The twin's macro_ticks_per_frame mean is 340,340 vs 187-A STG physical 347,614 (~2.1% lower), so these per-step proportions are scaled to the 187-A physical macro total. Earlier 172-A oc11 and 140-A proportions are superseded.</li>
'''
        break
else:
    raise SystemExit('macro source bullet not found')
s = ''.join(lines)

rep('Checked physical validation: 170-A checked oc11 run through the 180 s deadline cut',
    'Checked physical validation: 188-A checked oc15pad run through the 180 s deadline cut (not complete; 80 texture-oracle lines through frame 3840 with 0 errors and 95,750,615 pixels checked, 84 RSP check lines through step 1279 ok=1 with errors/quant_errors/float_errors=0, 83 snapshot lines through step 1280 with 1,310,720 cells errors=0, V20 gen0/1 errors=0, no failures), 230-sc64-restore-idle after 188-A (complete), 189-A oc15pad profile (45 s deadline cut, non-STG SHA <code>b86fce7e…</code) and 231-sc64-restore-idle (complete); previous 170-A checked oc11 run through the 180 s deadline cut')
rep('Ares gate results in <code>notes/.../ares-v31-oc10/</code>',
    'Ares gate results in <code>notes/.../ares-v31-oc15pad/</code>, <code>ares-v31-oc15/</code>, <code>ares-v31-oc11/</code>, <code>ares-v31-oc10/</code>')
rep('restores 134, 136, 139, 142, 145, 148, 150, 153, 156, 159, 162, 165, 168, 171 and 173 returned idle',
    'restores 134, 136, 139, 142, 145, 148, 150, 153, 156, 159, 162, 165, 168, 171, 173, 224, 226, 229, 230 and 231 returned idle')
rep('Recent candidate ROMs: b3 STG <code>be251ffd…</code>',
    'Recent candidate ROMs: 187-A oc15pad STG <code>d8fbf6a1…</code> / checked <code>71f1c34e…</code>; 183-A oc15 STG <code>83f4e8…</code> / checked <code>c9879a…</code>; 189-A oc15pad profiled twin <code>b86fce7e…</code>; b3 STG <code>be251ffd…</code>')
rep('checked <code>40184/535/0/9/0</code).</li>\n      <li>Nano bottleneck',
    'checked <code>40184/535/0/9/0</code>; oc15pad STG <code>39091/524/0/9/0</code>, checked <code>40065/535/0/9/0</code).</li>\n      <li>Nano bottleneck')

# 24. JS label
rep('not independently measured in 169-A oc11', 'not independently measured in 187-A oc15pad')

# 25. author date
rep('Updated 23 Dec 2026.', 'Updated 24 Dec 2026.')

if s == orig:
    raise SystemExit('no changes')
p.write_text(s)
print('patched chars', len(orig), '->', len(s))

from pathlib import Path

p = Path('/Volumes/sNVM/workspaces/Tensor64/repo/experiments/neural_life/RESULT.md')
L = p.read_text().splitlines()
assert len(L) == 274, len(L)
assert L[0].startswith('# Neural Life physical optimization status')
assert L[2].startswith('**Current verified best: 169-A oc11')
assert L[4].startswith('**169-A oc11 optimization:**')
assert L[14].startswith('**Bottleneck and major-leap analysis')
assert L[70].startswith('| 169-A |')
assert L[72].startswith('Artifacts refreshed (2026-12-23) for 169-A oc11')
assert L[74].startswith('Author:')

L[0] = '# Neural Life physical optimization status (2026-12-24)'

L[2] = (
    '**Current verified best: 187-A oc15pad — oc11 plus the int32 interleaved RSP accumulator/direct-lw apply path and a 512 B post-apply `.text` layout pad (build tag V31) — 15.723735 ms/frame** '
    'on the original N64 (64-frame STG capture, frames 9..72, 46.875 MHz ticks), **0.943 ms below the 16.667 ms 60 Hz period** (cadence remains bimodal, ~29.89 ms sim frames and ~8.30 ms light frames). '
    'Stage means from the STG rows: macro 7.415756 ms/frame, fine 2.757538, texture 5.550198, paint 0.000243 (console `S` line prints 15.723/7.415/2.757/5.550/0.000). '
    'STG ROM SHA-256 `d8fbf6a187c8cfe3dcf062db0e5378ecda82b568f079c8394a49ea8c48ad0a3c` (278,528 B); checked ROM SHA-256 `71f1c34e8df78b56ecba78e066b53123d917b06b3ef44856f1f6cc6f3e319698`. '
    'The checked twin passed the Ares functional gate (64 generations, 0 RSP/V20/quant/float/int32 errors, `texture_pixels_checked=4,903,580` including 2,359,296 exact odd-row comparisons, `LIFE,SNAPSHOT_CHECK` 65,536 cells errors=0, `all_rsp_ok=true`, `v20_scatter_ok=true`, `bad_cache=0`) '
    'and its physical checked run 188-A was cut by the 180 s deadline (`no_pebble_done`, not a completed run): 80 `LIFE,TEXTURE_ORACLE` lines through frame 3840 (`checked=95,750,615, errors=0`), 84 `LIFE,RSP_NEURAL_CHECK` lines through step 1279 all `ok=1, checked=0, errors=0, quant_errors=0, float_errors=0` '
    '(the `checked` field is the legacy non-fused counter and reads 0 under ASM blend; bitwise apply output comparison still runs into `float_errors`), 83 `LIFE,SNAPSHOT_CHECK` lines through step 1280 (`checked=1,310,720, errors=0`), V20 gen0/1 tiles=240 cells=122880 errors=0, no `FAIL`/`ERROR`/`ODD_COPY_FAIL` lines. '
    'STG oc15pad static VR4300 erratum scan is clean (`insns 39091 mul_ops 524 adjacent_runs 0 delay_slot_mul_cases 9 dangerous_successors 0`); checked `_oc15pad` scan is clean (`insns 40065 mul_ops 535 adjacent_runs 0 delay_slot_mul_cases 9 dangerous_successors 0`). '
    'STG layout returns to the oc11 addresses: `.text` 0x80000400 size 0x273f0, `.rodata` 0x80029000 size 0x6698, `.data` 0x8002f7b0 size 0x2460, `.sdata` 0x80031c10 size 0x228, `.sbss` 0x80031e38 size 0x25c, `.bss` 0x800320c0 size 0x1532d0; post-apply helpers match oc11 '
    '(`lf2_init` 0x80017900, `lf2_submit_direct_slot` 0x80017940, `lf2_wait_direct_slot` 0x80017a60, `ln_init` 0x80017d40, `ln_wait` 0x80017f80, `data_cache_hit_writeback` 0x80018020, `cpu_art_loop` 0x80011e80, `write_fine_texture_band` 0x800106e0) and `life_apply_sparse2_batch` stays at 0x800165e0. '
    'Checked sections are non-overlapping (`.text` 0x80000400 size 0x28370, `.rodata` 0x80028778 size 0x6878, `.data` 0x8002f020 size 0x2460, `.bss` 0x80031960 size 0x1910d0). '
    'Run 187-A is the STG measurement, 188-A the checked run, 189-A a fresh 45 s non-STG CPU_PROFILE twin (SHA `b86fce7e6abbafae0a094027b6f45b729d79ac64002e7cd18a32a9dc88de64f1`), and 229/230/231-sc64-restore-idle restored the idle ROM after the 186/187, 188 and 189 runs respectively '
    '(status complete, soft_reset, guest `STATUS,heldout_x5_v6,passed`, terminal `SAVE_DMA_COMPLETE,DONE`, idle ROM SHA `8d6d74d3...`); the console is idle and no coldrun/run_console is active. '
    'Fresh 189-A profile (58 `CPU_SPLIT` / 57 `RSP_NEURAL_PIPE` blocks of 16 steps) measured per-step macro parts gather 90,068, teacher 314,526, wait 360, apply 342,856, snapshot 205, clear 0, particle 116,159, trail 145,896, other 317 ticks (mean); '
    'its own `macro_ticks_per_frame` mean is 340,340 vs 187-A STG physical 347,614 (~2.1% lower), so per-step proportions are scaled to the physical total. '
    'Paired 186-A oc11 recheck (15.844789 ms) vs 187-A oc15pad (15.723735 ms): total **−0.121054 ms/frame** (se 0.023097, 95% CI [−0.167249,−0.074860], 37/64 frames), macro 7.544242→7.415756 (−0.128486, se 0.022727, CI [−0.173940,−0.083033]), fine 2.757460→2.757538 (+0.000078, se 0.002282, CI [−0.004486,+0.004642]), texture 5.543054→5.550198 (+0.007144, se 0.003250, CI [0.000644,0.013643]), paint 0.000033→0.000243. '
    'Unpromoted oc15 (same apply path without the 512 B pad) measured 183-A 15.799028 ms/frame (macro 7.416, fine 2.827, texture 5.554): paired vs 182-A oc11 recheck (15.843539) total −0.044511 ms/frame (se 0.022790, 95% CI [−0.090091,+0.001068], 22/64) crossed zero with fine +0.069580 (CI [0.064764,0.074395], 0/64) and texture +0.013206 regressions because every post-apply helper shifted down 512 B; '
    '183-A oc15 vs 187-A oc15pad confirms the pad recovered fine −0.069923 ms (se 0.003182, CI [−0.076288,−0.063558], 64/64), texture −0.004793 (CI [−0.010599,+0.001012], 42/64), total −0.075293 (CI [−0.085024,−0.065563], 61/64). '
    'oc15\'s checked twin passed Ares and physical checked 181-A deadline-cut clean (84 RSP checks, 80 texture-oracle lines through frame 3840 = 95,750,615 pixels, 83 snapshot lines = 1,310,720 cells, V20 errors=0, no failures) with restore 224. '
    'Oc15pad beats previous best 169-A oc11 (15.844672; paired recheck 186-A 15.844789) and supersedes 166-A oc10 (16.017964), 163-A oc8 (16.601544), 160-A oc7 (16.661605), 157-A oc6 (16.740586), 154-A oc5 (16.801138), 151-A oc4 rejected (17.195470), 148-A oc3 (17.182672), 146-A ocbb2 (17.295876), 143-A b8 (17.477954), 141-A b7 (18.317151), 138-A b6 (18.564461), 129-A b1 (18.616259; long checked-physical reference), 121-A (19.190854), 119-A (19.202), 111-A (21.710), 107-A (22.048), 105-A (22.246) and 102-A (22.412). '
    'Intermediate negatives: oc12 (174-A STG 15.869, checked 175-A clean, not promoted), oc13 (177-A STG 15.881, checked 178-A clean, not promoted). '
    'Evidence classes stay distinct: stage totals/STG trace are `MEASURED-PHYS-USB`; macro split is `MEASURED-PHYS` fresh 189-A per-step proportions scaled to the 187-A physical macro total; Ares is a functional gate only; solver/schedule models are `SIM-UNVALIDATED`.'
)

L.insert(3, '')
L.insert(4,
    '**187-A oc15pad optimization (current best):** The apply kernel now uses int32 interleaved RSP accumulators and direct `lw` loads, keeping exact float semantics and bit-exact outputs, and `gen_apply_sparse2.py` emits a 512 B `.space` after `life_apply_sparse2_batch`. '
    'That pad restores the oc11 post-apply helper addresses and `.text` end 0x273f0, fixing the regressions seen in unpromoted oc15. Paired 186-A oc11 recheck vs 187-A oc15pad total −0.121054 ms/frame (se 0.023097, 95% CI [−0.167249,−0.074860], 37/64), macro −0.128486 (se 0.022727, CI [−0.173940,−0.083033]), fine +0.000078 (CI crosses zero), texture +0.007144 (CI [0.000644,0.013643]), paint +0.000210. '
    'Static scans clean (STG 39091/524/0/9/0, checked 40065/535/0/9/0); Ares checked gate passed; physical checked 188-A deadline-cut clean (80 texture-oracle lines through frame 3840 = 95,750,615 pixels errors=0, 84 RSP_NEURAL_CHECK lines through step 1279 ok=1 checked=0 errors=0 quant=0 float=0, 83 snapshot lines through step 1280 = 1,310,720 cells errors=0, V20 gen0/1 errors=0, no failures); restores 229/230/231 completed. Source/generator snapshot: `gen_apply_sparse2.py` SHA `45587618dfdcca870eb8734a39214d50e044bc8374be4d1ba40420f4f526ee14`, generated `life_apply_sparse2.S` SHA `8cf2780ac21034f15d40f35907f60ffae5a17256559734515ec1a4365e4ce2ad`.'
)
L.insert(5,
    '**180-A/183-A oc15 (not promoted):** Same int32 interleaved accumulator/direct-lw apply path without the 512 B `.space` pad (STG SHA `83f4e87cbeb04cf20e857d7c0e6457df4bd62c12bb4fabf95d3c8fddd80d1f4b`, checked SHA `c9879a6b9e1f2612952d922d7c7444eaaebecb55b45a38ac3d5e8c4913e8cedc`). '
    'STG 180-A 15.801 ms, recheck 183-A 15.799028 ms/frame (macro 7.416, fine 2.827, texture 5.554); paired vs 182-A oc11 recheck (15.843539 ms) total −0.044511 ms/frame (se 0.022790, 95% CI [−0.090091,+0.001068], 22/64) crossed zero with fine +0.069580 (CI [0.064764,0.074395], 0/64) and texture +0.013206 regressions because its `.text` was 512 B shorter and shifted every post-apply helper down by 512 B. '
    '183-A oc15 vs 187-A oc15pad confirms the layout effect: fine −0.069923 ms (se 0.003182, CI [−0.076288,−0.063558], 64/64), texture −0.004793 (CI [−0.010599,+0.001012], 42/64), total −0.075293 (CI [−0.085024,−0.065563], 61/64). Checked twin passed Ares and physical checked 181-A deadline-cut clean (84 RSP checks through step 1279 ok=1/errors=0, 80 texture-oracle lines through frame 3840 = 95,750,615 pixels errors=0, 83 snapshot lines through step 1280 = 1,310,720 cells errors=0, V20 gen0/1 errors=0, no failures); restores 224 and 226 completed.'
)

# Now original line 5 shifted to index 7; adjust heading
idx = next(i for i, l in enumerate(L) if l.startswith('**169-A oc11 optimization:**'))
L[idx] = L[idx].replace('**169-A oc11 optimization:**', '**169-A oc11 optimization (previous best):**', 1)

bottleneck = (
    '**Bottleneck and major-leap analysis (owner question, 2026-12-21; updated 2026-12-24 for oc15pad; nano report `notes/team/inbox/T64-build/i16-sc64-cpuprof/nano-life-b8-bottleneck-20261221.md`, analytical estimates, SIM-UNVALIDATED unless noted):** '
    'The visible run is a 512×240 intrinsic fine tissue updated one 24-row band per display iteration by the RSP vector kernel (10 bands per complete fine pass, ~6.36 passes/s at the oc15pad average rate), driven by a 32×32 eight-channel neural + procedural macro chemistry (one step every 3 display iterations) that snapshots driver/light bytes; '
    '768 motes add sparse trails and afterglow, stored as packed inline row-bucket entries, and the CPU expands each band directly into the single 512×480i RGBA16 framebuffer. '
    'Measured oc15pad mean 15.724 ms/iteration is below the 16.667 ms 60 Hz period by 0.943 ms but bimodal: ~8.30 ms light frames and ~29.89 ms sim frames (187-A STG classes: 42 light frames mean 8.302 ms, 22 sim frames mean 29.893 ms). '
    'The CPU is ~98.9% busy; modeled RSP busy is 25.85% (mostly hidden under CPU teacher/packing) and DP/RDP is 0%. Stage shares: texture 5.550 ms (35%), macro 7.416 ms average (47%), fine 2.758 ms, paint 0.000243 ms. '
    'Fresh 189-A oc15pad profiling (58 `CPU_SPLIT` / 57 `RSP_NEURAL_PIPE` blocks of 16 steps; non-STG profiled twin SHA `b86fce7e...`, 45 s deadline cut) measured per macro step gather ~90.1k ticks, teacher ~314.5k, fence wait ~0.36k, apply ~342.9k, snapshot ~0.21k, clear 0, particles ~116.2k, trail ~145.9k, other ~0.32k (mean; neural gather+teacher+wait+apply = 747,810 ticks/step); '
    'the profiled twin\'s macro per frame (340,340 ticks) ran ~2.1% below the 187-A physical macro total (347,614), so only per-step proportions are scaled to the physical total. Per average frame that gives apply ~2.52 ms (largest macro part), teacher ~2.31, motes ~1.92 (trail ~1.07 + particles ~0.85), gather ~0.66, wait ~0.003, snapshot ~0.002. '
    'Teacher model (196 insns/cell, 47 `lwc1`, 36 `add.s`, 28 `mul.s`, 18 `sub.s`, 8 `nop`, repeated per-cell FP constant reloads; 3011 modeled misses at miss_cost=60) and apply model (oc15 asm simulator: miss_cost=0 total_cyc=474,003 exec=175,158 misses=4,264 fp_dep=4,530 vs oc11 504,467/205,622/4,334; fills hb 2583, src 512, dst 512, table 238, act 256, light 74, driver 67, stack 20, params 2) put cache-miss work and compiler overhead as the top exact reduction targets. '
    'Candidate levers after oc15pad: (1) apply hot-weight/table/miss cuts (oc16 next: table hot weights `[1,-4,-7,-8,12]` with epilogue/snapshot per-cell constant reloads; SIM-UNVALIDATED estimate) and teacher exact hand-schedule preserving exact FP operation order/bits, estimated ~0.2–0.5 ms/frame teacher scheduling and ~0.3–0.6 ms/frame apply; '
    '(2) apply-side/further safe CDE/load pairing/teacher-gather neighbor reuse (~0.2–0.5 ms/frame if safe; apply reads old dst teacher values before overwriting, so naive CDE on dst is unsafe and a separate teacher buffer still needs the same read fills); teacher snapshot-array per-row CDE was tested in oc12/oc13 (15.869/15.881 ms/frame STG) and did not beat oc11, so it is deprioritized; '
    '(3) texture → RDP CI8/TLUT palette expansion, held 5.55 ms/frame CPU with RDP idle, estimated 2.0–3.4 ms/frame if pixels verify, high risk (existing `LIFE_RDP_PALETTE` path is off and incompatible with the current 480i build; prior 480i Ares result was invalid and needs a real pixel oracle plus RSPQ/V20 co-schedule qualification); '
    '(4) optional RSP motes offload (~0.5–1.2 ms/frame estimate, medium risk); (5) stage-pipeline the macro step across its 3 display frames for uniform ~15.7 ms iterations (same average work and evolution rate; removes sim-frame hitches), while changing `LIFE_MACRO_PERIOD` trades evolution speed and needs owner signoff. '
    'Nano ranked bounded badge #1 (implemented in ocbb2, measured −~0.16 ms/frame), teacher-v2 hand-schedule + layout/cache work #2 (apply layout/cache work implemented in oc15/oc15pad; hand-schedule remains), tiled RDP CI8/TLUT path #3 (high risk; prior 480i Ares run invalid with 4,470,580/4,718,592 mismatches), with RSP motes, period-4 cadence and cross-frame prefetch (prior Ares negative) lower confidence. '
    'Algorithmic/visual ideas from sc64-dispatched nano ideation lanes (analytical op estimates, not N64 timings; no approximation/quantization without owner approval; finer intrinsic resolution not blur): exact-integer multi-species flow ecology with inherited tags (~100–180 ops/cell/frame), temporal multirate/coarse–fine slow fields with RSP-tiled 4×4-plus-halo small-rule mixtures (1.15 KiB/buffer fits DMEM), compact Growing NCA 48→H→16 or µNCA, and cheap renderer levers (CI8 palette cycling, exact iso-contour, normal-index palette lighting, max-afterglow).'
)
idx = next(i for i, l in enumerate(L) if l.startswith('**Bottleneck and major-leap analysis'))
L[idx] = bottleneck

# History table
idx = next(i for i, l in enumerate(L) if l.startswith('| 169-A |'))
assert 'current verified physical best' in L[idx]
L[idx] = L[idx].replace('current verified physical best', 'previous verified physical best', 1)
L[idx+1:idx+1] = [
    '| 174-A | `48069bd9` | 15.869 | oc12: snapshot-CDE candidate on oc11 (macro 7.543, fine 2.774, texture 5.551); checked 175-A clean; not promoted |',
    '| 177-A | `7f68535a` | 15.881 | oc13: snapshot-CDE follow-up candidate (macro 7.556, fine 2.771, texture 5.553); checked 178-A clean; not promoted |',
    '| 180-A/183-A | `83f4e8` | 15.799 | oc15: int32 interleaved RSP accumulator/direct-lw apply path without layout pad (macro 7.416, fine 2.827, texture 5.554); paired vs 182-A oc11 recheck crossed zero with fine/texture regressions; checked 181-A clean; not promoted |',
    '| 186-A | `b4590f70` | 15.845 | oc11 pad-pair recheck (15.844789 ms/frame; paired baseline for 187-A oc15pad) |',
    '| 187-A | `d8fbf6a1` | 15.724 | oc15pad: oc15 + 512 B generated post-apply `.text` pad restoring oc11 helper layout and `.text` 0x273f0; current verified physical best (−0.121054 ms paired vs 186-A oc11 recheck; macro −0.128486, fine +0.000078, texture +0.007144; −2.893 ms vs b1; 0.943 ms below 16.667 ms) |',
]

# Artifacts paragraph
idx = next(i for i, l in enumerate(L) if l.startswith('Artifacts refreshed (2026-12-23) for 169-A oc11'))
L[idx] = (
    'Artifacts refreshed (2026-12-24) for 187-A oc15pad: `life_frame_solver.py` -> `build/life_solver.json` (187-A oc15pad 64-frame STG trace, sim/light frame pattern, baseline CPU 98.9%, RSP 25.85%, modeled makespan 15.766 ms, resource totals cpu 15.593 ms / rsp 4.075 ms; '
    'fresh 189-A oc15pad per-step profile proportions gather 90,068, teacher 314,526, wait 360, apply 342,856, snapshot 205, clear 0, particle 116,159, trail 145,896, other 317 ticks/step scaled to the 187-A physical macro total 347,614 ticks/frame giving per average frame apply 117,956 ticks (2.516 ms), teacher 108,210 (2.308), trail 50,194 (1.071), particle 39,963 (0.853), gather 30,987 (0.661), wait 124 (0.00265), snapshot 71 (0.00152), other 109 (0.00233); '
    'trace classes sim n=22 total 29.893 ms macro 21.539, light n=42 total 8.302 macro 0.018, band0 n=7 texture 5.847; fine windows remain SIM-PIPE-UNVALIDATED V27 proportions scaled to the 187-A oc15pad fine total); '
    '`render_life_timing_report.py` -> `reports/life-cpu-rsp-timing-20261218.html` (198,424 bytes, SHA-256 `8bcdd8fac675b732be279558a292d6124a14c66c521a18b9d3d7237444c2b6b8`) and updated manifest (`reports/life-cpu-rsp-timing-20261218.html.manifest.json`, 101 sources, data_as_of 2026-12-24T09:50:00+00:00, files[0] matches; includes 174-A..189-A logs, 224/226/229/230/231 restores, ares-v31-oc15 and ares-v31-oc15pad results); '
    '`reports/index.html` updated to point at 15.72 ms oc15pad (20,380 bytes, SHA-256 `269bb695c74365f1730c7d055a6ad8c2d2fc1532bd10a7d8dfaef530b91f5579`) and its manifest hash refreshed; `reports/README.md` and catalog regenerated. '
    'Raw logs under `notes/team/inbox/T64-build/i16-sc64-cpuprof/runs-life-20261218/`: `174-A-oc12-stg-202612231642`, `175-A-oc12-checked-202612231642`, `176-sc64-restore-idle-run210-202612231642`, `177-A-oc13-stg-202612231707`, `178-A-oc13-checked-202612231707`, `179-sc64-restore-idle-run211-202612231707`, `180-A-oc15-stg-202612232227`, `181-A-oc15-checked-202612232227`, `182-A-oc11-recheck-stg-202612232303`, `183-A-oc15-recheck-stg-202612232303`, `186-A-oc11-padpair-stg-202612232358`, `187-A-oc15pad-padpair-stg-202612232358`, `188-A-oc15pad-checked-202612240004`, `189-A-oc15padprof-202612240013`, `224/226/229/230/231-sc64-restore-idle-*`, `ares-v31-oc15/{stg,checked}`, `ares-v31-oc15pad/{stg,checked}`, plus prior logs/results. '
    'Scaled macro attribution after oc15pad: apply ~2.52 ms/frame, teacher ~2.31, motes ~1.92, gather ~0.66, wait ~0.003, snapshot ~0.002; texture 5.550 ms/frame, fine 2.758 ms/frame. '
    'Nano bottleneck-leap report `notes/team/inbox/T64-build/i16-sc64-cpuprof/nano-life-b8-bottleneck-20261221.md` (session ses_d65ca3d14ffegfN3Xl7T13vm8K) and ideation results remain cited in the report and above. The earlier accidental `catalog-20261218/regen_catalog.py --help` side effect rewrote derived workspace catalog files; `reports/README.md`, `reports/index.html` and catalog were regenerated/verified after this report-manifest update so report index hashes match.'
)

idx = next(i for i, l in enumerate(L) if l.startswith('Author:'))
L[idx] = L[idx].replace('Updated 23 Dec 2026.', 'Updated 24 Dec 2026.')

p.write_text('\n'.join(L) + '\n')
print('RESULT.md updated; lines', len(L))

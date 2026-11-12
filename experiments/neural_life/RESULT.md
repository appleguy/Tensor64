Done: Neural Life V31 turn 4 picks exact CPU paint optimization. The V30/V31 two-field 480i frame is unchanged: the fixed version glyph covers only tissue rows 2..15, so later 24-row bands pass a null badge mask and use a dedicated palette-only paint loop. No RSP, biology, texture, CPU/RSP scheduling, RDP mode, or VI flush changes.
Commit: a4e421c7 source and tests on Tensor64 main, not pushed. This RESULT.md is committed in a separate scoped report commit.
ARES: checked 64 generations/655,360 RSP int32 sums, 0 accumulator/quantization/float errors; 2,482,176 texture oracle comparisons, 0 errors; V20 first two fine generations errors=0; release completed 64 macro steps with 0 reported failures. Eight focused host tests PASS, including both 480i paint modes and complete framebuffer memcmp.
ROMs (all in /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/neural_life/): release neural_life_v29_480i_group4_v31.z64 SHA256 1b0963cefc53133b091cfdfb3ceb7a9a84eaf13250118601a97a63199bdda788; checked neural_life_v29_480i_group4_v31_checked.z64 SHA256 749408f93b3d3d756e17ff10436fb9c96ec7baa2029ccb02632c3d34f791e613; USB PNG neural_life_v29_480i_group4_v31_png.z64 SHA256 6cb3a5182fae507166dd3b3d30c4ba507c4fa8e5e156fa40cf833e1f05bb5f09; unchanged V30 PNG neural_life_v29_480i_group4_v30_png.z64 SHA256 896e6467bded4c13f85e3b5d3ae4037d4fe96c4404336a4b05c0037fd44d23.
Next: tensor64-lead runs two-repeat physical A/B using the new V31 release/checked/PNG and unchanged V30 comparator; compare Ares-predicted paint gain to actual full-frame Count and verify byte-identical software frames 64, 256, 864 plus all checked errors=0. No console/SC64 accessed by Web.

## Turn 4: selection, serial scheduling and evidence

- **MEASURED-PHYS accepted turn-3 baseline:** /Volumes/NVM/Tensor64-Private/working/neural-life-v31t3-ab-20261112T041739Z/SUMMARY.json and raw per-arm usb logs. V31: macro 820,486 Count = 17.504 ms/frame, fine 544,216 = 11.610 ms, texture 877,123.5 = 18.712 ms, paint+flush 433,757.5 = 9.253 ms; serial stage sum **57.079 ms/frame**. Checked through step 319, 3,276,800 sums 0 errors, 11,919,360 texture texels zero errors, and V30 vs V31 PNGs byte-identical at software frames 64/256/864. These are the prior accepted ROMs, **not** the new turn-4 physical measurements.
- **Scheduling upper bound:** All four top-level stages are synchronous in `main.c:cpu_art_loop` in order macro → fine → texture → paint/flush; within macro neural RSP execution overlaps the CPU scalar teacher; within fine, CPU packs the next tile while the RSP computes the previous tile. RDP palette paint is off; VI scans asynchronously. Even perfect cross-frame overlap can hide at most 11.610 ms of the RSP/fine stage while the single CPU still owes 17.504+18.712+9.253 = **45.469 ms** of serial work; thus the ideal 20.34% improvement is an upper bound, not an engineering prediction. Overlap requires new persistent input/output buffers, generation fences and correct RSPQ ownership, so it was not risked in this exact visual pass.
- **Selected option 3:** `init_version_cells` writes only rows `scale..8*scale-1` (2..15 at wide 480i). With `LIFE_FINE_BANDS=10`, each band has 24 tissue rows: only band 0 can contain badge values. `LIFE_PAINT_UNBADGED_FAST=1` passes `NULL` for every subsequent band; `life_fine_paint_band` has a palette-only per-pixel loop in that case. Both rows per pixel, badge glyphs, cursor restoration, dirty-band writeback, palette and old phase/energy physics remain unchanged. V30 and all non-V31 builds retain the previous path by default.
- **ARES Count evidence (not physical):** baseline turn-3 vs turn-4 release, steady means across three post-warmup 48-frame logs: macro **1,007,754→1,007,581** Count/frame, fine **667,272→665,879**, texture **896,383→896,161**, paint/flush **266,679→227,094**, **−14.844% paint**. This could save ~1.374 ms/frame, bringing the measured baseline serial sum to ~55.705 ms only **if** the Ares percentage carries to the console; it has not been physically measured. Raw Ares release log `build/ares-v31/group4_v31/ares.log`; baseline `build/v31-t4/baseline/release-ares.log`.
- **Rejected experiments, no surviving source changes:** CPU cached alias for whole 120 KiB CI8 texture +11.75% Ares texture Count and +9% paint; copying each 480i row after painting +1.40% Ares paint; four-byte packed CI8 stores +4.09% Ares texture; a cached 512-byte texture scratch row +6.09% Ares texture. None earned promotion. Rejected source archived under `/Volumes/NVM/AI_Agent_Runtime/tmp/nl-v31-t4/`; scratch logs stay in ignored `experiments/neural_life/build/v31-t4/`.
- **Exact gate:** `test_video_480i.py` compiles both old and fast variants, verifies 512×480 RGB5551 output `memcmp` across every pixel and canary, both badge values, two VI rows and cursor restoration. Seven other host tests passed: `test_fine_world.py`, `test_light_rows.py`, `test_v29_neural.py`, `test_rsp_vec2.py`, `test_rsp_neural_l1.py`, `test_v28_motes.py`, `test_usb_capture.py`. `benchmark_v31_ares.py` final checked JSON: `build/ares-v31/group4_v31_checked/result.json`, `pass=true`, `verified_generations=64`, `verified_int32_sums=655360`, `texture_pixels_checked=2482176`, integer/quant/float/texture/cache errors all zero. The new ROM remains within 4 KiB per RSP overlay; the RSP kernel is unchanged. Physical visual identity must be checked by the lead's USB software-frame capture rather than Ares VI-field timing.

## Turn-4 verification commands

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/neural_life
for t in test_video_480i.py test_fine_world.py test_light_rows.py test_v29_neural.py test_rsp_vec2.py test_rsp_neural_l1.py test_v28_motes.py test_usb_capture.py; do python3 -I "$t" || exit 1; done
for v in group4_v31_checked group4_v31 group4_v31_png; do V29_ONLY=$v python3 -I build_v29_cpu.py || exit 1; done
python3 -I benchmark_v31_ares.py
shasum -a 256 neural_life_v29_480i_group4_v{31,31_checked,31_png,30_png}.z64
```

Single next step: lead runs the two-repeat physical A/B and matched software-frame PNG equality check; do not silently promote a physical speedup claim until those receipts exist.

---

## Turn 3 historical result

Done: V31 texture uses a 4 KiB exact phase/energy lookup and one-multiply vertical interpolation; macro apply skips zero-ReLU second-layer work while preserving float accumulation order. Both source paths committed and the RSP overlays remain within 4 KiB each.
Commit: 19b36a6c (source and tests, main, not pushed); this RESULT.md is a separate scoped commit.
ARES: checked 64 macro generations, 655,360 first-layer int32 sums (errors=0), 2,482,176 per-pixel texture comparisons (errors=0), quantization errors=0, float-blend errors=0, V20 fine generations 0/1 errors=0. Ares-only stage Count reductions: texture -19.900%, macro -13.237%, apply -29.673%.
ROMs: /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/neural_life/neural_life_v29_480i_group4_v31.z64 SHA256 1100bf6e98c63cbea812b31172dced2dd33925118f23dfbddbc0b49974de2f24; ..._group4_v31_checked.z64 SHA256 3db47f69ffcbd315b6c84fd7bf39f852e76b3fb497630743026c9eaf2ed5fcf8; ..._group4_v31_png.z64 SHA256 759dc41b0bc68b1c298bd9a39a3cb89674f44c09fe30b844cb6dc59314a8cedf.
Next: tensor64-lead physical A/B V30 vs new V31 release/checked/PNG; capture software frames 64/256/864, compare PNG bytes to V30, and record LIFE,PROFILE, CPU_SPLIT, RSP_NEURAL_PIPE and TEXTURE_ORACLE. No console or SC64 operated in this lane.

## Turn 3: source graph, optimizations and evidence

**Critical path from `main.c:cpu_art_loop` and physical receipts.** Each display iteration executes: (1) `sim_step` macro chemistry at the configured cadence (LIFE_MACRO_PERIOD=3), (2) RSP fine `lf2_step_band` (CPU packs each next tile while the RSP processes the previous tile, then waits/scatters before returning), (3) `write_fine_texture_band` CPU texture (plus palette update on band 0), (4) `life_fine_paint_band` CPU RGBA16 paint and dirty-band D-cache writeback. These four top-level stages are sequential and measured by t0,t1,t2,t3,t4. Within macro, RSP neural DMA/compute runs concurrently with CPU scalar teacher after `ln_submit` until `ln_wait`; CPU float apply then runs serially. `LIFE_RDP_PALETTE=0` and `LIFE_CPU_ART=1`, so DP/RDP is not processing these bands. The VI scans the single display buffer asynchronously; there is no separate CPU/RSP or RDP stage overlap across the four top-level boundaries.

**MEASURED-PHYS before these optimizations:** /Volumes/NVM/Tensor64-Private/working/neural-life-v31gate-ab-20261112T033319Z/SUMMARY.json, with reproduce/aggregation in analyze.py and raw per-arm usb_log.txt. V31 had 22.014 ms texture, 19.316 ms macro, 11.627 ms fine, 9.245 ms CPU paint+flush per display iteration (sum ~62.201 ms); same owner physical A/B confirmed gate-restored V31 visual PNGs at software frames 64,256,864 byte-identical to V30, and checked to step 239 with 2,457,600 sums exact. The new turn-3 ROMs have **not yet been tested on physical N64**.

**Texture implementation:** `life_light_rows.h` builds once a 16×256=4096-byte CPU RDRAM lookup from the exact existing `life_phase_energy_light` plus energy/3 (or optional ridge glow), biased by 28 to fit uint8. The runtime texture combines the two original integer contributions in one table lookup and retains mote trail/density, clamp and band painting unchanged. Vertical bilinear interpolation uses `upper + (((lower-upper)*fy)>>8)`, exactly equal to the original positive weighted sum for every 8-bit upper/lower value and fy 0..255, with one multiplier rather than two. Opt-in `LIFE_TEXTURE_LUT=1` only on V31 variants; V30 untouched.

**Macro apply implementation:** `LIFE_APPLY_SPARSE=1` skips h-neuron second-layer operations whenever the ReLU output is zero, preserving the iteration and float addition order of each active hidden contribution. The checked CPU oracle compares all eight output channels bitwise against `life_neural_group4`. No approximate RSP floating point or additional IMEM paging: RSP neural .text 1056 B, fine .text 1248 B, separate overlays; each linked DMEM high-water 4048/4096 B. The RSP has no native floating-point unit; replacing this exact float second layer with integer RSP arithmetic would alter the result, so it was not attempted. A future per-batch RSP completion protocol could overlap CPU float apply with remaining RSP batches, but it requires separate DMA/cache coherence and physical timing gates.

**ARES-only steady CPU Count (not a console speedup):** texture 1,119,078 -> 896,383 per frame (-19.900%); macro 1,161,498 -> 1,007,754 per frame (-13.237%); neural CPU apply 1,488,709 -> 1,046,967 per macro update (-29.673%). Four-stage Ares Count sum roughly 3,212,286 -> 2,837,654 per frame (-11.662%). Timing evidence at `build/v31-t3/baseline/ares.log`, `build/v31-t3/lut/no-sparse-release-ares.log`, and `build/ares-v31/group4_v31/ares.log`. DCache/table effects and physical arbitration are unmeasured; do not transpose these percentages to physical FPS.

**Exactness and screenshot qualification:** Native exhaustive test exercises all 16,777,216 upper/lower/fy interpolation combinations and every 16-phase/256-energy LUT value (including high phase bits), against original C plus clamped mote blends; 50,000 random Q7 vectors compare original/group4/zero-ReLU-skip second-layer float bits. Seven focused host tests pass (`test_light_rows.py`, `test_v29_neural.py`, `test_fine_world.py`, `test_rsp_vec2.py`, `test_rsp_neural_l1.py`, `test_v28_motes.py`, `test_usb_capture.py`). `benchmark_v31_ares.py` requires and passed 64 generations/655,360 int32 sums and 2,482,176 texture pixels with zero mismatches. Ares headless VI grabs at *VI fields* 64,256,864 are not aligned by software `frame` or `life_steps` when performance changes; by VI field 864 the earlier baseline had 192 life steps while the faster texture candidate had 211. Therefore these VI-field PNGs cannot establish byte identity at matching simulation states. Use the on-console USB **software-frame** capture 64/256/864 for the required byte equality to V30; this has not yet been rerun for turn-3 ROMs.

**Exact verification:**
```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/neural_life
for t in test_light_rows.py test_v29_neural.py test_fine_world.py test_rsp_vec2.py test_rsp_neural_l1.py test_v28_motes.py test_usb_capture.py; do python3 -I "$t" || exit 1; done
V29_ONLY=group4_v31_checked python3 -I build_v29_cpu.py
V29_ONLY=group4_v31 python3 -I build_v29_cpu.py
V29_ONLY=group4_v31_png python3 -I build_v29_cpu.py
python3 -I benchmark_v31_ares.py
shasum -a 256 neural_life_v29_480i_group4_v{31,31_checked,31_png}.z64
```

Next owner action: physical A/B, including the exact screenshot comparison and newly separated CPU Count measurements. Build logs are retained under ignored `build/v31-t3/final-logs/`; source paths are committed without build-log churn.

---

## Turn 2 historical result

# V31 RSP Neural Life: turn-2 artifact fix and CPU apply optimization

Done: V31 once again uses V30's diagonal-gated *fine RSP* microcode (not just energy tint); the earlier square/axis-aligned trails came from the V31 variants leaving LIFE_RSP_V30=0. Neural RSP double-buffer DMA and CPU/RSP overlap are unchanged. Fused HI/MD decoding, bias/ReLU and ordered 8-channel output accumulation into one CPU apply pass, without intermediate hidden[40] writes.
Commit: `08b5cb20` on main, not pushed. The turn-2 report is committed separately; prior commits `4f66ac35` and `d3ade2e8` remain.
ARES: 64 generations, 655,360 int32 checked sums, accumulator errors=0, gather quantization errors=0, bitwise float blend errors=0, fine V20 gen 0/1 errors=0; no crash, non-cacheable access or tracked numeric failures. Four focused native tests pass. The final headless Ares frame 864 shows rounded/diagonal fronts instead of axis-aligned rectangles. Different VI-to-step timing means V30 and V31 Ares frame-864 PNGs are not expected to be pixel-identical.
ROMs: in /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/neural_life/, release `neural_life_v29_480i_group4_v31.z64` SHA256 a01f02387b086ed8536e12115e8bdaef494038e3e427bce7b847f5c503f6fa3f; checked `neural_life_v29_480i_group4_v31_checked.z64` SHA256 413f4c36f3a1a7b8fa6efc1f63408247df631232c4238946e073114ad2a25c36; USB PNG `neural_life_v29_480i_group4_v31_png.z64` SHA256 0d055920ce4611a49830314cdb204e170e48d402d4f3f67fbf83e6f6418e99a0. Matched V30 USB baseline `neural_life_v29_480i_group4_v30_png.z64` SHA256 896e6467bded4c13f85e3b5d3ae4037d4fe96c4404336a4b05c0037fd44d23.
Next: tensor64-lead runs a physical matched V30/V31 release A/B for macro, fine, paint, trail, neural/apply Count and total display iterations/s, then captures PNG arms at frames 64, 256 and 864 to confirm that rectangular trails have disappeared; optionally run checked on-console for a longer numeric receipt. Do not run the console or SC64 from this lane. No v31old_png arm is required because the ungated fine microcode is identified directly and the gated Ares frames reproduce the V30 character.

## Root-cause evidence and performance

- Original physical receipts: /Volumes/NVM/Tensor64-Private/working/neural-life-v31web-ab-20261112T024833Z/SUMMARY.json. **MEASURED-PHYS for the *pre-fix* ROM only**: neural per 16-step average 2,923,247.5 (V30) vs 2,251,878.5 (Web V31), -22.97%; macro/frame 1,207,898 vs 951,996.5 Count, -21.19%; checked through step 223, 2,293,760 sums and 0 errors. This does *not* qualify the new gate-corrected ROM on hardware.
- Original physical screenshots: `7_v30_png` shows diamond/zigzag fronts; `8_v31_png` shows axis-aligned rectangular bands at frame 864 despite matching blob positions. V30 had `LIFE_RSP_V30=1`, V31 had 0, which chose `rsp_fine_vec2.S` without diagonal gating; V30 uses `rsp_fine_vec2_v30.S` whose per-cell metadata bit 9 conditions diagonal matches. The `LIFE_DIAG_GATE` CPU oracle also followed `LIFE_RSP_V30`. Setting only `LIFE_PHASE_ENERGY_GATE=1` kept the coloring but not that kernel geometry. No edits were needed in motes/paint/dirty-region paths; trail CPU tick differences were not evidence of a trail-algorithm change.
- The script now requires both `LIFE_RSP_NEURAL=1` and `LIFE_RSP_V30=1` on all V31 variants, including checked, USB PNG and probe. It rebuilds V31 with make -B so previously cached old compile flags cannot silently retain the ungated overlay. Build logs confirm *both* `rsp_fine_vec2_v30.S` and `rsp_neural_l1.S`.
- **ARES-only Count** for gated V31 before vs after fused CPU epilogue: release apply 1,735,502 -> 1,488,709 ticks per macro step (-14.220%; 37.024 -> 31.759 ms Count-equivalents at 46.875 MHz); neural total 2,949,344 -> 2,623,700 (-11.041%). Steady final phases: gather 228,754; scalar teacher 900,838; fence wait 5,398; fused apply 1,488,709 Count. No post-fix physical timing claim.
- The new V31 RSP neural microcode is unchanged: linked neural overlay IMEM 1,056/4,096 B and DMEM 4,048/4,096 B high-water. The V30 fine overlay is IMEM 1,248 B, DMEM 4,048 B high-water, loaded as a separate overlay. No Beads b-rx1p IMEM paging needed.
- Ares references: `build/ares-v31/{group4_v31_checked,group4_v31}/result.json`; headless VI PNGs at `build/v31-gate-visual/{v30,v31gate,v31final}/frame_000864.png`. Compare silhouettes/character, not hashes across different Ares simulation step counts. Headless framebuffer grab can produce VI dirty-cache diagnostics on both baseline and changed ROM; it is not a physical timing or display authority.

## Exact verification commands

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/neural_life
python3 -I test_fine_world.py
python3 -I test_rsp_vec2.py
python3 -I test_rsp_neural_l1.py
python3 -I test_v29_neural.py
V29_ONLY=group4_v31_checked python3 -I build_v29_cpu.py
V29_ONLY=group4_v31 python3 -I build_v29_cpu.py
V29_ONLY=group4_v31_png python3 -I build_v29_cpu.py
python3 -I benchmark_v31_ares.py
shasum -a 256 neural_life_v29_480i_group4_v{31,31_checked,31_png}.z64
cd ../..
python3 -I scripts/ares_frame_grab.py experiments/neural_life/neural_life_v29_480i_group4_v31_png.z64 --frames 864 --out experiments/neural_life/build/v31-gate-visual/v31final
```

All focused native tests, builds and the 64-generation Ares exactness gate passed. Save any regenerated logs under `experiments/neural_life/build/v31-turn2-logs` to keep tracked build logs unchanged. Single next step: lead performs the matched physical visual/timing A/B, recording USB logs and framebuffer captures.

---

## Turn-1 historical receipt

Done: V31 double-buffers 8-cell RSP input DMA, overlaps CPU teacher work, and removes duplicate release quantization; DMEM 4048/4096 B (98.828%), IMEM 1056/4096 B (25.781%).
Commits: 4f66ac35 (code, main, not pushed); this RESULT.md is committed separately in the next commit.
ARES: 64 generations; 655,360 int32 sums, 0 accumulator/quantization/float-blend errors, 0 cache errors; Ares-only neural Count 3,221,102→2,954,417 (-8.279%, 68.717→63.028 ms Count-equivalent); physical speedup unmeasured.
ROMs: /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/neural_life/neural_life_v29_480i_group4_v31.z64 SHA256 dffdc09bfe54b152ce6d6645536d06a490013101bf69fca973e30e91a23c773d; ..._group4_v31_checked.z64 5ad15b7099fe5a69faab9664f46fe222abcb7cbca7ca8cb2494bd4975f0ea445; ..._group4_v31_png.z64 fc2c071feddb9bf102d02e4cacda044b7250b8618d9adf94291aaba3b0042f6b; ..._group4_v30_png.z64 896e6467bded4c13f85e3b5d3d5ae4037d4fe96c4404336a4b05c0037fd44d23.
Next (tensor64-lead console request): Please run the physical matched A/B of group4_v31 vs group4_v30 for neural/macro/frame Count and complete-world/display rate, and group4_v31_png vs group4_v30_png for USB framebuffer captures at frames 64, 256 and 864; save the raw LIFE,PROFILE, LIFE,CPU_SPLIT, LIFE,RSP_NEURAL_PIPE and LIFE,FRAME logs, evaluate comb streaks and visual parity, and optionally run group4_v31_checked for its exactness receipts. No console/SC64 action was taken in this lane.

## Changes and stall review

- `rsp_neural_l1.S`: 32 batches of eight 18-element int16 inputs; first 384 B input loads synchronously, each of the following 31 batches prefetches asynchronously into the alternate 384 B bank while 8 cells × 5 VU neuron blocks run; synchronous 1280 B output DMA drains any queued input before swapping banks. HI/MD `vsar` recombination, signed VMUDH/VMADH order and lane mapping remain unchanged.
- `main.c`: submit RSP after one gather/quantization pass; compute all 1024 CPU Gray–Scott teacher terms while RSP runs; wait/invalidate once and blend 256 selected neural cells in the original float operation order. Particle/trail work still follows the completed state swap because it reads freshly updated chemistry; moving it ahead of the fence would change simulation semantics. Release no longer quantizes selected cells twice; checked-only quantization repeats intentionally as an independent oracle.
- `main.c` checked mode compares all selected quantized inputs, all 40 exact int32 accumulator outputs per selected cell, and all 8 final float blended values per neural cell bitwise against CPU group4 reference. Logs checkpoints through generation 64 and separate per-stage Count ticks.
- `benchmark_v31_ares.py` waits for 64 checked generations and rejects any accumulator, quantization, float, DMA/cache or existing V20 failure; release also runs 64 generations. Logs and JSON stay under the ignored `build/ares-v31` directory.
- `build_v29_cpu.py` adds a USB screenshot capture variant `group4_v31_png`, matched to `group4_v30_png`.
- Remaining stalls: initial weight DMA once per macro update; 1280 B output DMA each batch; CPU gather + cache maintenance; RSPQ overlay transition; CPU hidden-layer postprocessing and the per-cell final blend. DMA is single-ported against DMEM, so physical contention can diminish overlap. No claim that Ares Count models original-N64 throughput.

## RSP and DMA budget

Linked neural overlay (pinned installed libdragon/RSPQ) occupies `.text=1056 B`, `.data=552 B`, `.bss=3488 B`, with an 8-byte section-alignment gap. High-water at DMEM offset 0xFD0 = 4048 B, 48 B spare; IMEM uses 1056 B, 3040 B spare. Code paging (Beads b-rx1p) is **not** required for this version. All DMA source packets and output buffers are 16-byte aligned; dimensions are multiples of 8 bytes.

Transfer per macro step: W1 1440 B once; input 256×48=12288 B (32×384 B); output 256×160=40960 B (32×1280 B). Total SP DMA traffic 54,688 B. DMA schedule: cache writeback of 13,728 B input → RSPQ command → W1 transfer → first input transfer → 31 async prefetches overlapping VU computation, interspersed with output DMA → RSPQ syncpoint → CPU output invalidate of 40,960 B → blend. RDP/fine overlay remains separate.

## Ares receipts and measured counters (not physical)

`build/ares-v31/group4_v31_checked/result.json`: pass=true, 64 generations, 655,360 int32 checks, 0 accumulator errors, 0 quantization errors, 0 float-blend mismatches, 0 bad-cache messages, 0 V20 errors across the first two reported fine generations.

`build/ares-v31/group4_v31/result.json`: pass=true, 64 generations (four 16-step blocks), 0 bad-cache messages, 0 crash/fine-numeric failures. Against the prior V31 Ares receipt at `/Volumes/NVM/Tensor64-Private/working/neural-life-v31-ares/group4_v31/ares.log`, mean steady `LIFE,CPU_SPLIT neural` was 3,221,102 Count ticks/step before versus 2,954,417 after, an 8.279% emulator-only reduction. Converting those Count values at 46.875 MHz gives 68.717 versus 63.028 ms **Count-equivalents**, not measurements of elapsed original-console latency.

Latest release Ares per-step phase breakdown (steady `LIFE,RSP_NEURAL_PIPE`): gather 228,933 Count (4.884 ms-equivalent), CPU teacher 985,131 (21.016 ms), fence wait 5,518 (0.118 ms, 0.187% of neural stage Count), final application 1,734,833 (37.010 ms). This is Ares only: physical SP/CPU/RDRAM arbitration and end-to-end iterations/s still need the lead's console evidence.

## Exact verification commands

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/neural_life
python3 -I test_rsp_neural_l1.py
V29_ONLY=group4_v31_checked python3 -I build_v29_cpu.py
V29_ONLY=group4_v31 python3 -I build_v29_cpu.py
V29_ONLY=group4_v31_png python3 -I build_v29_cpu.py
V29_ONLY=group4_v30_png python3 -I build_v29_cpu.py
python3 -I benchmark_v31_ares.py
shasum -a 256 neural_life_v29_480i_group4_{v31,v31_checked,v31_png,v30_png}.z64
```

All commands passed. All four ROMs are 245,760 bytes. Builds reported no compiler warnings. `git diff --check` passed. Only the four scoped source paths were included in code commit 4f66ac35; no benchmark output or private symlinks were staged, and the physical console and SC64 were not touched.

## Single next step

Tensor64 lead performs the physical matched A/B and reports per-stage Count, ms, complete generations/s, display iterations/s and 64/256/864 USB framebuffer visual comparisons. The screenshot arm was built specifically for this request.

## Turn 5: exact opt-in RSP prefetch, not promoted

Source commit `9ad21dfb` on main, not pushed. The `V31_EXPERIMENT_OVERLAP=1` switch enables the extra 24-tile, next-band RSPQ queue; default `LIFE_FINE_PREFETCH=0` keeps the established serial stage schedule. An immutable packet array plus a single syncpoint fences RSP DMA before scatter/reuse; speculative work is discarded on START/reset/brush edits, and no speculation crosses the band-9 generation boundary. The baseline V31 release, checked, and PNG ROMs on disk were restored to the physically adopted SHAs `1b0963ce`, `749408f9`, `6cb3a518`. The changed source rebuild shifts diagnostic source-line metadata, so do not use newly generated default ROM hashes as a substitute for the saved physical baseline without requalification.

**Ares steady Count/display-frame (mean of the final three 48-frame reports, CPU Count 46.875 MHz):**

| Stage | Adopted V31 | Opt-in prefetch | Delta Count |
|---|---:|---:|---:|
| Macro | 1,007,581 | 1,033,766 | +26,185 |
| Fine | 665,879 | 221,176 | -444,703 |
| Texture, including future tile packing | 896,161 | 1,349,918 | +453,757 |
| Paint/flush | 227,094 | 227,532 | +438 |
| **Total** | **2,796,715** | **2,832,392** | **+35,677 (+0.761 ms)** |

The steady `LIFE,FINE_OVERLAP` logs report 43 queued, 43 used, 0 discarded per 48-frame window (24 tiles per queued band; generation boundaries intentionally skipped), with 455,717 Count/frame spent packing/submitting future tiles. The apparent fine-stage gain is largely a reclassification into texture work. No >=3 ms/frame speedup, so **not promoted**. The measured physical turn-4 baseline remains **56.213 ms/frame, 17.79 iterations/s** (macro 17.509, fine 11.574, texture 18.700, paint 8.430 ms). A *nonphysical*, conditional extrapolation assuming Ares nonpaint deltas transfer 1:1 and the measured physical/Ares paint saving ratio `0.824/1.374 = 0.5997` is **56.970 ms/frame (17.55/s)**. Ares overestimated the previous paint improvement, plausibly because its RDRAM store/dirty-line flush/VI contention costs differ from hardware; that cause has not been isolated.

**Exactness:** All nine host test scripts pass. `test_fine_prefetch.py` checks two 110-frame 256/512-wide simulation series against serial with resets, brush edits, pauses, snapshots, and generation barriers. Both the opt-in and default Ares 64-generation gates pass: 655,360 exact neural int32 sums, 2,482,176 texture oracle comparisons, quantization/float/texture errors 0, V20 fine oracle errors 0, cache errors 0. Opt-in release, checked and PNG ROMs and receipts are under ignored `build/v31-t5/candidate-overlap/`: SHA-256 prefixes `b3f8e0a3`, `66a6d18f`, `8d6629d5` (see `reply-turn5.md` in the Web run for full hashes).

**Other fallbacks tested but not adopted:** CPU fused paint +1.381 ms/frame Ares; saturation LUT +0.361 ms/frame; exact fast pack -0.740 ms/frame (under 3 ms threshold). The 480i RDP palette experiment appeared -3.424 ms/frame but was **invalid**: its independent framebuffer oracle found 4,470,580 mismatches of 4,718,592 comparisons, and a solid-color RDP fill failed to change an offscreen buffer in that Ares setup (`0x1235` unchanged versus requested `0xF801`). Do not promote that no-write result or assume hardware behaves identically. Patch files and Ares diagnostics are retained in ignored `build/v31-t5/rejected/`.

**Verification:** `cd /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/neural_life; python3 -I test_fine_prefetch.py` and the eight existing host scripts named in the Web run `reply-turn5.md`. To rebuild experimental ROMs: `V31_EXPERIMENT_OVERLAP=1 V29_ONLY=group4_v31_checked python3 -I build_v29_cpu.py`, similarly for `group4_v31` and `group4_v31_png`, then `python3 -I benchmark_v31_ares.py`. **These commands overwrite the root filenames: restore the physically adopted V31 binaries from `build/v31-t5/baseline/` afterward.** No console or SC64 was operated in this turn.

**Console A/B request to tensor64-lead:** If the physical overlap uncertainty warrants testing, do two repeats of adopted V31 release versus the candidate-overlap release on original N64; record `LIFE,PROFILE`, `LIFE,FINE_OVERLAP`, `LIFE,CPU_SPLIT`, `LIFE,RSP_NEURAL_PIPE`, and checked numerical/texture errors. Compare USB software-frame PNG hashes at frames 64/256/864 to unchanged V30 comparator. Promote only if exact and a real >=3 ms/frame hardware benefit, otherwise leave turn-4 V31 as baseline. The Web agent did not access hardware.

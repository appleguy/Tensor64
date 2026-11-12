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

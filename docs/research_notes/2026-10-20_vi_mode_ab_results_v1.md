# Decoder VI-mode A/B: what display scanout costs per token (2026-10-20, t64-codesign)

Owner ask 2026-10-20 14:2x (relayed verbatim by t64-lead): "... Where do we stand on RDRAM testing? I am at the machine and can
perform any resets so risky tests are fine. ..." Build: receipt `2026-10-20_vi_mode_ab_build_receipt_v1.md` (704fbd5), reviewed
15:4x: one ELF (24d82e61...), four ROMs differing only at ROM offset 0x2b05c (mode word 0/1/2/3; `cmp -l` re-checked by me),
modes 0 inherit / 1 VI_CTRL=0 / 2 320x240 16 bpp progressive (9,189,301 B/s ANALYTIC) / 3 640x480 32 bpp interlaced
(36,827,218 B/s ANALYTIC), VI_ORIGIN = the weights buffer, the production 256x240x16 heartbeat (`sol5_video.h`, ~7.37 MB/s
scanout) compiled in but unreachable in all four modes.

## 1. Frozen predictions (written before any session of these ROMs; commit sha recorded in section 2)

Basis (MEASURED-PHYS, `2026-10-20_rdram_physical_answers_v1.md:104-124`, B-P2 v2): an active 640-wide 16 bpp scan (~18.4 MB/s
assumed for that menu state) taxed uncached CPU loads ~2%, cache fills ~3%, SP DMA ~5%, plus row conflicts in the bank holding
the framebuffer. SOL5 decoder (`2026-10-20_sol6_gemv_ab_results_v1.md` s2, heartbeat ON, different layout): 430.405 ms/token,
session spread < 0.01%; body GEMV 211.6, head 34.4 (RSP, DMA mostly hidden behind compute), act 33.7 + asoft 50.2 + other 100.0
(mostly CPU). ANALYTIC model: delta ~= 2.5 ms/token x (scan B/s / 18.4 MB/s), about 1/3 from exposed SP DMA in GEMV and 2/3 from
CPU cache-fill stalls, plus an unknown bank-conflict term because the VI reads the weights' own rows.

| id | prediction |
|---|---|
| V1 | every session bit-exact to expected.json (VI only reads RDRAM) |
| V2 | same-mode session spread of total ms/token <= 0.05% |
| V3 | mode 2 - mode 1 = +1.3 ms/token, range [+0.3, +5.0] |
| V4 | mode 3 - mode 1 = +5 ms/token, range [+1.5, +20] |
| V5 | ordering mode 1 < mode 2 < mode 3 in every alternation round |
| V6 | (mode 3 - mode 1) / (mode 2 - mode 1) in [2, 8] (scan bandwidth ratio 4.0) |
| V7 | body GEMV stage: mode 3 - mode 1 <= +2% (<= 4.2 ms); CPU stages carry >= half of the mode 3 total delta |
| V8 | mode 1 absolute total in [405, 445] ms/token, point 429 (no heartbeat, new layout; layout alone moved SOL5 by 19.7 ms today) |
| V9 | T64VI_AFTER_DECODE ctrl equals the installed value (mode 1 0x0, mode 2 0x3202, mode 3 0x3243) |
| V10 | mode 0: the T64VI line names the inherited state. Pre-registered both ways: if ctrl == 0 (the park ROM's blank survives the boot path) then mode 0 = mode 1 within 0.05%; if ctrl != 0 (the boot path re-enables the VI, as B-P2 v2 saw 0x3202 / width 640 at ROM start) then mode 0 lies between mode 1 and mode 3 at the V3/V4 slope for its computed scan rate. My lean: ctrl != 0 (p = 0.6). |

What would change decisions: V3 above +5 ms (1.2%) means the owner's visible-status heartbeat costs real speed and should be off
for performance runs; V3 inside range means showing status is nearly free. V10 ctrl != 0 means every past decoder number
inherited a boot-path scan regardless of the previous ROM (then the heartbeat is the only scan we control).

Run plan: order 1,2,3,0 then 1,2,3,0 (8 sessions, ~4.5 min each, >= 60 s lock gaps so the owner's Sol SOL7 thread can take the
console), `scripts/run_sol5_pipeline_v1_physical.py --build .../vi_mode_ab_v1/vi_mode_<m> --output .../run_<round>_mode_<m>
--wait-lock 1200`. Every session also exercises the new park teardown (7069211): its stderr must show `parked console on
019da4e5`, and the next session's upload must succeed. Stop at the first failure and root-cause it.

## 1a. v1 ROMs invalid; v2 rebuild and re-frozen predictions (written before any v2 session)

v1 session 1 (15:34-15:39, `run_r1_mode_1`, mode word 1) was bit-exact (489.031 ms/token) but tested nothing it was meant to:
(a) GCC folded `const t64_vi_cfg` from its initializer: main issued the volatile `lw` but passed constant 0 to `t64_vi_select`, so
every v1 variant ran as mode 0 (guest printed `T64VI,mode=0,ctrl=0x00000000,origin=0x0007e500,width=320`: the inherited VI was
already OFF); (b) the builder linked the pinned `kernels/rsp_scaled_i4.S@8e73370` instead of the SOL5 A/B overlay
`sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S` (81edb30a): body GEMV 262.3 vs 211.6 ms, head 43.3 vs 34.4, CPU stages equal.
Also the session's park teardown fell back to the AUX reboot (serial:// upload 18.9 s > 8 s bound; fixed b269721, ftdi:// 0.05 s).
v1 stays as evidence; nothing from it is scored.

v2 (`/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v2/`): builder fix 2026-10-20 (mode/magic read through an opaque pointer),
built with `--vi-mode-word --gemv-overlay benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S`, same oracle
(`expected.json` d3d52fa4...). One ELF `ac5dd779...`; mode word at ROM offset 0x2bc4c; ROMs mode 0 `6dcc5262...`, 1 `db173eee...`,
2 `c1dddf29...`, 3 `e649bcad...`; `cmp -l` mode 1 vs 3 = one byte. Disassembly (checked by me): main loads s0 = magic, s1 = mode
from `t64_vi_cfg` (0x8002a148) at 0x800113fc/0x80011400; s0 is compared to 0x54365649; s1 is never written again and drives the
inlined dispatch (`beqz s1` mode 0, `beq s1,1`, `beq s1,2`, else the 640x480x4 path) and the `T64VI` log argument.

Re-freeze: V1-V7, V9, V10 unchanged (scored on v2). V8 unchanged as frozen ([405, 445], point 429), plus a sharper V8b informed
by the v1 datum: v1 total 489.03 minus its overlay excess (GEMV +50.7, head +8.9) = 429.4 with VI off -> **V8b: v2 mode 1 total
in [424, 436], point 429.4** (the layout differs from v1 by the overlay size, so a few ms of layout drift remain possible). V10
lean updated from the v1 datum (inherited ctrl = 0 at ROM start): mode 0 = mode 1 within 0.05% now p = 0.7; mode 0 runs right
after a parked mode 3 session in this order, so it inherits the park ROM's VI_CTRL = 0 unless the boot path re-enables scanout.
Run plan as above with `vi_mode_ab_v2`; every session's stderr must show `parked console on 019da4e5`.

## 2. Results (MEASURED-PHYS, SC64A9NQ69, v2 ROMs; predictions frozen 2c6185e 15:33, re-frozen 077cac3 15:49, before any v2 session)

Sessions 15:49-17:45 PDT under `sc64_session` (owner selector 16:2x "When Sol is idle": paused 16:14-16:52 for Sol), order
1,2,3,0 x 2. Raw: `/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v2/run_r<r>_mode_<m>/strict.json`, `batch.log` (zhash
e4738384...), analyzer output `analysis_20261020-1808.txt` (zhash b318d2d1...; `scripts/analyze_vi_mode_ab.py --root` that dir) and,
after the analyzer learned to print every frozen verdict (V1-V10, V7 split a/b, V8b), `analysis_20261020-1820_verdicts.txt`.
All 8 sessions strict `accepted_bit_exact` (5 prompts, ids/tokens/logit CRC) and all 8 teardowns logged `parked console on
019da4e5`. The closing `sc64_console_reset.py` park check first failed at 18:05 with `NameError: name 'os' is not defined` (a
script bug from 7069211, after the console had verified responsive; fixed + regression test 9a2e259) and passed on retry 18:07.

| mode | VI state | ms/token r1 / r2 | mean | vs mode 1 |
|---|---|---|---|---|
| 1 | VI_CTRL = 0 | 438.522 / 438.514 | 438.518 | - |
| 0 | inherited (ctrl 0x0 both rounds) | 438.517 / 438.517 | 438.517 | -0.001 (-0.000%) |
| 2 | 320x240 16 bpp, 9.19 MB/s | 439.946 / 439.933 | 439.940 | **+1.422 (+0.324%)** |
| 3 | 640x480 32 bpp interlaced, 36.83 MB/s | 442.879 / 442.905 | 442.892 | **+4.374 (+0.997%)** |

Stage deltas vs mode 1 (ms/token): mode 2 GEMV +0.468, head +0.085, CPU stages +0.869 (61%; act +0.369, epilogue +0.110, akey
+0.089, ...); mode 3 GEMV +1.981, head +0.239, CPU stages +2.154 (49%; act +0.645, epilogue +0.375, akey +0.298, ...).

| id | verdict | measured |
|---|---|---|
| V1 | PASS | 8/8 bit-exact |
| V2 | PASS | max same-mode spread 0.006% (<= 0.05%) |
| V3 | PASS | +1.422 in [+0.3, +5.0], point +1.3 |
| V4 | PASS | +4.374 in [+1.5, +20], point +5 |
| V5 | PASS | 1 < 2 < 3 in both rounds |
| V6 | PASS | ratio 3.08 in [2, 8] (scan ratio 4.0: sublinear) |
| V7 | **HALF MISS** | GEMV +1.981 (+0.94%) <= +2% PASS; CPU share of the mode 3 delta 49.2% < the predicted >= 50%. My model's split (1/3 SP DMA, 2/3 CPU) held for mode 2 (61% CPU) but not mode 3: the RSP-side GEMV + head delta grew 4.0x with 4x scan bandwidth, CPU stages only 2.5x |
| V8 | PASS (range), point miss | 438.518 in [405, 445]; point 429 was 9.5 ms low |
| V8b | **MISS** | 438.518 vs [424, 436]: subtracting the v1 overlay excess under-predicted the v2 layout by 9.1 ms |
| V9 | PASS | after-decode ctrl 0x0 / 0x3202 / 0x3243 as installed |
| V10 | PASS (my lean, p 0.7) | inherited ctrl = 0 both rounds (the park ROM's blank survives the boot path); mode 0 = mode 1 within 0.001% |

**What this decides.** Display scanout is nearly free for this decoder: +0.32% at 320x240x16, +1.0% at 640x480x32. Cost per
MB/s of scanout is 0.155 ms/token (mode 2) and 0.119 (mode 3) (ANALYTIC from the table). The production 256x240x16 heartbeat
(~7.37 MB/s) therefore costs about +1.1 ms/token (+0.26%) by the mode 2 slope (ANALYTIC, not run): showing status is fine for
demos; performance runs keep VI off. V10: a ROM started after the park ROM inherits VI off, so past decoder numbers taken after a
parked teardown ran without scan; numbers taken right after a VI-on ROM (before the park ROM, i.e. before 7069211) inherited
that ROM's scan (B-P2 v2 saw ctrl 0x3202 at ROM start), which costs at most about the 1% above (ANALYTIC: mode 3 is the
heaviest standard scan). For the simulator: a VI term of ~0.12-0.155 ms/token per MB/s on SOL5-shaped
decoders, split roughly half RSP-side (GEMV SP DMA) and half CPU at high scan rates (calibration input; not yet in SIM v2.3).
My misses: V7's CPU share (the SP-DMA side is more scan-sensitive than I modelled) and V8b (layout drift between builds is
larger than my overlay-subtraction allowed: same lesson as the 19.7 ms layout shift; absolute ms/token across builds needs a
matched control, as SOL8's plan already requires).

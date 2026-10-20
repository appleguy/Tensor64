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

## 2. Results

PENDING.

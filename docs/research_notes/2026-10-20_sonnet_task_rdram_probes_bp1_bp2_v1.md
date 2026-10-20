# Sonnet task: RDRAM probes B-P1 (register inventory rebuild) + B-P2 (page/bank/device latency ROM) (2026-10-20 00:5x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Build + host tests only: no console, cart, USB, serial or SD access;
do not run `scripts/run_*` or `scripts/sc64_*` (I run the console under the SC64 lock). Owner questions this serves (23:5x 10-19,
verbatim): (1) "there are 9 bits per address in the RDRAM and there does exist a way to extract the extra bit, I believe. It's slow,
but how slow exactly? Could it still be useful?" (2) "Do we think we know how to get the best performance out of RDRAM? Physical
geometry of the memories and access patterns, how the expansion pak behaves, tuning timing (possibly even differently for onboard vs
expansion pak!)". Read first: `docs/research_notes/2026-10-19_rdram_9th_bit_and_tuning_research_v1.md` (d63a9fd; plans B-P1, B-P2,
frozen predictions), `benchmarks/n64/rdram_probe/` (README, main.c, Makefile), `benchmarks/n64/rdram_tuning.[ch]`,
`benchmarks/n64/crash_recovery.[ch]`, `benchmarks/n64/sc64aux.[ch]`, `scripts/sc64_lock.py`, `scripts/sc64_live.py` (`upload`,
`debug`), `scripts/run_probe_rom2_physical.py` (runner pattern), `benchmarks/n64/probe_rom2/` (ROM 2: PI DOM1 timing writes for
true PWD=5, SP DMA timing code, verify_capture.py pattern). Corpus leads (read only; do not copy private files):
`/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/source/trunk-e356bf3f56f7/boot/rdram.c` (`rdram_reg_r`: register
reads at 0xA3F00000, MI "upper mode" 0x2000 only for odd registers; `RDRAM_REG_ROW = 128` "address of currently sensed row in each
bank"; `RDRAM_REG_ADDR_SELECT = 8`), ares `ares/n64/mi/bus.hpp` (register mode only affects addresses >= 0x03F00000).

## Part 1: B-P1 (existing ROM, sources unchanged)
1. Confirm `t64_crash_recovery_install()` is the first line of `main()` and the assertf wrap is linked (it is in the Makefile).
2. Rebuild `make -C benchmarks/n64/rdram_probe N64_INST=/Users/tech/.local/share/n64-toolchain readonly` (toolchain read-only)
   and copy the ROM + ELF to `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/build_bp1/`. Record ROM sha256 (`zhash`).
   Do not change `main.c` or `rdram_tuning.c`: the predictions in d63a9fd B4/B-P1 refer to this code. If you find a real defect
   (crash, wrong register stride, wrong decode), stop and report it instead of fixing.
3. Parser `benchmarks/n64/rdram_probe/parse_rdram_log.py`: USB log -> JSON (RI regs with RI_REFRESH fields decoded as in the note
   B1 row 1; each DEVICE line's selector, base, config, device_id, delay, mode, ref_interval, ref_row, ras_interval,
   min_interval, addr_select, manufacturer; RDRAM_REGS byteswap as libdragon does, raw kept too; PATTERN/BASELINE/PI lines;
   DONE status). Strict: fails unless START ... DONE,status=passed appear in order and no RI_ERROR/PI_CRC_FAIL. Host test with a
   synthetic fixture log.

## Part 2: B-P2 new ROM `benchmarks/n64/rdram_geometry_probe/` (read-only for RDRAM timing; writes only into its own scratch)
Purpose: measure RDRAM page/bank/device behaviour and per-access costs on the physical console. Rules for every timed case:
interrupts disabled (`disable_interrupts()`/`enable_interrupts()` around the timed loop only), no console/display init (no VI
traffic: use `debug_init_usblog()` + `debugf` only), RSP halted and idle, PI idle unless the case uses PI, timing by CP0 Count
(`C0_COUNT()`, 46.875 MHz; report raw ticks), loop body unrolled 8x, an overhead baseline case (same loop on a D-cache-hot cached
address) reported so I can subtract it, timed loop code warmed into the I-cache by running it once untimed. Each case runs R=7
repetitions; keep every raw total in RAM, print only after all timing is done. Case order: one fixed pseudorandom shuffle (seed in
META), printed. RDRAM devices: d0 = [0,2 MiB) ... d3 = [6,8 MiB) (d2, d3 = Expansion Pak). Choose test addresses per device away
from the ROM's code/stack/heap structures where you WRITE; plain reads may target any RDRAM (record the chosen addresses).

Case groups (N = accesses per repetition; pick N so one repetition is 0.2-2 ms):
- A `unc_seq_w{d}`: uncached `lw` (KSEG1) of consecutive words inside one 2 KiB-aligned window, per device. `unc_seq_d{d}`: same
  with uncached 64-bit `ld` (inline asm; confirm the toolchain ABI allows it). `unc_sw_{d}`: uncached `sw` into the ROM's own
  scratch in device d (devices 1-3 at least), ending each repetition with an uncached read-back of the last address so the store
  buffer drains inside the window. These three give the per-access cost an EBUS hidden-bit read/write would pay (EBUS uses
  uncached CPU accesses), so name them clearly.
- B `unc_pair_s{S}_d{d}`: uncached `lw` ping-pong between A and A+S, S in {8, 16, 32, 64, 128, 256, 512, 1K, 2K, 4K, 8K, 16K,
  32K, 64K, 128K, 256K, 512K, 1M} bytes within device d (d0 and d3 at least; all four if the session stays short), plus
  cross-device pairs (A in d1, A+2M in d2; A in d0, A+6M in d3). Prediction basis: same row = hit; same bank, different row =
  miss each access; different bank = both rows stay open.
- C `unc_stride_s{S}_d{d}`: uncached `lw` walk A + i*S, S in {4, 64, 512, 1K, 2K, 4K, 8K, 64K} over enough bytes for N accesses,
  wrapping inside device d (d1 and d3).
- D `row_reg`: after an uncached read of address X in device d (d1, d2, d3; not d0 because code fetch touches d0), read that
  device's RDRAM ROW register (reg 128 at the device's register base, the same base B-P1's discovery finds; use libdragon's
  `rdram_reg_r` convention incl. upper mode for odd indices and the byteswap) and the ADDR_SELECT register. X = A plus one set bit
  k for k = 3..20 (one X per k), then also A itself. Print raw values. Purpose: learn which address bits select bank and row
  directly from the chip. Register reads only, never register writes; set/clear MI upper mode exactly as libdragon does.
- E `cached_fill_{d}`: cold cached line fill, one `lw` per 16 B line, 16 KiB and 64 KiB working sets per device (invalidate the
  range with `data_cache_hit_invalidate` before each repetition, outside the window; working set in memory the CPU only reads).
  Device d0's 64 KiB case is the cross-check against ROM 2 v4 (34.7 MB/s MEASURED-PHYS). Also `cached_fill_stride2k_{d}`: one line
  per 2 KiB.
- F `spdma_{L}_d{d}`: SP DMA RDRAM -> DMEM, L in {1 KiB, 4 KiB}, source in each device, 16 transfers per repetition walking
  contiguous source memory, timed issue -> DMA idle (poll `SP_STATUS` busy/full bits). Same CPU-side code as ROM 2's SP DMA cases
  where possible.
- G `contend_sp{S}_pi{P}`: SP DMA 1 KiB stream from device S (contiguous walk over 512 KiB, timed) while one PI DMA of 256 KiB
  cart -> RDRAM lands in device P, for (S,P) in {(1,1), (1,2), (2,2), (2,1), (3,3), (3,1)}, plus SP-alone and PI-alone controls.
  PI at ROM 2 v5's production DOM1 timing (LAT/PWD/PGS/RLS written separately, true PWD=5); restore the boot values at the end.
  Report SP ticks, PI ticks, and whether the PI DMA was still busy when the SP stream ended. PI destination = 256 KiB-aligned
  buffers in the ROM's own scratch, one per device 1-3 (assert the physical range lies in the intended device). Verify the PI
  bytes with a CRC against the host value (the CRC must be layout-independent; ROM 2 v2 failed on a layout-dependent constant).

Output (USB `debugf`, all after timing): `T64RDGEO,START,...`, `T64RDGEO,META,schema=t64_rdram_geometry_v1,build_id=<git short
sha + source hash>,rom_id=...,seed=...,count_hz=46875000,memory_size=...,expanded=...`, one `T64RDGEO,ADDR,...` line per buffer,
`T64RDGEO,ORDER,...`, one `T64RDGEO,CASE,name=...,n=...,reps=7,t=<7 comma-free raw totals separated by ':'>` line per case,
`T64RDGEO,ROWREG,...` lines, then `T64RDGEO,DONE,status=passed,cases=<k>,crc32=<crc over all CASE/ROWREG lines>`; on any check
failure `T64RDGEO,ERROR,...` then DONE,status=failed. After DONE the ROM idles polling AUX for the host reboot exactly like
`rdram_probe/main.c` (`AUX_IDLE`), with `t64_crash_recovery_install()` first in `main()` and the assertf wrap linked.

## Host side
- Generic runner `scripts/run_rdram_probe_physical.py --rom PATH --expect-sha SHA --done-prefix PREFIX --output DIR
  --wait-lock 300 --session-limit 600`: guard check, `sc64_session(...)`, upload, stream the USB debug log to `DIR/usb_log.txt`
  with host timestamps, stop at `<PREFIX>` / ERROR / AUX_IDLE / timeout, write `DIR/run_meta.json` (ROM sha, start/end UTC and
  PDT, deployer version, host, console id `SC64A9NQ69` if exposed), exit -> session teardown AUX reboot. Works for both ROMs
  (B-P1 prefix `T64RDRAM,DONE`, B-P2 `T64RDGEO,DONE`). Do not run it.
- Verifier `benchmarks/n64/rdram_geometry_probe/verify_capture.py`: strict (META schema, build id = receipt, every case in the
  build's case list present with 7 reps, CRC matches, DONE passed, PI CRC passed) -> summary JSON: per case median/p10/p90 ticks
  per access, ns per access, MB/s where meaningful, and the overhead-subtracted median. Host tests with a synthetic log (also a
  corrupted-CRC and a missing-case log that must fail).
- Builder `scripts/build_rdram_geometry_probe_v1.py` (refuses dirty sources; build into
  `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/build_bp2/`), Ares functional smoke if quick (Ares timing and register
  values are meaningless; record what it shows).
- Session estimate (must be < 600 s) in the receipt.

## Deliverables
Receipt `docs/research_notes/2026-10-20_rdram_probes_build_receipt_v1.md`: commits, both ROM sha256s, the full B-P2 case list
with addresses and N, any deviation from this spec and why, test output, and the exact HIL commands (outputs under
`/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/captures/<session>`). No predictions: I freeze those before the runs.
Git: `bash scripts/check_upstream_main_only.sh` first; shared checkout and index (other workers have dirty files under
`experiments/t64_quality/`: never touch them): `git add` only your files, `git commit -m "..." -- <paths>`, never `git add -A`;
push to main; commit sources before building; verify the STAGED/built copies, not only the repo files.

# Task: decoder VI-mode A/B ROMs (same binary, patched mode word) (from t64-codesign, 2026-10-20)

Owner ask 2026-10-20 14:2x (relayed verbatim by t64-lead): "... Where do we stand on RDRAM testing? I am at the machine and can
perform any resets so risky tests are fine. ..." My plan sent then: one bounded console slot with a VI-off decode A/B and an
RDRAM timing probe. This task builds the VI A/B only (no RI_LATENCY work here).

Repo `/Volumes/NVM/AI Coding Projects/Tensor64`, `main`. **No console access: do not run anything on the SC64/N64, do not take
the SC64 lock, do not run sc64deployer.** Mac builds and host tests only. Shared checkout: commit with `git commit -- <paths>`,
never `git add -A`; never touch `benchmarks/n64/sol7_gemv/`, `experiments/t64_quality/`, `experiments/neural_dream_sculpture/`,
`scripts/sc64_lock.py` (another worker is changing it). Run `scripts/check_upstream_main_only.sh` before starting.

## Why
The e2e decoder never calls display_init, and `sc64aux_reboot()` (`benchmarks/n64/sc64aux.c:342-394`) only masks the VI
interrupt, so each decoder session inherits whatever VI state the previous ROM left: off after our benches, or a running
framebuffer scan after the owner's visualizer. VI DMA reads RDRAM continuously, so it can change ms/token. Questions:
(1) how many ms/token does an active VI scan cost the decoder (the price of showing anything on screen during inference)?
(2) is today's decoder timing exposed to the previous ROM's VI state?

## The hard constraint: identical layout
Today's SOL6 result (`docs/research_notes/2026-10-20_sol6_gemv_ab_results_v1.md` section 5) measured +19.7 ms/token from an
832-byte code shift alone. So the variants must be **one compiled binary**: code, data, bss and heap at identical addresses.
Select the mode with a tagged data word that the builder patches in the ROM image after linking, e.g.
`__attribute__((used)) volatile const struct { uint32_t magic; uint32_t mode; } t64_vi_cfg = { 0x54365649 /*"T6VI"*/, 0 };`
read once at the start of the harness `main()` (after `t64_crash_recovery_install()` and before any timed work), then:
- mode 0 = do nothing (today's behaviour, inherit),
- mode 1 = VI off: VI_CTRL type = 0 (blank, no DMA); cite register + source,
- mode 2 = 320x240 16 bpp NTSC scan, mode 3 = 640x480 32 bpp interlaced NTSC scan: program the VI registers directly (copy
  the exact register values libdragon's display/vi code would use for that mode and cite them) with VI_ORIGIN pointing at an
  existing RDRAM region (e.g. the start of the weights or heap). **No framebuffer allocation and no display_init** (they would
  move the heap); VI only reads, so the screen shows garbage but the DMA cost is real. Mode 3 must read a region of at least
  640x480x4 bytes that exists in RDRAM.
- emit one guest line `T64VI,mode=<n>,ctrl=0x...,origin=0x...,width=...` (USB + SRAM, like the other telemetry) so each capture
  proves which mode ran, and re-read VI_CTRL after the decode and print it too.

## Build
1. Add the word + mode handling to the e2e decoder harness behind a builder flag (e.g. `--vi-mode-word`) so default builds stay
   byte-identical to today; base build = the same SOL5 configuration as the A/B decoder ROM
   (`/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/full_decoder_sol5/`, via `scripts/build_sol5_pipeline_v1.py`;
   reuse its expected.json / host reference: the arithmetic is unchanged).
2. Build once into `/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v1/base/`, then write four patched ROM dirs
   `vi_mode_{0,1,2,3}/` each with the ROM, a copy of the ELF, expected.json/prompts, manifest (base ROM sha256, patch offset,
   patched value, patched ROM sha256) so `scripts/run_sol5_pipeline_v1_physical.py --build <dir>` runs it unchanged (check what
   files it needs). Verify by script that the four ROMs differ from the base **only** in the 4 mode bytes, and that the ELF
   symbol table of every variant is identical (it is one ELF).
3. Host check: `audit_icache_hotset.py` on the ELF (report conflicts; no change expected vs the A/B SOL5 ELF other than the
   few new instructions; report the layout delta vs `full_decoder_sol5` honestly; a delta is fine because all four modes share
   it).
4. Receipt `docs/research_notes/2026-10-20_vi_mode_ab_build_receipt_v1.md`: files, ROM sha256s, patch offset, register values
   with sources, expected VI DMA bandwidth per mode (bytes/s, ANALYTIC), and the exact run commands. Do not write predictions
   of ms/token; I freeze those myself before running.

Stop and report if mode 2/3 needs an allocation or would move any symbol. A herdr receipt to the dispatching Lead
(t64-codesign) when done is authorized.

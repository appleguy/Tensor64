# SOL7-A phase 3: assembled raw-tile RSPQ command and guest numerical gate

**Date:** 2026-10-20 Pacific. **Lane:** H. **Status:** experimental isolated overlay compiled; HOST adapter/oracle PASS; ARES guest numerical gate FAILS/INCONCLUSIVE due RSPQ syncpoint crash; no N64 physical access. Not approved for decoder deployment, performance claims, or SC64 A/B.

## Scoped deliverables

All new sources live in `benchmarks/n64/sol7_gemv/`: `rsp_sol7a_affine_raw_tile.S`, `sol7a_tile_adapter.c/.h`, `sol7a_adapter_host_test.c`, `sol7a_guest_main.c`, `Makefile`, `sol7a_build_guest.sh`, `sol7a_run_host_checks.sh`, `sol7a_ares_smoke.py`.

The RSPQ command **does not yet implement a whole-GEMV in-RSP scale/output epilogue**. It computes one 8-output × 64-column unsigned-nibble raw dot, `raw128 = 128*sum(n*act)`, and writes 8 signed32 results in planar low/high halfwords. The allowed **adapter** uses the supplied activation sum and per-tile Q15 scale to produce `floor((raw128-1024*sum)*S/65536)` exactly, then accumulates into signed32 outputs after checking final range. It is a functional decomposition with potentially large per-tile command/CPU overhead and **not a validated >=1.5x performance candidate**.

Command ID 0, size 16 bytes: a0 packed 256-byte tile, a1 processed 192-byte activations (`even32, hi32, lo32`), a2 planar output physical pointer; all 8B-aligned. The guest creates the packed medium and preprocessing via existing committed `sol7_layout.c/.h`. `main()` begins with `t64_crash_recovery_install()`. The RSPQ command uses an aligned DMEM state region, VU `LUV` loads, `VMUDL` nibble extraction *before* accumulator MAC initialization, and `VMUDN/VMADH/VMADN` followed by `VSAR` and `VADDC/VADD` for low/high halves. DMA inputs and planar output are synchronized by libdragon DMA routines. All instruction-level correctness claims remain unverified on guest hardware.

**REPORTED primary semantics:** SGI/Nintendo *RSP Programmer's Guide*, cover v1.1/interior rev1.0, pp.39/43/48 (issue and load hazards), 96–97 (DMA), 194–195 (LUV), 264–265 (VMADH), 270–271 (VMADN), 277–278 (VMUDL), 281–282 (VMUDN), 315–316 (VSAR). Installed native libdragon `mips64-elf/include/rsp_queue.inc` and `rsp_dma.inc` provide RSPQ command/return and DMA conventions. No private research corpus source files copied.

## HOST verified

- `sh benchmarks/n64/sol7_gemv/sol7a_run_host_checks.sh`, using `cc -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined`: standalone SOL7-A adapter matched **70,528/70,528 row outputs** across 1,232 exhaustive weight/activation/scale trials and 3 randomized trials × all five shapes. The committed SOL7-A original host identity test independently passes its 70,528 rows and 137,984 paired-nibble/activation/scale combinations.
- `sh benchmarks/n64/sol7_gemv/sol7a_build_guest.sh`: linked the RSPQ overlay with native libdragon (HOST). Overlay ELF **text 1,528 B**, data **1,136 B**; verified `Sol7a_RawTile` symbol at RSP IMEM address `0x1288`, saved-state symbol in DMEM at `0x0220`, and RSP instructions in disassembly. These figures include the rspq framework and do not establish a 1:1 instruction scheduling model.
- Latest guest ROM SHA-256: `3204c66acc2c6b9482b1ed9fb9fc3e62b02e9a2ac21080b294928f4a877dc317`; ELF SHA-256 `c2aaada338a26681e9424c16a6c17c0ae6dcdafb47a6625eccd5a7111286dd5c`; overlay ELF SHA-256 `f2f80a1b5c25014e3d7193fc3ea7fd1170bc7d0c7bfffc5d381f20a9b11dfabc`. Generated artifacts under `/Volumes/NVM/AI Agent Runtime/tmp/sol7/guest/`, not Git.
- Native toolchain rooted at `/Volumes/NVM/AI Agent Runtime/tools/n64-toolchain` with MIPS GCC 16.2.0; independent scratch symlink is created/removed by the build script; no secondary checkout.

## ARES run: rejected guest acceptance

**ARES, not physical N64.** Bounded smoke via `sol7a_ares_smoke.py` launched the immutable guest ROM. Emulator log reached `T64BENCH,SOL7A_RSPQ_READY` and `T64BENCH,SOL7A_COMMAND_ENQUEUED,mode=0,scale=1`. It did **not** produce `COMMAND_DONE`, `SOL7A_GUEST_PASS`, or numerical comparisons. Repeated libdragon `RSP CRASH | rsp_queue | rspq_syncpoint_wait` entries showed a 200ms syncpoint wait timeout and PC `0x018` at queue-engine halt/break; RSPQ overlay ID 1 appeared as current, with activation vectors loaded, but guest flow did not complete. An automatic crash-recovery reboot repeated until host-owned Ares child was terminated. This is **not proof of RSP arithmetic correctness** or physical instability. The ambiguity is RSPQ return/syncpoint/DMEM state, guest DMA completion, or an Ares-specific completion model; the current dump cannot distinguish these.

Preserved raw Ares log (private): `/Volumes/NVM/Tensor64-Private/working/sol7_gemv/ares/sol7a_guest_syncpoint_failure_20261020.log` SHA-256 `b728dc6458efe6db52cf4be7ae1130a4a74da088dc6db32ada5aa42398bfd3d0`. Working copy `/Volumes/NVM/AI Agent Runtime/tmp/sol7/ares_guest/sol7a_guest.log`. **Do not relabel this as 44 passed cases; zero of 44 were verified.** No physical SC64 session was requested or acquired.

## Static issue ceilings and prediction preservation

**ANALYTIC:** Previously frozen SOL7-A in commit `2f9bac5` forecasts body throughput (MMAC/s) 135.0 [112,157], 136.2 [113,158], 132.8 [110,155], 137.9 [114,159] for 512×512, 1024×512, 512×1024, 8192×128. Existing SOL7-A optimistic schedule = **200 RSP issue cycles / 512 scalar MACs**, giving an ideal upper bound of **160 MMAC/s with zero additional waits**. SOL7-B commit `50035f3` freezes 137 [115,160], 139 [116,162], 132 [109,157], 140 [115,167]; its optimistic 188-cycle schedule caps at **170.2 MMAC/s**. The target 1.5× historical SOL5 120.662 MMAC/s equals 180.993 MMAC/s and requires <=176.8 wall-equivalent cycles per tile. Both current schedules miss that budget before residual overhead. No current console measurements justify revising either preregistration.

A conditional arithmetic lower bound for SOL7-A's four 8-pair miniblocks: each miniblock requires at least eight VU nibble extracts plus 24 VU pair-product issues and two VSAR exports. Four miniblocks therefore have >=136 non-overlappable VU issue slots even before 32-bit carry aggregation and scale/output work. This does not establish impossibility of 1.5× for other layouts or an optimized epilogue.

## Next bounded increment

1. Isolate **RSPQ command return/syncpoint** against a return-only overlay and a one-load/no-math overlay, using separate Ares ROM variants and independent markers. Compare RSPQ PC/SP_STATUS and command queue with accepted libdragon known-good overlay (without touching its files). The Ares crash is a blocking gate, not a green light to go physical.
2. Only after guest command completion, test `LUV` lane mapping and `VMUDL/VMUDN/VMADH/VMADN/VSAR/VCO` numerical traces against an independent signed48 oracle including max positive/negative intermediate and cross-word carries, and the 44-case guest canary.
3. Once guest exactness is independently verified, evaluate whether batching several tiles per RSPQ command and keeping the Q6 epilogue on RSP can compete with SOL5. Preserve existing frozen predictions, and do not infer performance from Ares.
4. Any eventual real-console test requires the shared `sc64_session`, <=15-minute reservation, mandatory guest crash-recovery hook, raw private capture and no retry after crash/AUX silence. **Nothing physical was attempted in this increment.**

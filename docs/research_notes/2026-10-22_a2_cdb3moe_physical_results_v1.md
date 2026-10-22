# A2 CDB3-MoE phase 2: pre-physical build and gate results (2026-10-22)

**Status:** PRE-PHYSICAL / R3 PASS. **There are zero A2 MEASURED-PHYS results.** No console reservation, uploads, resets, runs or captures. The name of this note is the owner-requested final reporting path, not an assertion of physical success. Do not score SIM until strict sessions exist.

## Provenance and builds

Agent branch `agent/a2-cdb3moe` in the sole authorized isolated worktree, based on `origin/main` 6a61cf2. No push. Phase-1 frozen probes from commit 4cfe72b and A2 SIM table 8dffd75 are unchanged. Full host-build receipts are in `2026-10-22_a2_cdb3moe_build_receipts_v1.json`; ROMs, ELFs, host oracles, test logs and manifests remain in Tensor64-Private, not Git.

| Variant | ROM bytes (HOST-BUILD) | ROM SHA-256 | RDRAM receipt **estimate**, not high-water | Host oracle |
|---|---:|---|---:|---|
| P1 synthetic top-1 E10 S704 F640 | 60,997,632 | dad256bdf310c8cfc5ab8b37065dbb34da955c7fdda2595d03bd53fad178526b | 7,274,592 B | 4 tokens produced, PASS |
| P2 FP32-router top-1 E10 S704 F640 | 60,997,632 | 0904880435506fc91d1ab0c9fe0bb48cdd0f2973c80a5542a96b1714d51de83c | 7,479,392 B | 4 tokens produced, PASS |

Both are HOST-BUILD evidence. The conservative build-estimated RDRAM footprints are under the 8,357,228 B stretch limit, but they do **not** measure true console high-water; Phase 1's ANALYTIC real-CDB3-plus-router estimate remains 8,323,056 B with only 34,172 B margin. In both variants the I-cache alias and hotset gates passed. `main()` calls `t64_crash_recovery_install()` first, and `crash_recovery.o` plus `sc64aux.o` are linked.

**R4 image arithmetic:** From the actual builder and group directory, one expert record is **495,360 B**, not the previously assumed 522,240 B. P1/P2 ROM images 60,997,632 B leave **6,111,232 B** of 64 MiB SDRAM; E11 would add 10 x 495,360 = 4,953,600 B, giving a **65,951,232 B** image with **1,157,632 B** spare (**ANALYTIC**, not a built E11 ROM). Keep the frozen E10 shape.

## Review fixes and gate status

- **R1:** FP32 routing checks initialization, layers and expert-count inputs; invalid shape returns failure rather than silently retaining stale routes. Host negative tests PASS. Guest reports `e_step` failure; strict console behavior untested.
- **R2:** FP32 router weights/initialization now have one shared-linkage definition in the staged decoder core, not per-translation-unit header state. Initialization occurs before prefill and timed decode. P2 host oracle PASS. The initial failed P2 build is preserved at `build_p2_v1`.
- **R3 PASS (HOST-BUILD):** Compared to current `origin/main` at 529d2b2, not older pre-SOL10 references. All five legacy variants: current-main `expected.json` and patched-builder `expected.json` byte-identical. ROM differences strictly classified by `classify_binary_rom` as ROM_BUILD_ID / embedded absolute paths, path lengths equal. Dense g3l2 50 bytes/36 ranges; dense g4l2 52 bytes/35 ranges; real g5l2 56 bytes/39 ranges; MoE-8 72 bytes/19 ranges; MoE-14 72 bytes/19 ranges. Complete SHA-256, locations and classified ranges: `2026-10-22_a2_cdb3moe_r3_legacy_compare_v1.json`. The original pre-A2 MoE header is staged verbatim for legacy E8/E14 because shifted C header line numbers changed ROM line metadata. These are HOST-BUILD comparisons, not physical measurements.
- **R5:** The graphics default-off main.c staging is byte-identical to the SOL10 pinned reference; all five `scripts.test_graphics_vi_off_builder_v1` tests PASS. A2-only source regions are stripped in default mode.
- **Host test bundle:** 40 tests PASS (A2 negative routes, legacy compact layout, x5v6, graphics). Original F672 alignment remains legal in legacy E8/E14; new aligned F640 restriction applies only to A2 E10.

## Frozen timing expectations (SIM, **not actual console measurements**)

For `p5_sd8_hold_steady`, P1 **956.52 ms/token** SIM band [955.32, 958.52] and P2 **958.90 ms/token** SIM band [957.02, 962.61], frozen at 8dffd75. Neither has been scored against hardware. P3 top-2 stays deferred pending a compressed router.

## Next: physical sessions after completed R3

R3 passed against current main. Rebuild both variants at final source SHA, run 3 strict `sc64_session` sessions per variant under `sc64_reserve --who chatgpt-fbea`, keep all failed runs, park/release, score without refitting. All raw captures must go under `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/captures/`.

**No A2 physical session or physical score exists yet.**


## R3 accepted increment: final A2 host-build receipts (HOST-BUILD)

Against the clean isolated worktree after the R3 fix, final P1 and P2 generated full four-token oracles and passed the I-cache alias/hotset gates. The reference and modified legacy builders were compared with equal-length absolute paths and classify_binary_rom; **all five expected.json byte-identical and all five ROMs strictly classified**.

| Variant | HOST-BUILD ROM SHA-256 | Image B | RDRAM conservative receipt estimate B |
|---|---|---:|---:|
| P1 synthetic E10 | `db77a20337af023856d9f85a159f4068a12e9f398a170c3eac9aa64044ef1b2a` | 60,997,632 | 7,274,592 |
| P2 FP32 E10 | `346d77602a3bb3e7e900588b4ca89373d62d206b0f32d2f2a49943e63d090218` | 60,997,632 | 7,479,392 |

The 8,357,228 B memory cutoff must be applied to **MEASURED-PHYS** `strict.json` case high-water during each physical run; these build estimates alone cannot establish physical RAM feasibility. The frozen P1/P2 SIM times remain unchanged. **There are zero physical sessions and no physical performance scores** in this increment. Next work is the reserved 3+3 strict physical sessions, followed by per-session RAM/high-water, timing and frozen-table scoring, with parked and released SC64.

# A2 CDB3-MoE phase 2: pre-physical build and gate results (2026-10-22)

**Status:** PRE-PHYSICAL / R3 BLOCKED. **There are zero A2 MEASURED-PHYS results.** No console reservation, uploads, resets, runs or captures. The name of this note is the owner-requested final reporting path, not an assertion of physical success. Do not score SIM until strict sessions exist.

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
- **R3 PARTIAL/STOP:** Legacy dense g3l2 and g4l2 rebuilt `expected.json` match SOL10 stand-in baselines byte-for-byte (SHA256 `bfd6c55dc5cc7e72e8cf861511fd7f27ff90199efa113fa0693515c47a4ae978`, `c044027c84ae9343801c488c4f90e36e1a264bc72c3689c441446befad53011d`). Dense g5l2 and MoE8/14 preserve their shared oracle results, but historical refs use **two** cases and the current SOL10 builder emits **three**, changing expected.json. Old MoE8 SHA256 `77e860c0029cdafe80681aa5fcbc9cfe577badca7dd79ab91084b48ae54d29cc`; rebuilt `e1e8c50b5ea2652c4053095e85bfdb331f0b0aaa162ffc47980b1eebc40e8241`. Old MoE14 SHA256 `0a6e01918e04105ce37cd634de488bf795c38f705ec6557fbaba356658e2c691`; rebuilt `f009bd494ce51d2e1314627db6522f6875caf9b8edaec65dac99ea2d56f6e052`. **No successful full R3 ROM-byte-only-build-id classification yet.** Match case sets and path lengths; if still impossible, provide A2-only builder/receipt path before console.
- **R5:** The graphics default-off main.c staging is byte-identical to the SOL10 pinned reference; all five `scripts.test_graphics_vi_off_builder_v1` tests PASS. A2-only source regions are stripped in default mode.
- **Host test bundle:** 40 tests PASS (A2 negative routes, legacy compact layout, x5v6, graphics). Original F672 alignment remains legal in legacy E8/E14; new aligned F640 restriction applies only to A2 E10.

## Frozen timing expectations (SIM, **not actual console measurements**)

For `p5_sd8_hold_steady`, P1 **956.52 ms/token** SIM band [955.32, 958.52] and P2 **958.90 ms/token** SIM band [957.02, 962.61], frozen at 8dffd75. Neither has been scored against hardware. P3 top-2 stays deferred pending a compressed router.

## Next decision / unblocking R3

Complete byte-level legacy gate on **matching case sets and absolute path lengths**, using `classify_binary_rom` and corresponding old/new source paths. If no exact legacy baseline matches the SOL10 3-case output, isolate A2 in its own builder/receipt rather than editing old expectation files. After the gate, rebuild both variants at final source SHA, run 3 strict `sc64_session` sessions per variant under `sc64_reserve --who chatgpt-fbea`, keep all failed runs, park/release, score without refitting. All raw captures must go under `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/captures/`.

**No A2 physical session or physical score exists yet.**

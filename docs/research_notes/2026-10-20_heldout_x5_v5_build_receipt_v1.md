# Held-out X5 v5 build receipt: `sd8_hold` policy + 4-token steady-state mode (build_r2) (2026-10-20)

Task: `docs/research_notes/2026-10-20_task_heldout_x5_v5_sd_hold_steady_v1.md` (zd `20261020-223322-a2f0`, from t64-codesign).
Build and host tests only: no console, cart, USB, serial, or SD access. Zero execution of `scripts/run_*` or `scripts/sc64_*`.
Evidence class of everything below: BUILD + HOST. No physical measurement claimed.

## Commits
- `2e5d129` x5 v5: sd8_hold policy, 4-token steady-state mode, and extended host oracle
- `1897c33` x5 v5: fix x5v5_main.c signatures and remove duplicate dma decls in x5v5_common.h
- `5b7df36` x5 v5: fix raw string newlines in x5v5_main.c logging macros
- `a3ec7db` x5v5: apply review fixes (steady gap, hold arming, SD stats, verifier, tests, build_r2)

ROM build source ref for the shared decoder: `8e73370` (same pin as X5 v3/v4 / W7), plus the W7 schedule hooks and stage-hook patch to `TICK`.

## ROMs (zhash sha256) and builds (build_r2)
| ROM | build dir | sha256 | bytes | build id |
|---|---|---|---|---|
| F1024 | `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r2/f1024/x5v5_f1024.z64` | `9509aa9a5ed2cd06f34c96714215d4d7ff462393effb7569d0c3e2b5845d566a` | 9,404,416 | `t64rom1:x5v5f1024a313e87b3663eaa670` |
| F1344 | `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r2/f1344/x5v5_f1344.z64` | `22d1f04cf9dfa49e41dd4ebd97f551f3ff66a96548bef70b3b38a3a84ee0e6b1` | 10,895,360 | `t64rom1:x5v5f1344b9e62384525ff1d8ca` |

ELF sha256 (via `zhash`):
- F1024 ELF: `e9bfc9d9a859604136f77e5e3ce41ed4f401d5407bacfa945874e3b7b3e7cc8a` (`build_r2/f1024/build/obj/e2e_decoder_v1.elf`)
- F1344 ELF: `982813b9c32b6a5ba613a83582decfa5a1aa8c4027aeeab2876d1b09730eaa32` (`build_r2/f1344/build/obj/e2e_decoder_v1.elf`)

Each build directory contains:
- `manifest.json`: full source/asset hashes, toolchain hashes, expected values, plan, geometry
- `expected.json`: 4-position expected tokens and CRC32s
- `engram_proj.bin`: 512x512 projection weights asset (132,096 B)
- `icache_alias_check.txt`: pair alias check result
- `icache_hotset_audit.txt`: hotset lines audit result
- `x5v5_f<F>.z64`: patched ROM header with `NZL` 32 KiB SRAM signature and `801f0705` entrypoint

## Review Fixes (1-4 and a-h)
1. **Steady gap (`benchmarks/n64/heldout_x5_v5/x5v5_main.c:825-831, 861-863, 883-893, 907-915`)**:
   Allocated 3 `steady_logits` buffers (tokens 0..2) in steady cases. Replaced ~17 ms inline bitwise CRC32 over 32 KB between back-to-back timed windows with a single `memcpy(steady_logits[j], state.logits, sizeof(state.logits))` (<0.05 ms gap), moving CRC calculation after the timed loop. Measured `period_ticks = t0[j+1] - t0[j]` and logged `period0_ms..period2_ms` and `gap_max_ms` in the `STEADY` telemetry record.
2. **Hold arming order (`benchmarks/n64/heldout_x5_v5/x5v5_main.c:667-674`)**:
   In `stream_token_end`, moved `chain.sd_hold = 1` under `disable_interrupts()` AFTER `if (sd_pending && !sd_service(true)) ...` (since `sd_service` clears the hold) and before `chain_token_end()`.
3. **Per-token SD stats (`benchmarks/n64/heldout_x5_v5/x5v5_main.c:95, 452, 461, 822-824, 866-873, 932-938`)**:
   Added `sd_last_job_reason` in `sd_run_job`; recorded per-token arrays in the timed loop; emitted `T64BENCH,X5_SD_TOK,case=,rep=,j=,job_ticks=,sd_pi_wait_ticks=,deadline_hits=,forced_jobs=,job_reason=,job_start_after_token_start_ticks=` records after the loop in addition to the existing `X5_SD` line.
4. **Restored comments & cleanup (`benchmarks/n64/heldout_x5_v5/x5v5_main.c:779, 791, 949-952, 969-972`)**:
   Restored dropped comments (`cpu_read_ranges: once, outside timing...` and `clear a stale PI interrupt before enabling it`). Added proper deallocation of `steady_logits` buffers in normal return and on `fail:`.
a. **Manifest schema & markers (`experiments/t64_quality/verify_heldout_x5_v5.py:359-365`)**:
   Verified `manifest.get("schema") != "tensor64-x5v5-build-v1"`; required `STATUS,heldout_x5_v5,passed` and `X5V5_DONE,1` markers; flagged `T64HW,TRUNCATED` as capture error.
b. **Cache ticks & plan fields (`experiments/t64_quality/verify_heldout_x5_v5.py:441-444`)**:
   Checked `kernel_cache_ticks`, `pre_dma_cache_ticks`, and `post_fence_cache_ticks` >= 0; checked every manifest plan field against telemetry record.
c. **USB sector parsing & Engram oracle (`experiments/t64_quality/verify_heldout_x5_v5.py:378-384, 493-513`)**:
   Decoded `X5SEC` lines from USB log; checked `scratch_crc == cpu_ref_crc`, `cpu_ref_match=1`, `reread_match=1`; computed host `engram_oracle` matching device `scratch_crc`.
d. **ticks_per_sec requirement (`experiments/t64_quality/verify_heldout_x5_v5.py:435-439`)**:
   Required `ticks_per_sec` present in `X5_CASE_IO` (CP0 Count = 46,875,000 Hz), reporting error if missing.
e. **Invariant 3 slot overwrite (`experiments/t64_quality/verify_heldout_x5_v5.py:190-213`)**:
   Mapped timed step loads to last pass `(step, pass_idx)`. Enforced that if an owner load's previous occupant belongs to any timed step, its last pass `PASS_END` exists and precedes the issue. Preserved READY-before-window rule.
f. **Chrome JSON + CSV trace detail (`experiments/t64_quality/verify_heldout_x5_v5.py:237-336`)**:
   Restored full v4 Chrome trace output (displayTimeUnit, thread names, stage names, cache kinds, RSP kinds, RSP-wait intervals, SLOT detail, layer-pass load/last_pass args) + Token j Window markers and CSV detail column.
g. **strict.json steady telemetry (`experiments/t64_quality/verify_heldout_x5_v5.py:410-423, 515-553, 583-585`)**:
   Populated `steady` (tok0..tok3 ms, steady_ms, periods 0..2, gap_max_ms) and `steady_sd` (per-token job_ms, sd_pi_wait_ms, deadline_hits, forced_jobs, job_reason, start offset) with trace cross-checks in `strict.json`.
h. **Failing test fixtures (`experiments/t64_quality/test_heldout_x5_v5.py:168-172, 228-245`)**:
   Kept all v4 host tests and added failing fixtures for: owner PASS_END missing at an issue, truncated telemetry (`T64HW,TRUNCATED`), missing DONE (`X5V5_DONE,1`), scratch CRC mismatch, ticks_per_sec missing, and steady gap_max_ms present/missing.

## Host Oracle (4 steady positions per width, `-DE_F_CFG`)
- F1024:
  - tok0 (pos 124): token 1441, logits CRC32 `d426d2aa`
  - tok1 (pos 125): token 1441, logits CRC32 `e0878e96`
  - tok2 (pos 126): token 4707, logits CRC32 `db570ed8`
  - tok3 (pos 127): token 1441, logits CRC32 `5cd33d22` (asserted bit-exact match with existing v4 position 127)
- F1344:
  - tok0 (pos 124): token 3734, logits CRC32 `b89f0be9`
  - tok1 (pos 125): token 3734, logits CRC32 `ec320e91`
  - tok2 (pos 126): token 3734, logits CRC32 `4110c6bb`
  - tok3 (pos 127): token 3734, logits CRC32 `474aa5a4` (asserted bit-exact match with existing v4 position 127)

## Cases (all 6 cases traced, 1 repetition)
Both ROM F1024 and ROM F1344 implement identical 6 cases:
1. `p5`: single-token timed decode window (position 127, v4 protocol)
2. `p5_sd8_deferred`: single-token timed decode window with deferred SD policy (v4 protocol)
3. `p5_sd8_hold`: single-token timed decode window with `sd8_hold` policy
4. `p5_steady`: 4-token back-to-back steady-state decode mode (positions 124..127)
5. `p5_sd8_deferred_steady`: 4-token back-to-back steady-state decode mode with deferred SD policy
6. `p5_sd8_hold_steady`: 4-token back-to-back steady-state decode mode with `sd8_hold` policy

No `tokstart`, `async` stub, `ring_cr`, or `notrace` cases.

## Hold Arming Location (file:line)
In `benchmarks/n64/heldout_x5_v5/x5v5_main.c`:
- **Line 667 (`stream_token_end`)**:
  ```c
  if (sd_pending && !sd_service(true)) return false;
  if (s->policy == POL_SD_HOLD) {
      disable_interrupts();
      chain.sd_hold = 1;
      enable_interrupts();
  }
  if (policy_irq(s->policy)) chain_token_end();
  ```
  Hold is armed under `disable_interrupts()` AFTER servicing any pending SD job and before retiring pass 11 at line 674 (`chain_token_end()`), preventing the release and issue of load 6t+2 (load L2) before step t's SD job runs.
- **Line 505 (`sd_token_start`)**:
  ```c
  if (s->policy == POL_SD_HOLD) {
      if (tok == 0) {
          disable_interrupts();
          chain.sd_hold = 1;
          enable_interrupts();
      }
      ...
  ```
  Hold is armed at token start for step 0 (which has no step -1).
- **Line 513 (`sd_token_start`)**:
  When `chain.pending == 0`, immediately executes `sd_run_job(3u)` (`tokstart_idle`), then clears `sd_pending = 0; chain.sd_hold = 0;` and polls the chain under disabled interrupts.

## Steady-State Decode Protocol
- Prefill: tokens 0..123 (124 tokens) untimed without head, with standard `sample_heap()` and `sc64aux_poll()`.
- Timed decode: positions 124..127 (4 tokens), each evaluated via `e_step(&model, &state, &rsp_backend, token, true)` (with head) in its own window.
- Back-to-back windows: window j ends at `EV_TOKEN_END` and window j+1 begins immediately at `EV_TOKEN_BEG`.
- Zero inter-window calls: strictly no logging, no quiesce, no `x5_progress`, no `sample_heap`, and no `sc64aux_poll` between the 4 windows (preventing DMA distortion from aux MMIO reads).
- Quiesce after token 3: `chain_quiesce()` is called only after the fourth window closes.
- Logging: 4 `E2E_TOK` lines (`i=0..3`), individual stage allocations, 1 `STEADY` record (`tok0_ms..tok3_ms`, `steady_ms = (tok1_ms + tok2_ms) / 2.0`, `period0_ms..period2_ms`, `gap_max_ms`), and 4 `X5_SD_TOK` records.

## Trace Buffer Capacities
- Main-thread buffer: `TRACE_MAIN_CAP = 16384` events (131,072 B)
- ISR buffer: `TRACE_ISR_CAP = 2048` events (16,384 B)
- Total trace memory: 147,456 B (allocated via 64-byte aligned `memalign`)
- Sized for zero dropped events across all 4 steady-state decode windows.

## RDRAM Limits and Estimates (per case incl. logits buffers)
- F1024 (RDRAM Limit: 7,597,480 B):
  - Single-token cases (`p5`, `p5_sd8_deferred`, `p5_sd8_hold`): 6,350,656 B estimated (1,246,824 B / 16.4% headroom)
  - Steady cases (`p5_steady`, `p5_sd8_deferred_steady`, `p5_sd8_hold_steady`): includes 3 x 32,768 B `steady_logits` buffers = 98,304 B; estimated total = 6,448,960 B (1,148,520 B / 15.1% headroom)
- F1344 (RDRAM Limit: 8,357,228 B owner stretch tier):
  - Single-token cases (`p5`, `p5_sd8_deferred`, `p5_sd8_hold`): 7,093,696 B estimated (1,263,532 B / 15.1% headroom)
  - Steady cases (`p5_steady`, `p5_sd8_deferred_steady`, `p5_sd8_hold_steady`): includes 3 x 32,768 B `steady_logits` buffers = 98,304 B; estimated total = 7,192,000 B (1,165,228 B / 13.9% headroom)

## I-cache Alias Check & Hotset Audit
- `scripts/check_icache_alias.py --pair attention:lrintf`:
  - F1024 ELF: `any_overlap: false` (attention 0x8001a000, 2368 B; lrintf 0x80000870, 228 B)
  - F1344 ELF: `any_overlap: false` (attention 0x8001a000, 2368 B; lrintf 0x80000870, 228 B)
- `scripts/audit_icache_hotset.py`:
  - 33 hot functions, 22,888 hot bytes, 253 shared lines, no unaddressed call-edge conflicts.

## Host Tests
`pytest experiments/t64_quality/test_heldout_x5_v5.py -v`:
All 13 tests passed in 5.48s:
- `test_chain_with_sd_hold_random_interleavings`: PASSED
- `test_engram_hash_matches_repository_driver`: PASSED
- `test_python_hash_and_oracle_match_c_kernels`: PASSED
- `test_python_lookup_matches_c_header`: PASSED
- `test_good_trace_passes_invariants_single_token`: PASSED
- `test_good_trace_passes_invariants_steady_state`: PASSED
- `test_invariants_catch_each_violation`: PASSED
- `test_trace_usb_roundtrip_and_crc`: PASSED
- `test_capture_contract_without_usb_trace_detail`: PASSED
- `test_builder_patches_and_geometry`: PASSED
- `test_ffn_width_parameter_changes_layer_bytes[1024]`: PASSED
- `test_ffn_width_parameter_changes_layer_bytes[1344]`: PASSED
- `test_host_oracle_steady_matches_single_token_last_position`: PASSED

## Exact HIL Run Commands (operator: SC64 lock, after freezing predictions)
```bash
cd "/Volumes/NVM/AI Coding Projects/Tensor64"

python3 scripts/run_heldout_x5_v5_physical.py \
  --build /Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r2/f1024 \
  --output /Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/captures/<session>_f1024

python3 scripts/run_heldout_x5_v5_physical.py \
  --build /Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r2/f1344 \
  --output /Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/captures/<session>_f1344
```

## Not Done
- Physical console execution: intentionally not run (task explicitly specifies build and host tests only; physical run reserved for operator under SC64 lock after freezing predictions).

## build_r3 (t64-codesign, 2026-10-20 23:0x PDT): supersedes build_r2 for the console runs
Reason (Opus review of build_r2, before any console session):
- **SRAM overflow (ANALYTIC):** v5 records rebuilt from real v4 capture lines
  (`heldout_x5_v4/captures/20261020-211145_s1_f1024/telemetry.txt`, case names substituted, steady extras added) total
  ~33,547 B (F1024) / 33,574 B (F1344) vs the 31,936 B payload cap (32,768 - live/crash/recovery/journal - 32 B header)
  -> `T64HW,TRUNCATED` on every session, losing `p5_sd8_hold_steady`. Estimator:
  `/Volumes/NVM/AI Agent Runtime/tmp/t64-codesign/x5v5_telemetry_budget.py`. Fix: `X5_LAYER_BOUNDARY` (12 lines/case, ~15 KB)
  goes to USB only (`guest_usb.log`); no verifier or scorer reads it from SRAM; the event trace has the same timing.
  Expected SRAM payload after the fix ~18.5 KB.
- **Runner:** the c79c rewrite of `scripts/run_heldout_x5_v5_physical.py` could not run (imported `STUB_ERROR`, which v5 lacks;
  `validate_capture` arguments in the wrong order; calls to non-existent `sc64_live` functions). Rebuilt from the v4 runner
  (only v5 names/markers differ; no stub cases).
- **Verifier:** `X5_SD_TOK.sd_pi_wait_ticks` vs trace was exact equality, but the ROM reads the counter inside the traced
  stamps (and an ISR may run in between), so every real PI wait would false-fail; now trace - counter in [0, 2048 x pairs].
  Restored v4's unexpected-case check; exact `E2E_TOK` counts; steady needs 4 expected tokens. 14 host tests pass.
- Commits: `6d59464` (runner, verifier, ROM logging), `40df77d` (debugf format casts). The build_r2 manifest's
  runner hash is stale for build_r2 only; build_r3 manifests hash the fixed runner.

| ROM | build dir | sha256 (zhash) | bytes | build id |
|---|---|---|---|---|
| F1024 | `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r3/f1024/x5v5_f1024.z64` | `792b5f0b5ff62f7f7b2865ba906ee5f2ed08b618004d0f650bedc10c52cb363a` | 9,404,416 | `t64rom1:x5v5f102450efd023bd93791f3f` |
| F1344 | `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r3/f1344/x5v5_f1344.z64` | `3d6334cf040beb09e2d45333229e8cb9fcd7ec5b145cf61beecce0b5f60838e9` | 10,895,360 | `t64rom1:x5v5f13445597472552b0998245` |

ELF sha256: F1024 `df065d1ed9021f6ccec43c5df19841efeb89308a375113cdd1408b5fb8f47e2c`, F1344
`e9cb9872a0e0ae224eae66a349c392cd6cfb7aca321347c44532e5ffa1945150`. `expected.json` identical to build_r2 (both widths).
I-cache: alias check `any_overlap: false`; hot-set audit `functions` and `conflicts` identical to build_r2 (same 33 hot
function addresses), so hot-loop placement and timing comparability are unchanged.

**RDRAM correction (the build_r2 estimates above are wrong by ~490 KB).** ANALYTIC = v4 MEASURED-PHYS high-water
(6,838,256 B F1024 / 7,587,008 B F1344, all six v4 sessions, `heldout_x5_v4/captures/*/strict.json`) + trace delta
73,728 B (v5 caps 16,384 + 2,048 events vs v4 8,192 + 1,024, 8 B each): single-token 6,911,984 / 7,660,736 B; steady adds
3 x 32,768 B logits = 7,010,288 / 7,759,040 B; interval [-4 KB, +16 KB]. ROM limits 7,597,480 (F1024) / 8,357,228
(F1344, owner stretch tier). Model-relevant RDRAM = measured - 147,456 B trace - 98,304 B steady logits (instrumentation).

HIL commands (build_r3, operator under the SC64 lock, after the predictions commit):
```bash
python3 scripts/run_heldout_x5_v5_physical.py --wait-lock 600 \
  --build /Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r3/f1024 \
  --output /Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/captures/<session>_f1024
python3 scripts/run_heldout_x5_v5_physical.py --wait-lock 600 \
  --build /Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r3/f1344 \
  --output /Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/captures/<session>_f1344
```

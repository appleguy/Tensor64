# Held-out X5 v5 build receipt: `sd8_hold` policy + 4-token steady-state mode (2026-10-20)

Task: `docs/research_notes/2026-10-20_task_heldout_x5_v5_sd_hold_steady_v1.md` (zd `20261020-215403-c79c`, from t64-codesign).
Build and host tests only: no console, cart, USB, serial, or SD access. Zero execution of `scripts/run_*` or `scripts/sc64_*`.
Evidence class of everything below: BUILD + HOST. No physical measurement claimed.

## Commits
- `2e5d129` x5 v5: sd8_hold policy, 4-token steady-state mode, and extended host oracle
- `1897c33` x5 v5: fix x5v5_main.c signatures and remove duplicate dma decls in x5v5_common.h
- `5b7df36` x5 v5: fix raw string newlines in x5v5_main.c logging macros

ROM build source ref for the shared decoder: `8e73370` (same pin as X5 v3/v4 / W7), plus the W7 schedule hooks and stage-hook patch to `TICK`.

## ROMs (zhash sha256) and builds
| ROM | build dir | sha256 | bytes | build id |
|---|---|---|---|---|
| F1024 | `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r1/f1024/x5v5_f1024.z64` | `067760d0c50bb178e8fa6b0fefc6b658fd7df788f130cf4d8b00310ac4872d59` | 9,404,416 | `t64rom1:x5v5f1024ac4105a2788633e2a1` |
| F1344 | `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r1/f1344/x5v5_f1344.z64` | `437062d71240e419cd77cd23ba857ca082092452f9753110b6dedf98181f7c85` | 10,895,360 | `t64rom1:x5v5f1344a9fd0c1d1c2fb0b017` |

ELF sha256:
- F1024: `2e94479c50ac3822cf2ae449e1be7f9f8eb85e287249f8002fb2d403f006f8af`
- F1344: `8e7fe760a72a4349d8a9ec16e02a47fc75903b3b38932fbc651bcc79bfae17f4`

Each build directory contains:
- `manifest.json`: full source/asset hashes, toolchain hashes, expected values, plan, geometry
- `expected.json`: 4-position expected tokens and CRC32s
- `engram_proj.bin`: 512x512 projection weights asset (132,096 B)
- `icache_alias_check.txt`: pair alias check result
- `icache_hotset_audit.txt`: hotset lines audit result
- `x5v5_f<F>.z64`: patched ROM header with `NZL` 32 KiB SRAM signature and `801f0705` entrypoint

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
  if (s->policy == POL_SD_HOLD) {
      disable_interrupts();
      chain.sd_hold = 1;
      enable_interrupts();
  }
  ```
  Hold is armed under `disable_interrupts()` before retiring pass 11 at line 671 (`chain_token_end()`), preventing the release and issue of load 6t+2 (load L2) before step t's SD job runs.
- **Line 504 (`sd_token_start`)**:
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
- **Line 512 (`sd_token_start`)**:
  When `chain.pending == 0`, immediately executes `sd_run_job(3u)` (`tokstart_idle`), then clears `sd_pending = 0; chain.sd_hold = 0;` and polls the chain under disabled interrupts.

## Steady-State Decode Protocol
- Prefill: tokens 0..123 (124 tokens) untimed without head, with standard `sample_heap()` and `sc64aux_poll()`.
- Timed decode: positions 124..127 (4 tokens), each evaluated via `e_step(&model, &state, &rsp_backend, token, true)` (with head) in its own window.
- Back-to-back windows: window j ends at `EV_TOKEN_END` and window j+1 begins immediately at `EV_TOKEN_BEG`.
- Zero inter-window calls: strictly no logging, no quiesce, no `x5_progress`, no `sample_heap`, and no `sc64aux_poll` between the 4 windows (preventing DMA distortion from aux MMIO reads).
- Quiesce after token 3: `chain_quiesce()` is called only after the fourth window closes.
- Logging: 4 `E2E_TOK` lines (`i=0..3`), individual stage allocations, and 1 `STEADY` record (`tok0_ms..tok3_ms`, `steady_ms = (tok1_ms + tok2_ms) / 2.0`).

## Trace Buffer Capacities
- Main-thread buffer: `TRACE_MAIN_CAP = 16384` events (131,072 B)
- ISR buffer: `TRACE_ISR_CAP = 2048` events (16,384 B)
- Total trace memory: 147,456 B (allocated via 64-byte aligned `memalign`)
- Sized for zero dropped events across all 4 steady-state decode windows.

## RDRAM Limits and Estimates
- F1024:
  - RDRAM Limit: 7,597,480 B
  - Estimated: 6,350,656 B
  - Headroom: 1,246,824 B (16.4% safety margin)
- F1344:
  - RDRAM Limit: 8,357,228 B (owner stretch tier)
  - Estimated: 7,093,696 B
  - Headroom: 1,263,532 B (15.1% safety margin)

## I-cache Alias Check & Hotset Audit
- `scripts/check_icache_alias.py --pair attention:lrintf`:
  - F1024 ELF: `any_overlap: false` (attention 0x8001a000, 2368 B; lrintf 0x80000870, 228 B)
  - F1344 ELF: `any_overlap: false` (attention 0x8001a000, 2368 B; lrintf 0x80000870, 228 B)
- `scripts/audit_icache_hotset.py`:
  - 33 hot functions, 22,888 hot bytes, 253 shared lines, no unaddressed call-edge conflicts.

## Host Tests
`pytest experiments/t64_quality/test_heldout_x5_v5.py -v`:
All 13 tests passed:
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
  --build /Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r1/f1024 \
  --output /Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/captures/<session>_f1024

python3 scripts/run_heldout_x5_v5_physical.py \
  --build /Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r1/f1344 \
  --output /Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/captures/<session>_f1344
```

## Not Done
- Physical console execution: intentionally not run (task explicitly specifies build and host tests only; physical run reserved for operator under SC64 lock after freezing predictions).

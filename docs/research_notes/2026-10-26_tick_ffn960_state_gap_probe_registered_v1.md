# Tick FFN960 state-gap cache-index probe preregistration

Registered at 12:51 AM PDT on 2026-10-26, before either matching state-gap ROM was built. No new console timing was read for this registration.

## Question and fixed comparison

At fixed G5 × 2 layers × R2, F960, `p5_steady`, real Engram build, and fast PI, does changing only the unused `e_state` gap after `gate[E_F]` change the measured CPU-stage vector in the direction predicted by the VR4300 D-cache index model? Compare the existing zero-gap F960 physical runs with new 4,096-byte and 8,192-byte gap builds. The 4 KiB gap changes the gate/up cache color; the 8 KiB gap should preserve it.

The selected timing case is `p5_steady`, not the CLI's default selected hold case. The current SIM-TICK JSON predicts the same `p5_steady` values for all three layouts:

| Layout | SIM-TICK wall ms/token | SIM-TICK CPU busy ms/token |
|---|---:|---:|
| Gap 0 | 698.849621 | 322.340853 |
| Gap 4,096 B | 698.849621 | 322.340853 |
| Gap 8,192 B | 698.849621 | 322.340853 |

Tick does not assign a miss or writeback cost, so these are layout-blind timing predictions. They are not a claim that the physical stage times will stay fixed.

## Registered cache-event signature

The SIM-D-cache profile uses the 8 KiB, 16-byte-line, direct-mapped VR4300 cache and sweeps all 512 possible relative colors of the separate raw-output buffer. Each row is the mean count per simulated FFN over those colors. Set overlap is a static index intersection, not a count of dynamic replacements.

| `e_state` gap | gate/up set overlap | Mean line fills | Mean clean misses | Mean dirty evictions | `gemv_up` line fills | activation line fills |
|---:|---:|---:|---:|---:|---:|---:|
| 0 B | 0 | 2,809.453 | 1,611.974 | 1,197.479 | 296.719 | 386.500 |
| 4,096 B | 224 | 3,183.390 | 1,977.203 | 1,206.187 | 431.406 | 704.000 |
| 8,192 B | 0 | 2,809.453 | 1,611.974 | 1,197.479 | 296.719 | 386.500 |

The simulated 4 KiB layout adds 373.937 mean line fills per FFN, including +134.687 in `gemv_up` and +317.500 in activation. The 8 KiB profile matches the zero-gap profile at all reported stages. The source of this signature is the state-relative address change: 4,096 bytes shifts the direct-mapped index by 256 of 512 lines; 8,192 bytes shifts by one full 512-line index period.

## CPU-stage scoring and fixed outcomes

Use the runner's `p5_steady` CPU-stage boundaries. For each stage `s`, report `r_s = measured CPU-owned stage s − current Tick CPU-owned stage s`, then report `R = sum(r_s)` and run spread. Keep GEMV, activation, quant, epilogue, and norm as CPU-stage work; do not assign their residuals to RSP or PI. The existing zero-gap F960 result records aggregate CPU residual `R(0) = −7.82 ms/token`.

The event counts do not establish a refill cost in milliseconds. The registered directional prediction is that a 4 KiB gap raises physical CPU work primarily in GEMV and activation, moving aggregate residual upward from the zero-gap value; an 8 KiB gap returns to the zero-gap event profile. Use the existing ±2 ms aggregate discriminator and retain exact stage values:

| Observed result | Interpretation fixed before these ROM builds |
|---|---|
| `R(8 KiB)` is within ±2 ms of `R(0)`, while `R(4 KiB)` moves upward by more than 2 ms and the change is on CPU GEMV/activation stages | Supports this cache-index mechanism. It still does not calibrate a portable miss cost. |
| All three aggregate residuals are within ±2 ms of one another despite the simulated 4 KiB event increase | Weakens the claim that this `e_state` index conflict explains the F960 CPU residual; events may be cheap/hidden or the access sequence may be incomplete. |
| The 4 KiB residual moves downward, or its stage changes do not align with GEMV/activation | Falsifies the registered directional mechanism for this probe. Preserve the stage vector; do not fit a miss cost. |
| The 8 KiB result shifts similarly to 4 KiB relative to zero gap | Indicates an effect outside the predicted index period, such as startup/cache history or changed placement; the index-only model does not explain it. |
| CPU-stage sum and wall period disagree, or non-CPU stages carry the change | Reject CPU-cache attribution and inspect the stage/resource split. |

## Build and test plan

Build only the two nonzero variants after this note is committed, using the same source/configuration as the physical F960 baseline: `--builds g5l2 --engram real --pi-fast --text-pad 8192 --ffn 960` plus `--ffn-state-gap-after-gate 4096` or `8192`. The gap is after `gate[E_F]` and before `up[E_F]`. It is unused storage; the existing `e_state_reset()` zeroes the whole struct once before prefill. Verify the compiled member offsets, host oracle, manifest, ROM hash, and RDRAM estimate. The predictor lane does not access the console.

Before registration, the following checks passed:

- `codesign/event_sim/test_cache_sim.py`: 7 passed.
- `codesign/event_sim/test_predictive.py`: 10 passed; the corrected `p5_steady` invariant was rerun directly and passed.
- `experiments/t64_quality/test_heldout_x5_v6.py::test_ffn_state_gap_after_gate_compiles_to_exact_member_offsets`: 1 passed.
- Predictor CLI for gaps 0/4096/8192: all three `p5_steady` wall and CPU-busy outputs were identical; event profiles matched the table above.

## Evidence boundaries and sources

The gap is implemented as a C member in the pinned `e_state` definition. The offset test compiles the unmodified and gap-patched headers for E_F=960 and verifies that `up`, `ff`, `down`, `q6`, and quant state move by exactly the requested gap. `e_state_reset()` uses `memset(s, 0, sizeof(*s))`; the gap bytes are initialized and touched at case setup. The cache simulator models a cold FFN-entry state and the relative raw-output color, so actual warm cache history, linker placement, and other live addresses remain limitations.

- VR4300 primary source: NEC *VR4300, VR4305, VR4310 64-Bit Microprocessor User's Manual*, cache organization and data-store-miss sections, pp. 201–208; local locator `/Volumes/NVM/n64-research/n64-reference/manuals/mips/VR430X_SOURCE_NOTES.md`. The restricted extracted manual was not copied into the repository.
- Layout and reset: `benchmarks/n64/e2e_decoder_v1/e2e_core.h` and `e2e_core.c`; benchmark state lifetime: `benchmarks/n64/heldout_x5_v6/x5v6_main.c`.
- SIM event model and predictor wiring: `codesign/event_sim/cache_sim.py`, `predict.py`, and their adjacent tests.
- Existing zero-gap physical baseline and stage table: `docs/research_notes/2026-10-25_tick_ffn960_console_result_v1.md`.
- Cache model limitations and earlier physical-cache context: `docs/research_notes/2026-10-26_tick_ffn_dcache_profile_v1.md`.

This is one F960 shape on one console with fast PI. It tests an address-index contrast; it does not validate general VR4300 miss timing or other widths. The console runner currently owns the separate 1024/1088 batch, whose measured stage table remains unread here.

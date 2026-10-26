# Tick FFN D-cache address profile (2026-10-26, GPT-6 Luna Max)

## Result

Added a state-local VR4300 D-cache event simulator to Tick and exposed its output as `ffn_cache_simulation` in the predictor JSON. This is a diagnostic profile only: it does **not** add cache events to Tick's CPU work, stage durations, or wall-time prediction. We do not have a physical cache-miss counter or a calibrated cost per refill/writeback, so converting these simulated events into milliseconds would be unsupported.

The cache uses the VR4300's 8 KiB, 16-byte-line, direct-mapped D-cache with virtual index VA[12:4]. `line_fills` counts every miss/refill; `clean_misses` counts fills whose victim is invalid or clean; `dirty_evictions` counts dirty victims separately. Explicit CPU writebacks and raw-output invalidations are reported separately. Store misses allocate and merge store data, as described by the VR4300 manual's data-store-miss path.

The model reconstructs the `e_state` member order, runs the observed N64 FFN CPU/RSP access order, and reports named stages and buffers. It includes norm input/output and quant state, gate/up/ff/down, q6, and the active prefix of the separate RSP dot-output buffer. It counts unique set-index overlap separately from actual replacements; pairwise set overlap by itself is not a miss prediction.

## Source and evidence scope

- VR4300 cache geometry, virtual index, store-miss/refill behavior: primary NEC VR4300 User's Manual, *VR4300, VR4305, VR4310 64-Bit Microprocessor User's Manual*, cache organization / data store miss sections (manual pages 201–208; see `/Volumes/NVM/n64-research/n64-reference/manuals/mips/VR430X_SOURCE_NOTES.md`; the local extracted manual is rights-restricted and was not copied into the repository).
- `e_state` sizes and order: `benchmarks/n64/e2e_decoder_v1/e2e_core.h` (`E_MAXCOLS`, `e_quant`, and `e_state`). CPU call order and epilogue: `benchmarks/n64/e2e_decoder_v1/e2e_core.c`; norm/quant loop order: `benchmarks/n64/kernels/norm_quant.c`; activation and residual-add loops: `benchmarks/n64/kernels/swiglu.c` and the vector-add helper.
- DMA coherency sequence: `rsp_gemv` writes back the active quant input, RSP writes the raw dots, CPU invalidates the raw range after completion, then `unpack_dots` reads raw and writes `q6`. The ordering and address classes follow the current X5 kernel path and the local `n64-cache-and-dma-coherency` skill. No emulator's memory-copy path is treated as physical cache evidence.
- Existing empirical cache context: `docs/research_notes/2026-10-19_code_placement_cache_workstream_v1.md` and `/Volumes/NVM/n64-research/skills/n64-cache-and-dma-coherency/SKILL.md`. The earlier physical cache probes validate only their own tested ranges, not these FFN workloads.

The initial cache is empty at FFN entry. To represent the unknown relative cache color of the heap-allocated 64 KiB RSP raw buffer, the simulator sweeps all 512 relative set colors at 16-byte phase increments. State base is zero because only relative placement affects state-to-raw conflicts; other live code/data addresses are omitted. The C static path does not expose the run-time heap color, and prior attention/cache activity is not included.

## Simulated profiles at physically measured widths

The following are **SIM-D-cache events**, not physical cache counts. Totals are the mean over the 512 raw-buffer colors; stage line-fill ranges span those colors.

| FFN | Mean line fills | Mean clean-victim fills | Mean dirty evictions | Stage line fills (selected) |
|---:|---:|---:|---:|---|
| 960 | 2,809.453 | 1,611.974 | 1,197.479 | norm 325; gate GEMV 480; gate epi 304–480; up GEMV 240–480; activation 304–480; down quant 128; down GEMV 256; down epi 128–254; residual add 144 |
| 1152 | 3,761.750 | 2,122.863 | 1,638.887 | norm 351; gate GEMV 576; gate epi 481–576; up GEMV 288–576; activation 640; down quant 378; down GEMV 256; down epi 128–254; residual add 96–128 |
| 1344 | 4,421.109 | 2,715.094 | 1,706.016 | norm 323; gate GEMV 672; gate epi 224–670; up GEMV 560–672; activation 944; down quant 377; down GEMV 256; down epi 128–254; residual add 0–128 |

The `set_overlaps` output shows several address aliases, including gate/ff, q6/raw, and width-dependent up/ff overlap. The modeled access sequence often replaces lines only after their final use. Therefore a static alias pair is not counted as a dynamic reload unless the ordered tag simulation replaces the line and later accesses it again. Raw-buffer color changes several stage miss/writeback counts substantially; a single assumed heap offset is not reliable.

## Leave-one-width-out diagnostic

The measured CPU-busy residuals from `docs/research_notes/2026-10-25_tick_ffn960_console_result_v1.md` are MEASURED-PHYS minus SIM-TICK: 960 −7.82 ms, 1152 −0.31 ms, 1344 +1.91 ms. As a deliberately small diagnostic, I fitted an intercept plus one cache-event feature on two widths, then predicted the third. This is not independent miss-counter validation: the fit has two parameters and two observations, and the target residual includes non-cache CPU effects.

| Feature used | Hold out 960 | Hold out 1152 | Hold out 1344 | Mean absolute error |
|---|---:|---:|---:|---:|
| Mean line fills | +4.304 ms | −1.761 ms | +2.980 ms | 3.015 ms |
| Mean clean-victim fills | +5.595 ms | −3.004 ms | +6.486 ms | 5.028 ms |
| Mean dirty evictions | −7.088 ms | +0.936 ms | −1.078 ms | 3.034 ms |

Errors are predicted minus measured residual. With only three widths, these fits cannot estimate a transferable miss cost. The tested leave-one-out profiles do not predict CPU residuals inside the registered ±2 ms discriminator reliably, so no cache-weight adjustment was added to Tick. The event model is useful for finding likely conflict stages and designing probes; physical refill/writeback timing and initial state remain unknown.

## I-cache handling

I-cache placement is supported as a separate timing concern by prior ROM-layout evidence, including the measured alias/layout effects recorded in `2026-10-19_code_placement_cache_workstream_v1.md` and `2026-10-24_fastpi_bias_layout_vs_contention_v1.md`. Those are different binaries/workloads and are not reusable as a per-width penalty. Tick's current prediction input has no linked ELF or dynamic PC/hot-line trace, so this change reports I-cache as **not simulated by Tick** and leaves its timing out. The builder's ELF alias and hot-set checks remain the appropriate static guard; a dynamic, stage-bound I-cache model needs an exact built ROM and emulator/physical PC-line evidence.

## Implementation and verification

- `codesign/event_sim/cache_sim.py`: tag/dirty direct-mapped model; state layout; ordered FFN stage access simulation; 512-color sweep; per-stage and per-buffer results.
- `codesign/event_sim/predict.py`: publishes the static profile and explicit I-cache limitation without feeding either into timing.
- `codesign/event_sim/test_cache_sim.py`: cache geometry/aliasing, dirty replacement, writeback, state layout, stage results at 960/1152/1344, and raw-color sweep.
- Tests: `test_cache_sim.py` 6 passed; `test_predictive.py` 8 passed. A predictor CLI run with the registered 1024/1088 shape input reproduced its existing Tick points to the printed precision (1024 719.682560 ms/token; 1088 740.198475 ms/token); the new cache field did not alter the timing model.
- Predictor output used for the post-hoc 1024/1088 diagnostic: `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/predictor-fitter/cache-diagnostic-20261026/`.

The 1024/1088 console stage table has not been read here. Those widths remain held out against the preregistration until the runner's result note is available.

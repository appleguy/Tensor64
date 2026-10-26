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

The cache is empty at FFN entry. The runner allocates `guard_mem` with `memalign(64, ...)` and sets `raw = guard_mem + GUARD_BYTES`, with `GUARD_BYTES=64`, so the raw-output buffer is 64-byte aligned. I checked the linked `state` symbols in the 960, 1024, 1088, 1152 and 1344 builds and both F960 gap builds; every address has low six bits `0x20` (the F960 gap pair uses `0x8004df20`). Relative to the normalized state base, only raw colors `32 + 64k` for `k=0..127` are possible. The former 512-color sweep at 16-byte increments included three impossible phases out of every four and is superseded below. The sweep still omits other live code/data addresses and cache contents from prior attention and earlier-layer work.

## Simulated profiles at physically measured widths

The following are **SIM-D-cache events**, not physical cache counts. Totals are the mean over the 128 raw-buffer colors allowed by the linked state address and allocation alignment; stage line-fill ranges span those colors.

| FFN | Mean line fills | Mean clean misses | Mean dirty evictions | Stage line fills (selected) |
|---:|---:|---:|---:|---|
| 960 | 2,810.000 | 1,612.406 | 1,197.594 | norm 325; gate GEMV 480; gate epi 304–480; up GEMV 240–478; activation 304–480; down quant 128; down GEMV 256; down epi 128–254; residual add 144 |
| 1024 | 3,083.000 | 1,700.750 | 1,382.250 | norm 328; gate GEMV 512; gate epi 384–512; up GEMV 256–510; activation 384–512; down quant 135; down GEMV 256; down epi 128–254; residual add 192 |
| 1088 | 3,704.500 | 1,991.250 | 1,713.250 | norm 376; gate GEMV 544; gate epi 464–544; up GEMV 272–542; activation 576; down quant 386; down GEMV 256; down epi 128–254; residual add 240 |
| 1152 | 3,762.000 | 2,122.766 | 1,639.234 | norm 351; gate GEMV 576; gate epi 482–576; up GEMV 288–574; activation 640; down quant 378; down GEMV 256; down epi 128–254; residual add 98–128 |
| 1344 | 4,422.250 | 2,716.000 | 1,706.250 | norm 323; gate GEMV 672; gate epi 226–670; up GEMV 560–672; activation 944; down quant 377; down GEMV 256; down epi 128–254; residual add 2–128 |

The `set_overlaps` output shows several address aliases, including gate/ff, q6/raw, and width-dependent up/ff overlap. The modeled access sequence often replaces lines only after their final use. A static alias pair is not counted as a dynamic reload unless the ordered tag simulation replaces the line and later accesses it again. The 128 valid raw-buffer colors still produce stage-count ranges, so a single assumed heap offset is not reliable.

## Alignment-corrected F960 layout comparison

| State gap | Mean line fills | Mean clean misses | Mean dirty evictions |
|---:|---:|---:|---:|
| 0 B | 2,810.000 | 1,612.406 | 1,197.594 |
| 4,096 B | 3,184.500 | 1,978.000 | 1,206.500 |
| 8,192 B | 2,810.000 | 1,612.406 | 1,197.594 |

These are **SIM-D-cache count differences only**. The 4 KiB gap increases modeled line fills by 374.5 and clean misses by 365.594 while changing dirty evictions by 8.906; the 8 KiB gap restores the zero-gap index profile. The earlier 512-phase cache-feature regression is withdrawn along with its impossible phases. No physical cache-miss counter or calibrated refill/writeback cost supports adding these events to Tick timing, so the cache profile remains unweighted. The preregistered physical F960 4 KiB/8 KiB comparison remains pending its runner result note and must be scored against the original registration.

The event model is useful for finding likely conflict stages and designing probes. Physical refill/writeback timing and initial cache state remain unknown.

## I-cache handling

I-cache placement is supported as a separate timing concern by prior ROM-layout evidence, including the measured alias/layout effects recorded in `2026-10-19_code_placement_cache_workstream_v1.md` and `2026-10-24_fastpi_bias_layout_vs_contention_v1.md`. Those are different binaries/workloads and are not reusable as a per-width penalty. Tick's current prediction input has no linked ELF or dynamic PC/hot-line trace, so this change reports I-cache as **not simulated by Tick** and leaves its timing out. The builder's ELF alias and hot-set checks remain the appropriate static guard; a dynamic, stage-bound I-cache model needs an exact built ROM and emulator/physical PC-line evidence.

## Implementation and verification

- `codesign/event_sim/cache_sim.py`: tag/dirty direct-mapped model; state layout; ordered FFN stage access simulation; 128 alignment-valid color sweep; per-stage and per-buffer results.
- `codesign/event_sim/predict.py`: publishes the static profile and explicit I-cache limitation without feeding either into timing.
- `codesign/event_sim/test_cache_sim.py`: cache geometry/aliasing, dirty replacement, writeback, state layout, stage results at five measured widths, and alignment-valid raw-color sweeps.
- Tests after the alignment correction: `test_cache_sim.py` 8 passed; `test_predictive.py` 10 passed. The corrected cache field does not alter the timing model or the registered 1024/1088 Tick points. Test dependencies `simpy==4.1.2` and `pytest==9.1.1` were installed in `/Volumes/NVM/AI_Agent_Runtime/venvs/t64-predictor-fitter-20261026` from `codesign/event_sim/requirements.txt`.
The 1024/1088 physical result is recorded in `2026-10-26_tick_ffn1024_1088_console_result_v1.md` (runner commit `79b574df`). Its physical wall-stage timers and CPU-busy counter are separate measurements; neither is a cache-miss counter.

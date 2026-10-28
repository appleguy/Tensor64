# Production-Q6 multi-position RSP probe contract

**Status:** implementation contract, not a frozen Tick prediction or permission to run the console. The first capture requires a later, committed, schedule-specific Tick prediction and a strict verifier. No new physical measurement is reported here.

## Decision and evidence boundary

Build a `32 output rows × 512 input columns` multi-position command for `M = 1, 2, 4, 8` as the first functional and tiling gate. Extend the same numerical contract to `512 × 512` with PI staging and a matched serial schedule for the bus, residency, and whole-layer decision. The small probe must not be used to infer whole-layer throughput. This staging reconciles the source-only reviewer recommendations in `qitem-20261028053208-7984b00b` and `qitem-20261028053754-1be21bac` with the GPT-6 Pro analytic proposal at `qitem-20261028043326-2c4f30c216924053` turn 002.

Existing evidence is distinct:

- **PHYS screen summary, not analyzer-grade:** one `32 × 64` diagnostic tile, M=1/2/4/8, 1,157.57/1,820.57/3,146.59/5,798.64 CP0 Count ticks per repeated tile body; CPU oracle and serial comparison displayed PASS. Its timer includes launch/wait and excludes microcode upload, external inputs, and output transfer. Source: `docs/research_notes/2026-10-27_rsp_multipos_i4_screen_readout_v1.md` and private owner photo/ROM hashes named there.
- **PHYS separate production anchor:** one `512 × 512`, M=1 GEMV reported 94,929 Count ticks under its original path. Source: `docs/research_notes/2026-10-19_probe_rom1a_physical_results_v1.md`. Different command and timing boundary.
- **ANALYTIC prior hypothesis:** `docs/research_notes/tick_multi_position_preregister_v1.md` predicts full-layer M>1 by transferring a 160 MMAC/s marginal slope. Its band is an arithmetic envelope, not a confidence interval; it does not validate the proposed command.
- **SIM-TICK gap:** `codesign/event_sim/multi_position_v1.py` prices shared-weight RSP work but leaves PI, SP-DMA, CPU and overlap outside its M-batch result. `codesign/event_sim/sp_dma_term.py` has physical calibration for specific 128 B and 1 KiB tile transfers; a new blocked schedule is outside that measured feature domain until checked.

## Numerical and memory contract

Use the production Q6 contract in `benchmarks/n64/kernels/t64_kernels.h` and `benchmarks/n64/kernels/gemv_i4.c`: signed INT16 activations restricted to ±8191, packed nibble interpreted as `nibble - 8`, per-8-row/per-64-column Q15 scale, `floor(dot * scale_q15 / 512)` for each K-group contribution including negative dots, then checked INT32 sum across the eight groups. The host oracle uses INT64 intermediates and compares every output, including sign cancellation, scale extremes, boundary values, padding poison and overflow behavior. An unscaled signed-INT4 dot is a different contract.

For the first `32 × 512` step, eight `32 × 64` weight groups require 8,192 packed weight bytes plus 64 scale bytes in RDRAM. At M=8, one group needs 1,024 weight bytes, 1,024 activation bytes and 1,024 output/accumulation bytes before scales, code state and scratch in 4 KiB DMEM. The actual linker map must prove its layout. A second 1,024-byte weight buffer does not fit this simple M=8 layout with its other live objects. The full `512 × 512` step is 16 output-row blocks under the same contract; one matrix's RDRAM residency does not imply whole-model residency.

## Commands and timing boundaries to freeze

- **A, shared:** for each output block and K-group, stage one weight group and apply it to all M positions, preserving complete Q6 group contributions until the final checked sum. Include every real SP-DMA transfer and drain the final output before completion.
- **S, matched serial:** run M single-position commands with the same weight residency and cache policy. Record any repeated SP-DMA traffic rather than hiding it. PI staging is held identical between A and S for the isolated command comparison.
- **N, null:** traverse the same descriptor, RSPQ submission, completion and CPU wait path without matrix DMA or MACs. Report raw N time; do not subtract it from A/S to manufacture an RSP-active counter.

Record separately (1) diagnostic-like command wall, (2) transfer-inclusive SP/RSP wall, (3) integrated CPU submission, cache maintenance, wait and consumption, and (4) cold and steady PI-fed pipeline wall. Count actual emitted positions against elapsed wall for batch uses. The full-layer study must add PI-only, SP/RSP-only and concurrent next-bank PI plus SP/RSP conditions to measure overlap and contention. Higher PI traffic is not a rejection criterion by itself; useful generated-text quality and complete output rate decide.

## Freeze gate before any console run

The first physical row must name a committed ROM SHA, actual DMEM/IMEM map, transfer/byte counts, null and serial control implementation, cache ownership, exact oracle and strict schema. Its Tick prediction must use that *built* command's event graph and report point/band or explicit uncalibrated terms, source revisions, applicability and falsifiers before the run. No Tick number is inferred from the diagnostic by multiplying by eight or 128 alone. The reviewer checks the frozen prediction and verifier once at the authored slice boundary. The console runner receives a queue row only after that check, uses the SC64 lock and retains raw private output. Slice 01 proved the `T64MBOX1` v2 mailbox readback alternative under a bounded passive-listen timeout, so the absent USB guest marker does not by itself prevent a slice 02 run. The new ROM and strict verifier must implement and validate that mailbox path; a failed readback remains a failed run. The owner TV screen readout is not strict capture evidence.

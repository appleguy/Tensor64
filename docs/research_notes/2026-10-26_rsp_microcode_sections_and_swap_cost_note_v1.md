# RSP microcode sections (chained overlays) and the cost of swapping them, note v1

Written 2026-10-26 10:06 PDT by t64-codesign after the owner's 10:0x AM ask (exact words in the exact-asks file). This is a research note and a to-do, not a result: nothing here was run on the console, and the swap-cost figures are bounds built from measured SP DMA numbers, not a measured swap.

## Owner ask (kept verbatim)

"Make a note that we need to explore the concept of multiple chained / coordinated RSP microcode sections to achieve more sophisticated things. Do we already do this, i.e. basically banking the microcode into sections, and do we have a sense for the cost of swapping microcodes?"

## Do we already do it? No, not as a chain

- Every RSP kernel we have run uses **one custom overlay per task** on libdragon's command queue (rspq). Production GEMV overlay: 3,664 B growing to 3,744 B of the 4,096 B IMEM with the lane-sum signature (`2026-10-24_rsp_lane_sum_kernel_physical_v1.md` line 25). Neural Life: 1,088 B of text, 552 B initialized data (`experiments/neural_life/RSP_V18_RESULTS_2026-10-21.md`). Neural Composer: one GEMV overlay.
- The chain was considered once and rejected: `docs/RSP_EPILOGUE_BUDGET.md` (2026-10-03, Falcon era) compared "Option A, chained overlays with int32 dots through RDRAM" against "Option B, fuse the epilogue in one pass" and chose B. The reason was mostly the 7.38 MB per token of RDRAM dot traffic, not the switch itself.
- The stopwatch probes load the microcode **outside** the timed window (`benchmarks/n64/rsp_dma_stopwatch_probe/main.c`, comment "DMA and IMEM load are expressly OUTSIDE the timed interval"), so no physical run has timed an IMEM load or a switch.
- Tick (`codesign/event_sim`) has no overlay-switch or IMEM-reload event; I found only IMEM word counts in `RESULT.md`.
- The signature kernel leaves about 350 B of IMEM free. Any richer per-pack check, fused norm or softmax, or a second quantization format will not fit beside the GEMV without sections. That is the concrete pressure.

## What a swap does (source, not measurement)

libdragon trunk `e356bf3f56f7`, `include/rsp_queue.inc` label `rspq_load_overlay`, and the step 4 comment in `src/rspq/rspq.c` (lines 62 to 66). When a command names a different overlay than the loaded one, the RSP does, in order:

1. `DMAOutAsync`: save the old overlay's declared state region from DMEM back to RDRAM (asynchronous).
2. `DMAIn`: load the new overlay's **data** segment into DMEM (waits).
3. `DMAIn`: load the new overlay's **text** segment into IMEM (waits).
4. Re-read the command table and jump.

Consequences to test, not assume: the data segment overwrites that overlay's DMEM region, so anything one section hands to the next must sit in a region neither section's data segment covers, or go through RDRAM. Up to 16 overlay ids exist (4-bit id, id 0 is the queue itself).

## Cost: what we know

- **Only number in the repo:** "about 350 cycles per switch" in `docs/RSP_EPILOGUE_BUDGET.md`. It is an unmeasured Falcon-era estimate with no source. Label it UNMEASURED and do not use it.
- **Measured anchor (MEASURED-PHYS, B-P2 v2, VI off, no PI):** SP DMA RDRAM to DMEM through the CPU-side API: 1 KiB = 157.8 Count ticks (3.37 us), 4 KiB = 547.0 ticks (11.67 us). Fit `28.07 + 0.1266927 x N` ticks, exact only at those two sizes (`manual_sol_20261020/sol9_source_model.md`). VI on adds 5.1% to 9.1%. A second harness gave 249 ticks at 1 KiB and 589.5 at 4 KiB (`2026-10-20_rdram_bp2_predictions_v1.json`).
- **ANALYTIC bound for a swap (not a measurement):** the DMA-in of text and data alone is about 5.6 us for the Neural Life overlay (1,088 B text plus 552 B data) and about 12 to 15 us for a full-IMEM overlay. Call it **6 to 15 us, 280 to 700 Count ticks**, before the state save, RSP dispatch and any PI or CPU contention. Whether an RSP-issued DMA behaves like the CPU-issued one measured here is open.
- **Scale:** at the measured 120.66 M MAC/s INT4 GEMV rate, 15 us is about 1,800 MAC-times. So one swap per layer-sized section is negligible (a few hundred swaps per token would be under 1% of a 500 ms token); one swap per 32 by 64 tile (2,048 MACs) would roughly double the time. Sections should be coarse. This is arithmetic on the two numbers above and needs a measurement before anyone designs around it.

## To explore (nothing started; console and lane work need a go)

1. **Prediction first:** register a swap-cost prediction (text size, data size, state size, with and without concurrent PI and SP DMA traffic, VI on and off) before any ROM exists, as for every other probe.
2. **Probe ROM:** two overlays alternated A-B-A-B at three text sizes (about 1 KiB, 2 KiB, 3.7 KiB), a same-overlay control, a CPU-side `rsp_load` full reload, and an RSP-initiated manual IMEM DMA (own loader, no rspq state save). Timing from Count around the queue wait. Candidate for the console runner after the memory-timing sprint; needs the console lock.
3. **Tick:** add an overlay-switch event (state out, data in, text in) calibrated from that probe, with the held-out check, so section plans are priced by the simulator and not by hand.
4. **Design hypotheses to price:** (a) section per operation type (norm, scan, attention, GEMV per quantization format) sharing a DMEM region outside every data segment; (b) IMEM double buffer: link two ~2 KiB sections at different IMEM addresses and prefetch the next into the idle half while the other runs, hiding the text DMA; (c) section per layer type for hybrid or recurrent architectures; (d) specialized per-pack check sections that only load when a check is due.
5. **Prior art to read:** Nintendo's own microcodes swap IMEM overlays in flight; check `n64-rsp-and-sp-dma` and `n64-s2dex-microcode` in `/Volumes/NVM/n64-research/skills/` and the libdragon index before assuming anything about how they bound the cost.

Evidence classes in this note: SOURCE (libdragon text), MEASURED-PHYS (SP DMA anchors, cited), ANALYTIC (the bound and the scale), UNMEASURED (the 350-cycle figure). No emulator or console run was made for this note.

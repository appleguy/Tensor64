# Tick SP-DMA term: a PHYS-calibrated price for the per-tile DMA inside an RSP GEMV tile (2026-10-24)

Labels: **SIM-TICK-PHYS-CALIBRATED** = Tick term whose components are fit to physical-console arm differences (this note); **PHYS** = physical N64 + SC64 (CP0 Count wall, RSP-only ROM, UNREVIEWED); **SIM-PIPE** = static `rsp_pipe.py` estimate; **HEUR** = arithmetic on PHYS numbers. Unit: RSP clk (nominal 62.5 MHz) per 2,048-MAC tile above the no-DMA control; Tick ticks = clk x 0.75. Inputs: `2026-10-24_rsp_dma_hide_arms_physical_v1.md` and `2026-10-24_rsp_dma_stopwatch_physical_v1.md`. CPU only, no console used. Sum is untouched and default Tick predictions are unchanged.

## Answer
Tick now has a priced SP-DMA term (`codesign/event_sim/sp_dma_term.py`, commit b0b507c6). Five components are fit on the arms `pf8 / pf / pfact / pfhide / pfout8` and three arms are held out. **Held-out error: `pfout` -0.19%, `prod` -1.96%, `all` +6.65%** (max 10.9 clk, mean absolute 2.93%). The two small misses are within the placement uncertainty; the `all` miss is real and has a known cause: the model adds components, and in `all` the measured interaction is -11.1 clk (blocking activation DMA followed by a per-tile output DMA overlap). The interaction is not constant (`prod` +2.3 clk, opposite sign), so it cannot be fit from the five fit arms. The term is therefore **usable for configurations built from the fit components that do not stack a blocking activation DMA with a per-tile output DMA (two held-out checks, 0.2% and 2.0%; two points, not a general accuracy claim) and not yet for that stack (+6.7%, over-predicts)**.

## What it is
| Component (fit) | clk/tile | 95% CI (worst of the two sessions) | Arm difference |
|---|---|---|---|
| issue8: weight-prefetch issue path | 44.27 | 0.10 | pf8 - nodma |
| xfer1k: 1 KiB transfer exposed | 16.32 | 0.12 | pf - pf8 |
| act_blocking: blocking 128 B activation DMA-in | 68.48 | 0.15 | pfact - pf |
| issue128: async 128 B DMA issue | 45.97 | 0.22 | pfhide - pf |
| out_per8: output once per 8 tiles, counter included | 9.21 | 0.16 | pfout8 - pf |

Five components from five arms: zero degrees of freedom, so the fit arms are reproduced by construction and say nothing about accuracy. All accuracy evidence is the held-out table. Composition for any configuration (`DmaConfig(weight, activation, output)`) adds the applicable components, with two structural assumptions that the held-out arms test:
- **S1 direction symmetry**: a per-tile async 128 B output DMA costs `issue128` (the issue path does not depend on direction). Tested by `pfout`: predicted 106.56, PHYS 106.76 (-0.19%). Supported.
- **S2 additivity**: components add with no interaction. Tested by `all` (+6.65%, refuted for that stack) and `prod` (-1.96%, holds within about 2 clk).

Calibration source (stored on every price): `rsp_dma_hide_probe` ROM c842454fb368, probe commit 0fbef07e, mean of two warm PHYS console sessions (19:21:36 and 19:22:15 PDT, 2026-10-24), UNREVIEWED. Summary numbers and the sha256 of each source `capture.analysis.json` are in `codesign/event_sim/sp_dma_phys_v1.json`; raw captures stay in Tensor64-Private and are never staged (`--rebuild-data` regenerates the JSON from them).

## Held-out result (`python3 -m codesign.event_sim.sp_dma_heldout_v1`, committed script)
| Arm | Tick clk | PHYS clk | PHYS CI | Error clk | Error % | Error as % of the 1,060.8-clk production stage |
|---|---|---|---|---|---|---|
| pfout | 106.56 | 106.76 | 0.15 | -0.20 | **-0.19** | 0.02 |
| prod | 115.77 | 118.09 | 0.91 | -2.32 | **-1.96** | 0.22 |
| all | 175.05 | 164.13 | 0.39 | +10.91 | **+6.65** | 1.03 |

Secondary check, not a held-out arm test: the same fit against the older ROM (c256b6d1, other host-buffer addresses) misses by -0.14% (`pf8`), -6.22% (`pf`), -3.16% (`pfact`), -2.94% (`pfout`), +5.47% (`all`). So the buffer-placement effect alone moves component prices by up to 4 clk (up to 6% of a 60-clk component); the `pfout`/`prod` held-out errors are inside that band, the `all` error is about 2.6 times the largest cross-ROM component shift (4.2 clk).

## Extrapolation status
`price()` returns `MEASURED` (the configuration is exactly one of the nine probe arms), `COMPOSED` (every component measured, combination not measured), `EXTRAPOLATED` (outside the measured domain, refused by the Tick transform unless `allow_extrapolated=True`) or refuses an unmeasured option value (`UNPRICED`). The domain is: one compute body of 867.05 clk per tile (a body more than 5% different, or an activation/output DMA priced without the 1 KiB weight prefetch in the same tile, is EXTRAPOLATED because wait and exposure depend on body length and queue context, neither of which varies in the data), DMA sizes 8 B / 128 B / 1 KiB only, output period 1 or 8 tiles, fixed RDRAM addresses, no pointer swap, no CPU RDRAM traffic during the run, warm console only, UNREVIEWED. The 1 KiB exposure (16.3 clk) in particular is **not** linear in transfer bytes: it is the part of a transfer that the 867-clk body fails to hide.

## Use in Tick
- `price(DmaConfig(...))` gives clk/tile, ticks/tile, CI, a per-component placement allowance (4 clk), status, caveats and calibration source. `prefer_measured=False` forces composition (how the held-out arms were predicted).
- `dma_whatif_transform({rsp_command_id: tiles}, base_cfg, new_cfg)` returns an opt-in `Calibration -> Calibration` function, the same pattern as `vocab_whatif`, that re-prices only the named RSP commands by `delta_clk x 0.75 x tiles`. The calibrated durations already contain the base configuration's DMA, so only the lever is priced. Tests show identity when base equals new, no mutation of the input calibration, and a single changed command.
- Lever prices in the same units (PHYS-derived differences of fit arms): activation resident in DMEM instead of blocking 68.5 clk (51.4 ticks, 6.5% of the production stage); async activation instead of blocking 22.5 clk (16.9 ticks, 2.1%); output per 8 tiles instead of per tile 36.9 clk (27.7 ticks, 3.5%, already in production).
- No frozen prediction, calibration, registry or Sum file changed. No Tick number in any existing result moved.

## Test receipt
Full `codesign/event_sim` suite with the default interpreter: **before 220 passed, 2 skipped, 36 subtests; after 231 passed, 2 skipped, 36 subtests** (11 new tests in `test_sp_dma_term.py`: note values reproduced, fit never reads held-out arms, fit arms exact, recorded held-out errors, label/source/extrapolation flags, unpriced values, tick conversion, identity and targeted transform, refusal of extrapolated and unknown ids, committed data vs Private captures hash, stdlib-only imports). `git diff --stat -- codesign` is empty: only four new files. `onnx` 1.23.2 (+ ml-dtypes 0.6.0) was installed into the default interpreter with `uv pip install` because one existing test file imports it at collection time and aborted the whole run; the baseline count matches the earlier 220/2 recorded in the cursor.

## Audit gaps
- Everything rests on two warm sessions of one ROM; the cold-start repeat needs an owner power cycle (gated). Cart/console identity, temperature and Count calibration are not recorded.
- Zero-degree-of-freedom fit: CIs are across 4 fixtures and quadrature assumes independent components.
- The transform needs caller-supplied tile counts per RSP command; Tick does not hold a verified mapping from production commands to 2,048-MAC tiles, and the production activation-DMA mode of each command is not read from the ROM here. No token-level claim is made from this term.
- `all` over-predicts by 6.65% because the interaction is unmodeled; do not use the composed price for blocking-activation-plus-per-tile-output stacks (the measured `all` arm is returned by `price()` with status MEASURED when asked for exactly that configuration).

## Follow-ups
1. Interaction probe (console): add arms with the order of the blocking activation and per-tile output swapped and with the output period 2 and 4, to see where the -11.1 clk comes from; this is the data a non-additive term needs.
2. RDRAM-placement sweep for the 1 KiB prefetch source (isolates the 4-clk layout band).
3. The 55-76 clk residual of the production gap is not touched by this term (DMA share only): see the residual probe design note.
4. Cold-start repeat (owner power cycle, gated).

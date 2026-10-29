# SCO-220 part 2 — Tick issue estimate versus the measured slope

**ANALYTIC / UNCLEAN, with HOST-read prior pilot evidence.** No physical measurement was made in this task. This prediction estimates RSP issue time; it does not predict end-to-end speed or validate the Tick model.

## Macro-expanded compute estimate

**ANALYTIC.** I expanded the source macros and four row-group × four column-slice loops into a 1,390-instruction dynamic trace for one `compute_position` call (one 32×64 group and one position). I ran the current Tick RSP issue model in `/Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/pipeline/rsp.py`, commit `4933060b79b1f65037910bf644cf29db34bb96cc`, with default point parameters from `codesign/pipeline/parameters.py`. The exact model file hashes were `rsp.py` `86c1bca7254e814ba69a2c088cb815454544ec644791f3f1f92b178d34e7ea75` and `parameters.py` `c022f966598197dac178d5cc9eab431fca71be503a83cacace8ed70424dd0fe1`.

| Pairing projection | Cycles for one 32×64 call | Dual issues | Modeled stalls per call |
|---|---:|---:|---|
| `conservative_v1` | 1,386 | 88 | 55 register interlocks; 14 load→store-distance stalls; 15 taken-branch bubbles |
| `ares_registers_v1` | 1,402 | 124 | 55 register interlocks; 14 load→store-distance stalls; 52 pair-group wait cycles; 15 taken-branch bubbles |

**ANALYTIC.** The full 32×512 block has eight such calls per position: 11,088 or 11,216 RSP issue cycles, respectively. At the requested nominal clocks (62.5 MHz RSP, 46.875 MHz Count), one RSP cycle is 0.75 Count ticks, giving **8,316** (`conservative_v1`) or **8,412** (`ares_registers_v1`) Count ticks for the compute macro alone.

**ANALYTIC.** I then add the A schedule's source-visible position bookkeeping, which this macro-only trace does not include. The per-position slope adds 24 Count ticks for the eight `M`-position loop bodies and their taken branches, 24 for the initial output-plane zeroing, and 16.8 for the least-squares slope of the eight per-command `log2(M)` position-stride calculations over M=1,2,4,8. The resulting issue-only fitted slope is **about 8,381–8,477 Count ticks per position-block**. This still omits host dispatch/observer work and SP DMA service. It models RSP vector loads/stores as issue operations only; it does not schedule DMA against the single-ported local memory.

## Residual against the pilot

**HOST-read prior measurement / ANALYTIC comparison.** The prior fast-PI pilot fit was `R(M)=3,794+8,626M` Count ticks, with residuals `−26,+22,+12,−8` at M=1,2,4,8; the default-timing fit had slope 8,630. The issue-only estimate therefore leaves a positive measured-minus-model residual of approximately **+149 to +245 Count ticks per position-block** (8,626 minus 8,477 or 8,381). This is a diagnostic gap, not an identified 150–245-tick vector hazard. The measurement includes SP transfer service, command/queue boundaries and CPU observer work that the instruction model excludes. In schedule A, input and metadata transfer bytes also grow with M (`8256+1184M` bytes per block), so attributing the entire fitted slope to vector instructions is not established by the pilot.

**ANALYTIC, informed by HOST-read SCO-211 blind scoring.** The two model projections differ by 96 Count ticks per position-block after multiplying across eight groups. SCO-211's frozen/blind comparison contradicted multiple rule families: vector-pair conflict scored 3/10 versus 9/10 between profiles, pair class 3/18, same-unit 1/3, distance 1/25, flags 2/10, accumulator 1/5, and group-wait 0/2 versus 1/2. Its short-pair checks also had a recurring measured residual of about +21 to +22 Count ticks where the simple prediction was about −1.5; the conservative group-wait contrast predicted 96 Count and measured 134 (residual +38). Those results are direct reasons to retain both projections and not treat either as calibrated silicon timing.

## Tick rule dependencies and limits

**ANALYTIC.** The predicted cycles depend on R02 (scalar/vector pairing and the fact that vector memory is scalar-unit work), R03–R04 (directional vector/control conflicts), R05–R06 (delay slots, taken bubbles and target alignment), R07–R08 (vector and scalar readiness), R09 (load-to-store spacing), and R10 (whether a paired issue group waits together). The code exercises VCO and accumulator paths, so the point result also assumes the unverified R11–R12 flag and accumulator forwarding points; the simulator reports no hazard at the optimistic one-cycle points, which is not evidence that retail hardware uses those values. These rules are summarized in `SCO-145-tick-rules-2026-10-29.md:91–115`.

**ANALYTIC.** R16 describes vector-memory byte semantics and R18 the 4 KiB IMEM/DMEM capacity. Neither supplies a per-access service time in this run. R19–R20 describe DMA contention, queueing and an uncalibrated local-port schedule; this model run passed no DMA busy windows, so their contribution is outside the estimate. R17 bank penalties remain off because no established generic DMEM bank-conflict rule was found. The nominal Count conversion is not clock calibration: the pilot explicitly labels its Count clock uncalibrated. The shorter `event_sim/rsp_pipe.py` predictor also remains marked `SIM-PIPE-UNVALIDATED` (SHA-256 `2d6c8c5e3459684902d7554b2a345fdd3e7373ac4cc2d1cd2e039f83220fcdd6`); SCO-211's score, rather than agreement between estimators, is the reason to present a range.

## Residuals

**UNCLEAN residual list:** no cycle calibration or physical timing trace for this kernel; no command-dispatch or CPU observer model; no DMA/DMEM port-steal schedule; pairing projection changes the result by 96 Count ticks; ACC/flag readiness is unresolved; SCO-211 contradicts several frozen hazard families; Count conversion uses nominal clocks; the measured M-slope includes M-varying SP bytes; source is unchanged and no candidate output has been tested. There is no independent review and no clean-data claim.

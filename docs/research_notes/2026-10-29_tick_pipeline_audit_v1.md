# Tick pipeline capability audit and bounded implementation

**HOST audit; SIM implementation and predictions; historical PHYS comparisons.
UNCLEAN.** The new instruction libraries are an opt-in planning model, not a
calibrated replacement for Tick's event/stage predictor. Five predictions were
committed before opening the selected raw timings. Four pass the frozen 2%
per-case bound; the empty-harness case misses by 32.47%, so the overall score is
**FAIL**. The source/physical audit also finds that ordinary RSP register hazards
are interlocked, and the current Q6 failure report identifies an activation-base
address defect. Neither this library nor that report proves every RSP numerical
path or retail timing rule.

## Scope and revision

Assignment: SCO-146, CPU pipeline and RSP issue/hazard planning. Canonical source
is `/Volumes/NVM/AI_Coding_Projects/Tensor64`; the shared dirty tree and unrelated
edits were preserved. Sole new code ownership: `codesign/pipeline/`. Existing
`event_sim/`, `tensor64_codesign/`, profiler, kernels, capture roots and immutable
evidence were read only. No GPU job, Ares launch, ROM build, console session,
SC64 upload/reset, firmware/voltage change or spend occurred.

- `f8c634b8db5d08b35e58210b6ba3d079d88341f4`: initial CPU/RSP libraries,
  HOST tests and first five M-case predictions, committed before reading results.
- `d5c638da`: source trace alignment support and replacement five-case stopwatch
  prediction freeze, committed before reading that capture's case timings.
- The scored model is the code archived in `d5c638da`, including its parameter
  points. No scored-case tuning. Later metadata corrections below change no
  scored RSP point estimate. The later CPU duration-convention correction and
  named RSP profile are separately described; no CPU case was scored.
  All file hashes are in the score JSON / issue report.

## What Tick modeled before this increment (HOST source audit)

These are distinct layers; a capability in one is not automatically integrated
into another. The audit covers the public entry points and named sidecars, not
an exhaustive proof about every historical script under `codesign/`.

| Component | Existing representation / exact source | Assumptions and missing mechanisms |
|---|---|---|
| CPU | `event_sim/calibration.py::Calibration`, `_main_sequence`; `resim.py::TokenSim`; CPU work is a sequence of measured exclusive stage/cache/gap durations. `stage_residual_fit.py` optionally adjusts per-stage residuals. | No VR4300 instruction execution, IC/RF/EX/DC/WB occupancy, integer load-use, MULT/DIV/COP1 interlocks, dynamic branches or delay slots. Existing CPU stage timing already includes hardware effects; do not add new pipeline estimates to those composite costs. |
| CPU scheduling/interrupts | `engine.py::OrderedTick`, `Machine`: integer CP0 ticks, same-tick COMPLETE→ISR→CPU→ISSUE priority; preemptive ISR handling and explicit waits in the token simulator. | A deterministic event ordering convention, not bus arbitration or a CPU interrupt pipeline model. |
| D-cache | `cache_sim.py::DirectMappedCache`, `simulate_ffn_cache`: 8KiB direct mapped, 16B lines; valid/tag/dirty state, store allocation, clean replacement, dirty eviction, explicit hit writeback/invalidate and discarded dirty lines; state-layout address sequence. | Diagnostic counts only; no refill/writeback latency in default Tick. FFN simulation starts empty, excludes unrelated live data/stack and samples 128 alignment-valid raw-buffer colors. Counts are SIM, not PHYS cache counters. |
| I-cache | Existing predictor reports it unmodeled; static ELF/hot-set guards and earlier layout studies exist. | No dynamic PC-line trace or weighted I-cache misses in Tick. Code-placement effects cannot become a universal per-width penalty. |
| RSP scalar/vector | `rsp_pipe.py::parse_listing`, `simulate`: adjacent in-order SU/VU pairing; scalar-side vector loads/stores and COP moves; vector ready=4, scalar load ready=3, ALU ready=1; whole-register dependencies, load→store distance-2 bubble, branch-delay single issue and repeated backedge bubble; unaligned loop entry single issue. | Straight-line or one trailing loop; no general control-flow trace, arbitrary branch outcomes, numerical vector execution, partial-lane or ACC-slice tracking. ACC/flags=1 forwarding is explicitly unverified. Reciprocal opcodes fail closed. It is not a validated fine-grained ranker. |
| RSP in the default event predictor | Measured command `SUBMIT→WAIT_END` duration classes, per-static ordinal/kind; `ares_rsp_profiler/` exposes issue/stall/dual/per-PC data from a patched pinned Ares. Frozen correction factors map EMU command times to PHYS classes. | Event Tick does not derive all command costs from the instruction estimator. Ares profiler clocks/3 are its RSP clocks, not CP0 ticks or direct physical issue counts. Per-PC keys can collide across overlays. Empirical factors are workload/domain-specific. |
| DMEM / IMEM | Kernel/probe layouts and capacity checks; `rsp_probe_ares_table_v1.py::layout`, DMA call/byte accounting. | No default functional memory-port/bank/alignment timing model; no automatic inference of overlay reload/swap cost. The 2026-10-26 swap note is a source/analytic cost proposal, not a measured switch primitive. |
| SP DMA | `sp_dma_term.py::fit/compose/price`, `sp_dma_phys_v1.json`: opt-in fitted incremental terms from five DMA-hide arms; separate output cadence and blocking/asynchronous activation. `dma_whatif_transform` changes only deltas because base commands already contain DMA. `tensor64_codesign` can price explicit direction/alignment transfer surfaces. | Warm fixed-address compute-body domain; direction-symmetry and additivity assumptions; no functional busy/full FIFO state, per-beat bus ownership or general CPU-issued/RSP-issued equivalence. The Q6 DAG is intentionally symbolic/unpriced and NOT_REGISTERABLE. |
| PI / cart / SD | `Machine` has one shared cart resource: SD and weight PI serialize, one admitted PI in flight. `TokenSim` implements buffers/fences, completion-driven issue, measured size/index service and fast-PI-specific profiles. | Models event-level contention and order, not PI register waveforms, cartridge SDRAM banks, FIFO beats or shared N64 RDRAM arbitration. SD8 stand-ins do not establish real Engram extraction cost. |
| RDRAM / RI | Calibrated costs can absorb traffic effects; `tensor64_codesign/scheduler.py` supports contention-group serialization or physically fitted concurrent-slowdown models; resources are exclusive/nonpreemptive and feature-domain checked. | No RI request/grant cycle engine, row state, refresh, VI/AI/DP beat service, CPU write buffer or parameterized production arbitration truth. Pairwise fits do not validate arbitrary multi-requester overlap. |
| Multi-position / whole model | `multi_position_v1.py` applies measured base/marginal rate priors to shared RSP work; analytical PI/SD and resident-loop ledgers are separate. Generic resource DAG / CP-SAT / Perfetto support schedule exploration. | The RSP M-batch subtotal excludes CPU, PI, SP DMA and overlap; analytical bytes/rates are not a complete M-position token schedule. Imported calibration and source applicability remain necessary. |

`tensor64_codesign/calibration.py::observation_from_measurement` deliberately
accepts direct complete physical COST_PRIMITIVE records with runtime hardware
binding, not arbitrary composed layers or emulator times. Its scheduler rejects
out-of-domain features. That mechanism is stricter than calling every existing
event/Tick result instruction-calibrated.

## Existing PHYS scoring: hits, misses, residuals

HOST audit of recorded outcomes; no new physical run or reclassification:

| Layer / source | Result and limit |
|---|---|
| Event heldout A, `results/heldout_a_stage_sched_score.json` | PASS, absolute paired sched-minus-hold error 0.019883ms/token. Measured median −7.976437ms versus SIM −7.996320ms. Validates that event/domain schedule, not CPU instruction timing. |
| Event heldout B, `results/heldout_b_g5l2_sched_score.json` | PASS, paired delta error +0.028352ms/token; PHYS delta −0.485493ms. Branch scheduling is represented at event level. |
| Event registry C / shape / pifast_v2 | Recorded PASS in `heldout_registry.json`, limited to each exact domain. C's P3 layout-missing result is report-only and misses by −6.033931ms (0.627%); judged P3p is within 0.012%. No whole-domain MoE/Engram claim. |
| A2 fast PI, registry `a2_pifast_v1` | Mixed/provisional n=2, overall FAIL: no-SD paired error +10.460016ms, 20.308%; SD hold paired error −2.649925ms, 6.219%, case PASS. Third extraction failed. |
| CPU stage residual fit, 2026-10-26 note | Fit F1344/1024/1088, withhold 960/1152. Stage-sum errors +0.218883 and −1.709394ms; per-stage MAE 0.243880 and 0.328085ms. This is a post-hoc width holdout study with partial error cancellation, not a pipeline/cache fit. CPU-busy and stage-window metrics differ. |
| Cache-layout F960 4KiB/8KiB contrast, 2026-10-26 result | Four strict PASS captures; 4KiB adds +2.316123ms CPU busy and +2.527803ms trace wall versus 8KiB. Registered zero-gap support row FAILS: 4KiB nearly equals zero gap; 8KiB is −2.347152ms. Do not fit cycles/miss from this contrast. |
| RSP stopwatch, 2026-10-24 result | PHYS unreviewed, 108 samples/0 errors, same ROM. A/B1/B2 are statistically tied: B1−A −0.012±0.085, B2−A +0.036±0.088 nominal RSP clocks/tile. Old Pipe predicted ±4-clock separations; that magnitude is refuted. No production rescheduling on that ranker. |
| SP-DMA composition, `sp_dma_heldout_v1.evaluate()` | all +6.65% (+10.91clk/tile), pfout −0.19%, prod −1.96%. Mean absolute 2.93%; largest composition failure persists. No new fitting. |
| Ares command correction | Frozen class factors: large GEMV 1.03502, small GEMV 1.05738, key 1.11202, val 1.08464. Scorer requires every class ≤2% and waited total ≤1.5%. These are empirical EMU→PHYS command corrections, not silicon pipeline latency constants. |

Trace-wall scoring uses the mean TOKEN_BEG periods 1→2 and 2→3; SRAM average,
window/4, CPU busy, RSP submit-to-end and pure issue clocks are different metrics.
This increment's five-case score uses explicitly frozen Count launch-to-HALT
medians, not a token-wall rule transplanted onto microbenchmarks.

## Primary rules and evidence (ANALYTIC / EMU-source)

Local corpus inspected first: `/Volumes/NVM/n64-research/n64-reference/` source
notes, manifest and exact private manual text. Restricted manual bytes were not
copied into Git. Public GitHub fetch attempts failed with cache misses; exact
local pinned source was available and inspected instead.

1. **NEC vendor document:** `vr4300-manual`, U10504EJ7V0UMJ1, 7th ed, Aug 2000;
   PDF SHA256 `b7c1900f1707a4b238ebd82af1669e9628e4df4875ceabfa012a9d95b4716b75`.
   [Pinned retrieval](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/vr4300/docs/vr43xx.pdf).
   §4.1 p90: IC/RF/EX/DC/WB; §4.6 pp106–: interlocks and priority; §4.6.3:
   ICB detected in RF; §4.6 load/bypass: EX/DC forwarding; table3-12 p76:
   MULT/MULTU 5, DMULT/U 8, DIV/U 37, DDIV/U 69 PCycles (effective-duration
   convention clarified by SCO-145 / nemu64-test); §11 pp275–285:
   I 16KiB/32B lines, D 8KiB/16B lines, direct mapped/writeback,
   store-miss refill; ch16 ERET p434: no executed delay slot. These vendor-family
   rules do not supply measured N64 RDRAM fill times or every retail revision.
2. **SGI vendor document:** `sgi-n64-rsp-programmers-guide-v1.1-1996`, cover v1.1
   / running rev1.0 (discrepancy preserved), PDF SHA256
   `6ec646ba9bd836af9aa30ae90099af55dbaf291fbd8b39ff8be5664ada3bd668`.
   [Archival original](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf).
   pp39–44: in-order SU+VU pair, vector memory on SU, five-stage pipelines,
   vector ready4 / scalar-load ready3 / scalar-ALU ready1, hardware GPR/vector
   hazard locking, distance-2 load/store bubble, single-issue delay slot,
   unaligned-target first issue and taken-branch bubble. pp47–55: specialized
   vector memory; p72: compare VCC can feed following VMRG without delay.
   pp96–97: single-port IMEM/DMEM, active+pending DMA queue, 8B alignment,
   documented peak 8B/cycle and setup6–12 clocks. Peak/setup are programming
   claims, not a physical PI/SP arbitration calibration.
3. **EMU source:** `ares-a776c509bdec`, exact revision
   `a776c509bdecdafad9aefac677b57abbb77ea703`, selected archive SHA256
   `6ceba9b4706b3506b31311b7fcd279297a790bc35c4f40222585f42bfbb144c7`.
   [rsp.hpp](https://github.com/ares-emulator/ares/blob/a776c509bdecdafad9aefac677b57abbb77ea703/ares/n64/rsp/rsp.hpp),
   `canDualIssue` / `Pipeline::issue/end/readGPR/readVR/store` (local lines154–262)
   implement pairing, 3 prior scoreboard stages and clock stepping; `rsp.cpp`
   drives interpreter pairs and branch epilogue, `dma.cpp` schedules transfers.
   This corroborates the shape of a model; it does not prove physical timing.
4. **EMU source:** `cen64-e0641c8452a3`, exact revision
   `e0641c8452a3ae8edcd2bf4e46794bb4eaafc076`, selected archive SHA256
   `a0f8b73f5d111fd9ee695fe3b465bba637edfb8f818b25ece924e6a88749a20d`.
   [vr4300/pipeline.h](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/vr4300/pipeline.h)
   defines ICRF/RFEX/EXDC/DCWB latches, bus request, exception/stall state.
   It is a useful architectural comparison, not a fitted silicon authority.

The final [SCO-145 research report](/SCO/issues/SCO-145#document-report), revision
`e88f16ca-8cbd-4507-89fa-51ec78def096`, was read before this audit was committed.
It independently agrees that both RSP pipelines are five-stage and ordinary
SU/VU register hazards interlock. Its source register adds Ares
`47bab688e68c2939fa15de8200d7e2d109e3dd2a` and nemu64-test
`9a8b9f7d94ee2f6f57d7feed70c98c22cdc30e6c`; these are different from the local
Ares snapshot used above and are not physical measurements.

Research integration: C03 corrects MULT/DMULT/DIV/DDIV to total EX duration
5/8/37/69 (extra global hold4/7/36/68), checked by the MULT;MFLO effective6
example plus four model fill/drain cycles. The initial frozen CPU implementation
added one cycle; no CPU case was scored. C09–C13 correct the cache locator to
NEC §11 pp275–285 and distinguish critical-word restart from full-fill completion.
The CPU library still uses a blocking whole-fill approximation. C06/C14–C17
identify missing branch-annul time, store-WB/DC conflicts, operation-specific
CACHE, uncached write buffering and decode false dependencies; these remain
explicit gaps, not validated rules in the new library.

R03/R10 support the opt-in `ares_registers_v1` profile: directional
first-writes vs second-read/write pairing, followed by a group-wide readiness
stall. New HOST tests distinguish both rules from `conservative_v1`, which
retains the five-case freeze's behavior. No post-score retuning or new holdout
claim is made for this named profile. R15's raw fake fields and transpose masks
still need a final-opcode decoder; transpose is refused by the new profile.
The documented compare→VMRG VCC bypass is exempted from broad flag-prior
warnings. R17 finds no established generic DMEM bank penalty, so those sensitivity knobs
remain disabled hypotheses. R21 suggests DP_CLOCK brackets with calibrated empty
wrappers for the next ROM, reducing CPU-observer ambiguity without pretending
SP status/PC are counters. B02 leaves production arbitration unresolved.

Do not turn the task's suggestion of hazard-dependent wrong values into a
premise that interlocks do not exist. The report is research, not execution.

## New SIM library and explicit limitations

`codesign/pipeline/cpu.py`: executed-trace, cycle-stepped five stages, occupancy
per cycle, ALU/load forwarding, RF operand hold, global multi-cycle hold,
parameterized blocking ICB/DCM, dirty victims, explicit cache maintenance and
uncached bypass. Shared FIFO fill/writeback port, DC-before-RF same-cycle
priority. This is a declared planning policy, not full NEC interlock-priority
logic or physical bus arbitration. Branch-delay/likely-annul **trace validation**
is supported; speculative fetch and annul/restart bubbles are not. COP1 needs
caller-supplied per-op EX occupancy; there is no opcode-level FPU scoreboard,
TLB/exception/CP0 model or functional register execution.

`codesign/pipeline/rsp.py`: dynamic PCs and branch outcomes, adjacent pairing,
documented GPR/vector interlocks, scalar-side vector memory, branch/delay-slot
rules, explicit DMEM address/width and external single-port busy windows.
`hazard_check()` reports uncertain ACC/flags forwarding distances at point and
high-prior settings without inventing interlocks on those paths. A finding
means a proposed experiment, not predicted corruption. Whole-vector/whole-ACC
tracking is conservative; lanes/slices, reciprocal/divider pipelines and
alignment-dependent byte semantics need separate models. The optional two-bank
and alignment penalties are **disabled hypotheses**, not established bank rules.

`parameters.py`: sources and point/low/high ranges for every timing knob. Memory
fills default40 (1..400), writeback40 (1..400), uncached80 (1..800) CPU cycles;
these are unmeasured planning ranges. ACC/flags default1 (1..4) RSP clocks.
Bank/alignment penalties default0 (0..4); bank stride8 (1..16) is a hypothesis.
No CI or measured bandwidth is implied. Cache/issue geometry is architectural.

**Metadata errata after the immutable freezes:** the initial ERET citation to
§4.5 p99 was wrong (that page discusses a trap). ERET extra2 is an unmeasured
restart hypothesis, now range0..8. The VCC→VMRG locator is SGI p72, not p85.
Both point values are unchanged; none of the scored cases executes ERET. Frozen
files retain the original metadata for auditability. Current library metadata
contains the corrections. No timing was tuned using the scored observations.

The new CPU model has **HOST tests only**, no CPU PHYS validation. The five RSP
checks below do not establish CPU accuracy, DMA arbitration, DMEM bank rules,
whole-token performance or numerical correctness.

## Frozen five-case validation (SIM vs historical PHYS)

Initial freeze SHA256
`999d0bbcefb5fd82f13da65c219690faa51101295d5409e1d763009065c34ebb`:
M1/control plus M1/2/4/8/reuse, fixture0, 64 tiles. **Unscored**: the actual
historical probe result says zero accepted T64MP samples. The newer Q6 A/S/N
captures fail correctness/completion and cannot substitute. The 94,929-tick
512x512 anchor was disclosed in the prompt and is not a blind holdout.

Replacement freeze SHA256
`f265cbf668f9582b4546815dc4cbefd94dfe2fb3db1034a620999bf7fedb0ea7`,
committed at `d5c638da` before reading the selected capture timings. Selection:
fixture0, baseline/early/hoist/empty at64 tiles, baseline at256. Same parameter
points, no fit, launch/wait overhead point0 with explicitly unmeasured 0..4096
Count envelope. Historical aggregate throughput/DMA-hide nodma anchor was already
exposed; this is chronology within this run, **not globally unseen data**.

| Case | SIM Count ticks | PHYS median Count ticks | SIM−PHYS | Error % | Frozen ≤2% |
|---|---:|---:|---:|---:|---|
| baseline64 | 41,808.75 | 42,314.5 | −505.75 | −1.1952 | PASS |
| early64 | 41,616.75 | 42,315.5 | −698.75 | −1.6513 | PASS |
| hoist64 | 42,000.75 | 42,275 | −274.25 | −0.6487 | PASS |
| empty64 | 2,832.75 | 4,195 | −1,362.25 | −32.4732 | FAIL |
| baseline256 | 167,232.75 | 167,312.5 | −79.75 | −0.0477 | PASS |

Sum signed error −0.978763%; worst case32.473182%; **overall FAIL** (all cases
≤2% AND sum≤1.5%, convention adapted explicitly from the RSP command scorer
before scoring). Aggregate cancellation does not rescue the empty case.
The short empty cell has one sample; no variance estimate. The wide launch prior
could encompass it, but no post-hoc constant subtraction or band-pass claim is
made. These results do not validate the fine-grained schedule ranking.

Capture:
`/Volumes/NVM/Tensor64-Private/working/rsp_stopwatch_probe/run_20261024_1901/capture.log`,
SHA256 `b0def501a5f2e75846a92cf59bcceb7a4e4d20fcdfeb7bf76db0cd36966bae02`.
Re-ran the existing analyzer: 108 ordered samples, zero oracle errors, matching
ROM, START and successful DONE, consistent fixture hashes. ROM SHA256
`030cfcfb690b900835e65b0f7361a6240f57b8391633e12b220163a3f2dd5817`.
The `.json` bytecheck contains build stdout before its final JSON; original bytes
were preserved and hashed. Current whole-ELF hashes differ from that historical
receipt, but every current linked `.text` is found uniquely in the matching ROM
(offsets136208/137264/138320/139376). Source instruction count and loop target
alignment match, allowing an unreachable final linker NOP. This is not an
independent every-opcode source-encoding proof or a new ROM readback.

The historical PHYS capture remains **UNREVIEWED**: console/cart identity,
temperature, independent Count calibration and cold repeat are missing. Five
cells from one session are correlated, not five independent hardware studies.
All source/ROM/ELF/capture/analyzer/model digests and raw scalar sample values are
in `2026-10-29_tick_pipeline_score_v1.json`; no raw private capture was committed.

## Prioritized new ROM questions (ANALYTIC proposals; do not run)

| Priority | Small ROM and independent variable | Question / frozen acceptance target |
|---|---|---|
| P0 | Relocation/address sentinel: linked MP_ACT plus p/slice effective address and scalar-derived activation tag for A/S at M1/2/4/8; one group, exact expected outputs. | Verify the existing Q6 activation-base correction on execution before attributing its wrong values to timing. Preserve failed source/capture and compare against N/serial controls. Source Worker does not own console. |
| P1 | RSP timing lattice: SU-ALU→SU, load→SU, VU→VU, MTC2→VU, VU→MFC2/store at distance0..6; aligned/unaligned targets; SU/VU order swap. Pair NOP-padded controls, 64/256/1024 iterations; DP_CLOCK and matched empty wrappers, with Count cross-check. | Distinguish actual automatic stalls from value hazards; fix issue-distance/pairing rules and slope/intercept separately. Calibrate DP_CLOCK advancement/wrap and timestamp overhead first; read every output against a scalar oracle. |
| P1 | RSP ACC/flag lattice: VMAD→VMAD/VSAR slices, VADDC→VADD, compare→VMRG, CTC2/CFC2 at distance0..6 and disjoint vector registers. | Which paths forward without latency; which interlock; which require software spacing? Freeze both outputs and ticks. Avoid treating conservative whole-ACC warnings as errors. |
| P1 | VR4300 hot-loop lattice: independent ADD, dependent ADD, cached LW→ADD, scheduled gap, MULT/DIV→MFLO with fixed operands, branch/taken/likely cases. | Validate n+4 baseline, one load-use bubble, global multi-cycle stalls and branch recovery using slopes; distinguish setup intercept. Warm I/D and unchanged linked addresses; include full disassembly. |
| P2 | CPU cache microbench: hot/cold 32B I lines and 16B D lines, clean vs dirty victim, cache ops, KSEG0 vs KSEG1, single I/D miss vs coincident miss. | Pin fill/writeback/uncached/maintenance parameters and ordering on the identified board/Pak. Do not regress a universal miss cost from aggregate FFN widths. |
| P2 | RSP DMEM matrix: scalar LB/LH/LW/SW and LQV/LRV/LDV/SQV variants at offsets0..31, same/different hypothesized banks, DMA absent/present to DMEM or IMEM. | Determine opcode/address semantics separately from service penalties and single-port stalls; reject the two-bank hypothesis if unsupported. Freeze byte-exact outputs. |
| P2 | PI/SP/CPU arbitration: fixed buffers/alignment and transfer sizes, isolated requesters then pairwise phases then triple; RSP DMEM-resident compute control. | Pin SP direction/setup/service/FIFO and PI/SP/CPU interference; reject additive composition on interactions. Record request/completion, useful work and oracle checks. No assumed universal priority. |
| P3 | Overlay switch: same overlay vs A↔B at1/2/3.7KiB text, state/data sizes varied, DMA owner controlled. | Separate rspq dispatch/state-save, IMEM transfer and contention; establish a coarse-section/small-tile crossover without double counting base command costs. |

The Tensor64 Lead owns any future physical execution and shared SC64 lock.
These are proposed test designs, not authorizations, queued sessions or new
physical evidence. No physical ROM from this list was built or run here.

## Verification and next work

HOST: existing predictor venv, `python -m pytest -q codesign/pipeline
codesign/event_sim/test_rsp_pipe.py codesign/event_sim/test_cache_sim.py
codesign/event_sim/test_sp_dma_term.py codesign/event_sim/test_stage_residual_fit.py`:
**66 passed**. Saved score recomputed exactly in memory without overwriting it.
Relevant source diff checks pass; global diff-check reports an unrelated existing
AGENTS.md trailing blank line, which was left alone. No broad Falcon gate applies.

Exact next development increment: final-ELF decoder with partial-vector/ACC-slice
dependencies, a CPU branch-annul/restart and COP1 model, then disjoint timing
lattice calibration/held-out cases before connecting instruction estimates to
Tick's event cost interface. Whole-token integration must replace matching
composite terms rather than adding already-counted CPU/DMA costs. Existing M
predictions stay unscored until accepted M captures exist; no new console run is
required or authorized for this worker.

Residual list (UNCLEAN): uncalibrated priors/initial cache state; absent CPU PHYS
validation; five-case failure; same-session/exposure/provenance limitations;
partial-lane/ACC/flags/reciprocal and memory byte semantics; no functional wrong-
value oracle; no full TLB/exception/FPU/branch-recovery engine; no calibrated
PI/SP/RI arbitration/refresh/VI/AI/DP contention or coherent DMA visibility;
no whole-token latency or model-quality/clean-data claim. No lockbox data used.

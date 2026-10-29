# SCO-220 report — Q6 kernel cost and ranked changes

**HOST / ANALYTIC / UNCLEAN — complete.** No kernel source or pinned file changed. No console, GPU, or training data was used. No speed result is claimed, and there is no independent review.

## Answer in brief

**ANALYTIC.** The 11,120 instruction words executed per position-block include 3,072 INT4 decode instructions and 2,048 dot multiply-accumulates, before adding 128 scale/correction MACs. The macro-expanded Tick model predicts an issue-only slope of about 8,381–8,477 Count ticks per position-block. Against the prior measured slope of 8,626 ticks, the residual is +149 to +245 ticks; it cannot be assigned to vector hazards because the model omits SP DMA service and command/observer work and SCO-211 contradicted several modeled hazard families.

**JUDGMENT.** The largest candidate is to reuse decoded weight vectors across positions. Its ideal M=8 saving is about 2,016 Count ticks per position-block, but it requires per-position dot scratch and loop reordering around correction code that overwrites weight registers. The figure is an upper bound, not a speed claim.

---

# SCO-220 part 1 — static Q6 instruction decomposition

**HOST / ANALYTIC / UNCLEAN.** This is source inspection and static counting only. No kernel source or pinned file was changed. No console, GPU, or training data was used.

## Source and shape

**HOST.** Canonical source: `/Volumes/NVM/AI_Coding_Projects/Tensor64/benchmarks/n64/q6_integrated_probe/rsp_multipos_q6.S`. The comparison source at `benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6.S` is byte-identical, SHA-256 `da5d1078da80c339e2b7e3604e3680e09e0b207d71bdba40de2a74438742f913`; it therefore has the same instruction counts and schedule. The task's full block is 32 output rows by 512 input columns, issued as eight 32×64 Q6 group commands.

**HOST.** For each position and each 32×64 group, `compute_position` visits 4 row groups × 4 column slices. A slice loads four 16-byte packed-weight vectors, decodes them into 16 vector registers, loads two activation vectors and two dot-accumulator vectors, and executes 16 vector multiply-accumulates. Thus there are 16 slices per group, 128 slices per full block, and 2,048 dot MAC instructions per position-block. A position does its own unpack: schedule A transfers one weight group for M positions, but calls `compute_position` separately for each position; schedule S also reloads the group per position. No decoded vector is currently shared across positions.

## Dynamic instruction words per position per 32×512 block

**ANALYTIC.** Counts below expand the two unpack macros and the dot macro, and multiply the row/column loop bodies by their executed trip counts. The 11,120 total includes explicit NOP instructions and branch delay slots, but excludes hardware interlock stalls, taken-branch bubbles, command dispatch, SP DMA service, and CPU observer work.

| Class | Count | How to check |
|---|---:|---|
| Dot vector multiply-accumulate (`VMUDH`/`VMADH`) | 2,048 | 16 per slice × 128 slices |
| Scale/correction vector multiply-accumulate (`VMUDL`/`VMADM`/`VMADN`/`VMADH`) | 128 | 4 per row group × 4 row groups × 8 K groups |
| INT4 unpack: `VMUDL` plus `VAND` | 3,072 | 24 per slice × 128 slices; 1,536 of each opcode |
| Vector loads (`LQV`) | 1,184 | 148 per 32×64 group × 8 groups |
| Vector stores (`SQV`) | 384 | 48 per group × 8 groups |
| Scalar metadata loads (`LHU`/`LW`) | 64 | 2 per row group × 4 × 8 |
| Other scalar address/index/loop ALU instructions | 2,216 | Residual scalar ALU count after the classes above |
| Scalar/vector control transfers (`MTC2`/`CTC2`) | 136 | 128 `MTC2` + 8 `CTC2` |
| Other vector arithmetic (`VSAR`, `VADD[C]`, `VSUB[C]`, `VXOR`) | 736 | 92 per group × 8 |
| Explicit wait NOPs | 832 | 104 per group × 8 |
| Branches | 160 | 20 per group × 8 |
| Branch delay-slot NOPs | 160 | One after every branch |
| **Total instruction words** | **11,120** | 1,390 per 32×64 group × 8 |

**ANALYTIC.** The 832 explicit wait slots consist of four NOPs for each of 16 dot slices (64/group), plus ten around each row-group correction (40/group). The 160 branch-delay NOPs are separate. The four rows and four slices account for 16 dot slices per K group; the block contains eight K groups. This makes the largest obvious fixed per-position VU issue demand the 3,072 INT4 decode instructions and 2,048 dot MAC instructions. The count alone does not say which issues overlap or stall.

## Source locators

**HOST.** In the canonical source, `unpack_preloaded` and `load_unpack` are lines 36–69; `dot_and_accumulate` is lines 71–109; the 4×4 loops and correction are lines 111–204; dispatch and position handling are lines 213–335. The shared-DMEM layout, 4 KiB limit and 2,184-byte linked instruction text are documented in `benchmarks/n64/q6_integrated_probe/DESIGN.md:111–126`. The source declares packed 4-bit weights and uses the same file in the comparison probe.

## Residuals

**UNCLEAN residual list:** static counts are source-derived and have no physical instruction trace; loop-pair opportunities depend on target PC alignment and RSP pairing rules; accumulator and flag readiness remain unverified; SP DMA and single-port DMEM contention are not represented by instruction counts; the Count clock in the existing pilot is nominal and uncalibrated; no candidate was implemented or checked against output fixtures. There is no independent review and no clean-data claim.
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
# SCO-220 part 3 — ranked kernel-change candidates

**ANALYTIC / JUDGMENT / UNCLEAN.** These are host-only proposals; no candidate was implemented, assembled, or measured. Savings are predictions per 32×512 position-block. All console checks below are future measurement proposals, not work performed or authority to run them.

## Ranked list

| Rank and change | Predicted ticks saved | 4 KiB RSP local-memory cost | Code-size estimate | Smallest useful console check |
|---|---|---|---|---|
| **1. Reuse decoded weights across positions** — keep one decoded weight slice live in vector registers while visiting the corresponding activation slice for M positions. | **ANALYTIC upper bound:** `2,304×(1−1/M)` Count ticks per position-block: 1,152 at M=2, 1,728 at M=4, 2,016 at M=8. This removes repeated decode issues; it does not remove the 16,384 dot MACs. Real savings will be lower if reordering adds spills, copies, or waits. | No extra DMEM for the decoded weights if they stay in vector registers. **JUDGMENT scratch estimate:** +32×(M−1) bytes for the per-position dot accumulator pairs (224 B at M=8). The current M=8 layout has only 64 B in the named gap/trace area and reaches the 4 KiB boundary with constants; M=8 therefore needs a re-layout/reclamation or a stream/spill plan. The correction path also overwrites weight registers v01/v02/v08/v09, so loop order must defer correction or preserve those values. | **JUDGMENT:** roughly +80–240 B for loop/index and lifetime handling; relink before relying on this estimate. Current linked text is 2,184 B, leaving 1,912 B in the 4 KiB IMEM ceiling. | One matched baseline/candidate A-schedule fixture at M=2, each timing one 32×512 block with the existing repeat/median procedure. Check all element outputs against the int64 oracle and the M=2 digest. M=2 is the smallest batch where reuse can save work. |
| **2. Reduce decode from six VU ops per packed source vector to four** — explore a different exact extraction sequence while retaining packed INT4 in DMEM. | **ANALYTIC ceiling if achieved:** 8 fewer VU issues per four packed source vectors per slice ×128 slices =1,024 issues, or **768 Count ticks**. A more aggressive two-for-one extraction would exceed that bound, but no supported RSP instruction behavior establishing it was found; do not budget that case. | **JUDGMENT:** no added DMEM if packed codes stay in the current 1 KiB group. Materializing a fourfold-expanded group would consume 4 KiB by itself and cannot coexist with M=8 state. | **JUDGMENT:** 0–128 B if the existing loop is replaced by a shorter decode sequence; actual encoding is unknown. | One matched M=1 A-schedule block per version. This isolates decode from M reuse; check the M=1 int64 oracle output and digest. |
| **3. Reschedule around vector interlocks and legal SU/VU pairs** — move independent scalar work into latency gaps and avoid placing conflicting register/control operations next to one another. | **ANALYTIC ceiling:** the conservative projection has 55 register-interlock plus 14 load→store-distance stalls per 32×64 group. If every such cycle could be hidden, that is 69×8×0.75 = **414 Count ticks** per position-block. Counting the ares-only 52 pair-group wait cycles as removable raises the model ceiling to **726**, but that family was contradicted in SCO-211. **JUDGMENT:** actual saving is unknown and may be zero; the ceilings are not forecasts. | No additional DMEM if it is instruction scheduling only. | **JUDGMENT:** 0–128 B for local moves; loop unrolling or added copies could exceed this. | One M=1 full-block baseline/candidate pair with the existing timer and output check. Retain the raw issue/timing record so the pairing change is visible. |
| **4. Hide the scalar `LW`→`SLL` use gap** — in the row correction, move independent `LI` and `LQV` work between the sum `LW` and its dependent `SLL`/`SRA` (`rsp_multipos_q6.S:152–158`). | **ANALYTIC:** the 3-cycle scalar-load readiness rule predicts two bubbles at each of 32 `LW`→`SLL` sites per position-block: at most 64 RSP cycles, or **48 Count ticks**. The intervening independent work appears sufficient to fill them. This is a subset of rank 3's scheduling opportunity and must not be added to it. | None. | **HOST/JUDGMENT:** no instruction-count increase is needed; it is a local reorder. | One M=1 full-block baseline/candidate pair, with elementwise oracle output. The loop/source schedule is identical across groups, so this is the smallest full check. |
| **5. Fold or simplify per-group correction** — seek an exact way to reduce the per-row-group scale/correction multiply-accumulates. | **ANALYTIC ceiling:** removing all 128 correction MAC instructions would save at most **96 Count ticks** at one issue cycle per VU op. No exact identity is established; if rounding, signed floor, intermediate width, or overflow behavior changes, expected saving is zero because the candidate fails the contract. | No new DMEM if metadata/scales and output planes remain in place; any wider intermediate scratch must be budgeted separately. | **JUDGMENT:** −64 to +128 B, depending on whether a simpler exact sequence exists. | One M=1 full-block fixture is the minimum correctness screen; compare every element and the canonical digest. A pass on fixtures alone would not prove the integer identity over the full input range. |
| **6. Combine two 64-column commands into a 128-column scheduling tile** while retaining the same 64-column correction boundaries. | **ANALYTIC:** **0 predicted reduction in the fitted per-position slope** because the 16,384 MACs, 3,072 decodes, and per-position correction remain. Any benefit would be in fixed dispatch/transfer overhead; this analysis cannot assign it a reliable tick value. | A second 1 KiB packed-weight buffer would exceed the M=8 layout. In-place streaming into the existing 1 KiB buffer adds no allocation but cannot overlap the two tiles' local transfer and use. | **JUDGMENT:** +100–300 B for the wider loop/dispatch path. | One M=1 full-block A-schedule pair tests fixed overhead. Preserve each 64-column scale/correction boundary and check the full output oracle. |

## Bit-identical output contract

**HOST.** The current table is `benchmarks/n64/q6_integrated_probe/q6_expected_output_hashes.json:1–26` (also present in the comparison probe). It records FNV-1a digests of canonical big-endian int32 outputs for four fixtures and M=1,2,4,8; S must equal A for each fixture, and N must remain all-zero. Candidate validation must additionally compare every output element to the int64 oracle tables, rather than relying only on a digest.

**ANALYTIC.** A candidate passes the current contract only if it preserves the signed INT4 code mapping and lane order, the 48-bit dot accumulation and its order, per-64-column metadata indexing, `D -= 8*sum(X)`, exact signed `floor(D*S/512)`, output plane ordering, and wrap/saturation behavior. For a pure reschedule or reuse change, those arithmetic operations must remain identical. A correction-fold or tile-boundary change needs a proof of exact integer equivalence over the specified domain as well as all fixture checks. A digest mismatch rejects the candidate; a digest match alone is not a proof outside the fixture set.

## Recommendation from this analysis

**JUDGMENT.** Investigate rank 1 first in a host prototype because it targets the largest measured instruction class and has a clear M-dependent upper bound. Before any console check, account for the extra per-position accumulator state and the correction macro's clobbered weight registers. Rank 2 is next only if an exact shorter decode is demonstrated. Rank 3 is a general scheduling pass; rank 4 is its clearest local test. Ranks 5–6 have small or unquantified slope benefit. No speed result is claimed.

## Manual skill load and Wiki filing handoff

**HOST.** Following `/Volumes/NVM/n64-research/skills/MANUAL_LOADING.md`, I read these skill packages by absolute path before the technical work: `n64-corpus-navigation`, `n64-platform-overview`, `n64-reference-research`, `n64-reference`, `n64-corpus-retrieval`, `n64-rsp-and-sp-dma`, `n64-rsp-ternary-simd`, `n64-physical-measurement`, `n64-vr4300-core-analysis`, `n64-benchmark-rom`, `tensor64-codesign`, `tensor64-evidence`, and `z-agent-tensor64-hil`. No selected path was unreadable. The HIL package was consulted only as measurement guidance; this task did not run or authorize console work. Other hardware, expansion-memory, and training skills were not relevant to this host-only analysis.

**Wiki Maintainer handoff, plain language:** The Q6 kernel repeats a 24-instruction nibble decoder for each position even when schedule A already has the packed weights resident. The host-only Tick estimate gives 8,381–8,477 Count ticks per position-block before DMA and dispatch service, leaving 149–245 ticks versus the measured slope; SCO-211 has enough contradictory hazard results that the model is not calibrated. Reusing one decoded slice across positions has the largest ideal saving (up to about 2,016 Count ticks per position at M=8), but it needs extra live accumulator space and changes loop order around a correction routine that overwrites some weight registers. Evidence pointers: source `benchmarks/n64/q6_integrated_probe/rsp_multipos_q6.S:36–204`; layout and transfer bytes `benchmarks/n64/q6_integrated_probe/DESIGN.md:111–126`; output contract `benchmarks/n64/q6_integrated_probe/q6_expected_output_hashes.json`; pilot fit `docs/research_notes/2026-10-29_q6_pilot_implications_for_token_rate_v1.md:12–18`; Tick rules `SCO-145-tick-rules-2026-10-29.md:91–115`; SCO-211 blind score. This is HOST/ANALYTIC and UNCLEAN, with no new speed measurement, no independent review, and no clean-data claim.

## Residuals

**UNCLEAN residual list:** all savings estimates are unimplemented and unmeasured; code-size estimates are judgments; DMEM use depends on exact register/loop scheduling; candidate equivalence has not been checked; four fixtures cannot establish domain-wide integer equivalence; timing proposals require a separately authorized physical measurement procedure; the Tick projections are contradicted in SCO-211; there is no independent review and no clean-data claim.

# Tick RSP Pipe v0 result (2026-10-24)

**Decision:** An opt-in instruction-level RSP estimator can now price in-order SU/VU dual issue and selected hazards for Tensor64 Tick task-duration planning. **It is not calibrated to physical RSP execution**, does not replace measured Tick durations, and is not an instruction reordering correctness oracle. Every new result is **SIM-PIPE-UNVALIDATED**. The canonical checkout, frozen Sum, `cpsat_schedule.py`, `event_sim_freezes`, physical console, SC64 lock and existing running agents were untouched.

## Scope and invocation

- `rsp_pipe.py`: parse MIPS/RSP `.S` listing or basic disassembly (explicit macro expansion), model in-order SU and VU, ready-time interlocks, scalar/vector and flags/ACC dependencies, taken-loop branches and mandatory delay slot; emit single/dual/stall issue cycles and timeline.
- `rsp_pipe_rank.py`: extract the **exact** promoted INT4 `ScaledGemv_Batch` inner loop, expand `unpack_preloaded`, simulate four iterations (one 2,048-MAC/32-row tile) and compare four research schedules. Ranking is **simulation only**; no alternate assembled/byte-verified ROM.
- `rsp_pipe_ares_compare.py`: compare ELF32 big-endian loop instruction words with Ares profiler per-PC rows, normalizing `clocks/3` by executed loop branch count. It is an **EMULATOR** cross-check, not a physical timing oracle.
- `resource_dag_cli.evaluate_spec` opt-in: a `tick.resource-dag.v1` task with `resources:["rsp"]`, `rsp_pipe: {"listing":"...","repeat":4,"branch_target_aligned":true}`, and **no** `ticks`. It converts RSP cycles at nominal 62.5 MHz to Task ticks at the supplied Tick `ticks_per_second` with **ceiling** rounding and attaches `rsp_pipe_estimates` including provenance. Mixing explicit `ticks` with `rsp_pipe`, an incompatible resource set, or forged evidence is rejected. Legacy tasks supplying `ticks` retain their original default path and exact `SIM-UNVALIDATED` event category.

### Rule ledger, evidence and exact source locators

Primary source for **SOURCE** entries: SGI, *Nintendo 64 RSP Programmer's Guide* rev. 1.0, locally indexed in `/Volumes/NVM/n64-research/n64-reference/manuals/sgi/RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md`. Exact searchable text locator is `/Volumes/NVM/n64-research/n64-reference/manuals/private/rights-unclear/sgi-rsp/SGI_Nintendo_64_RSP_Programmers_Guide.txt` (rights-unclear, **do not redistribute**). Source lines refer to that text, with printed page references. No protected source content was copied into the commit. All these rules are in `rsp_pipe.RULES`.

| Rule | Evidence | Primary source and exact line/page | Modeled behavior / qualification |
|---|---|---|---|
| In-order one SU plus one VU | SOURCE | lines 1282–1298, p.39 | At most two independent consecutive instructions per cycle; never reorder to create a pair |
| VU register loads/stores/COP2 moves issue in SU | SOURCE | lines 1332–1341, p.40 | Vector memory/move work competes with other scalar instructions |
| VU write availability | SOURCE | lines 1459–1462, p.43 | 4 cycles until a later consumer |
| SU load/COP move write availability | SOURCE | lines 1463–1467, p.43 | 3 cycles until a later consumer |
| Scalar ALU bypass | SOURCE | lines 1465–1467 and 1501–1522, pp.43–44 | Scalar computational register results available following cycle |
| Load-to-store two-cycle hazard | SOURCE | lines 1468–1471, p.43 | Insert bubble if any load/move occurred two cycles before a store/move |
| Unaligned branch target | SOURCE | lines 1472–1473, p.43 | First instruction at target forced single issue when caller supplies `branch_target_aligned:false`; source parser does **not** assemble addresses |
| Branch delay slot | SOURCE | lines 1474–1477, p.43 | Always single issue; nested branch disallowed |
| Taken branch | SOURCE | lines 1474–1478, p.43 | One bubble on taken loop backedge; final loop branch modeled not taken |
| Immediate SU/VU RAW conflict | SOURCE | lines 1290–1298, p.39 | Pair suppressed for overlapping input/output or destination register |
| ACC dependencies | **UNVERIFIED** | lines 1155–1180, pp.36–37 only describe accumulator semantics | ACC modeled with 1-cycle forwarding; actual scoreboard/bypass has **no explicit validated timing source** |
| VCC/VCO/VCE dependencies | **UNVERIFIED** | lines 1184–1228, pp.37–38 describe flags, **not** latency | Flag read/write tracked, assumed one-cycle forwarding; special-case sequencing needs testing |
| Pseudoinstructions / opaque units | **UNVERIFIED** | no verified source | Accept narrow known pseudo spellings only; unsupported opcodes (including VRCP/RSQ family) fail closed; no reciprocal latency, DMEM bank contention or DMA arbitration |

The Ares profile is **EMULATOR**, from pinned Ares `a776c509` with Tensor64 profiler, not a basis for silently fitting any of the SOURCE latencies. The model's default clock and no-contention assumptions are nominal **SIM**, not measured physical clocks.

## Independent validation and residuals

| Kernel/scope | Pipe v0 prediction | Independent evidence | Residual (Pipe minus comparator) | Interpretation |
|---|---:|---:|---:|---|
| **INT4 GEMV Batch** exact inner loop, one **512-MAC** iteration | **206.75 cycles** | **Ares EMULATOR** **205.5 cycles/iteration**, dual issue 23 slots/iteration, 10.75 stall cycles/iteration | **+1.25 cycles, +0.608%** | 218 machine instructions between branch target PC `0xa80` and delay PC `0xde4`; 195/218 profile PC rows match, with second issues not represented by first-slot rows; 13,303,808 branch executions |
| **Held-out ValueDot** 8× loop, independent instruction stream | **519 cycles/8**, 64.875 per inner | **Ares EMULATOR** **64.894537 cycles/inner**, dual issue 4/inner, 1.884769 stall cycles/inner | **−0.019537 cycle/inner, −0.0301%** | 67 instructions, branch PC `0x8f8` to unaligned target `0x7f4`, 63/67 profile PC rows, 1,310,720 branch executions; `branch_target_aligned:false` yields same outcome |
| **INT4 GEMV physical wall equivalent** at **2,048 MAC** | **827 SIM-PIPE inner-body cycles** | **MEASURED-PHYS** **120.662 MMAC/s** body (62.5 MHz × 2048 / rate = **1060.815 wall-equivalent RSP clocks/tile**) | **−233.815 clocks, −22.04% of physical wall equivalent** | **NOT an apples-to-apples Pipe physical residual.** Physical denominator includes command/DMA/control/queue/wait and may include other work; the Pipe estimate is only the hot inner loop. This is an *unexplained physical wall/body gap*, not a calibrated Pipe error or evidence of equivalent RSP idle cycles |
| Softmax-style RSP work | **NOT SCORED** | **MEASURED-PHYS** legacy softmax stage **49.709 ms/token** in `docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md:116`, but no isolated instruction-level matching stage window | **UNKNOWN** | Existing softmax mixes CPU and/or command boundaries; no defensible per-loop residual until a precisely matched RSP-only capture |

**Ares provenance:** read-only `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_emu/ares_g5l2_real_emu_v1/{prof.pc.tsv,receipt.json}` and matching `.../builds_g5l2_real_emu_pad12288_v1/g5l2/build/obj/{rsp_scaled_i4.elf,rsp_attention_kv.elf}`. The GEMV source `unpack_preloaded` macro and `.Lbatch_inner_block` in that Ares build match the current promoted repository source **byte-for-byte in those extracted regions** (SHA-256 prefixes `c8e2f86eba21b770` macro and `3f553493101c2404` loop), despite differing surrounding source SHA; inner source count and ELF instruction count both 218. Ares profiler `prof.pc.tsv` is keyed by PC/instruction, **without IMEM image ID**, so same-PC/same-word overlay aliasing remains a possible source of residual. No values were tuned to either kernel; the held-out check is independent. Underlying Ares profiler asset remains read-only in Private and is not included in Git.

**Physical provenance:** `docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md:8,18,48` and `docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md:5,278`; accepted physical artifact `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_pipeline_20261015/video_cached_wait_run2/strict.json`. Its full-decoder stage timing is measured but not an RSP-only loop stopwatch. The older 0.31 CPU-Count-ticks/MAC +402 physical calibration in the 2026-10-19 note is a **different 16-bit dot kernel**, not a valid INT4 or ValueDot residual. **No console access or SC64 lock acquisition was performed.**

### Reproduce read-only Ares checks locally on Mac Pro

From repo root, with the existing Tick venv (no services started):

```sh
P=/Volumes/NVM/AI_Agent_Runtime/tensor64/eventsim-venv/bin/python
E=/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_emu/builds_g5l2_real_emu_pad12288_v1/g5l2/build/obj
A=/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_emu/ares_g5l2_real_emu_v1/prof.pc.tsv
"$P" -m codesign.event_sim.rsp_pipe_ares_compare --elf "$E/rsp_scaled_i4.elf" --profile "$A" --backedge-pc 0xde0
"$P" -m codesign.event_sim.rsp_pipe_ares_compare --elf "$E/rsp_attention_kv.elf" --profile "$A" --backedge-pc 0x8f8
"$P" -m codesign.event_sim.rsp_pipe_rank
"$P" -m pytest -q codesign/event_sim/test_rsp_pipe.py
```

## Four-way GEMV schedule ranking (SIM-PIPE-UNVALIDATED)

One **2,048-MAC tile = four 512-MAC inner iterations**, same loop-body scope for every variant; taken backedges on the first three iterations. RSP nominal cycles, not wall latency.

| Rank | Variant | Pipe cycles/tile | Dual issue % of cycles | Stalls over tile by cause | Validation |
|---:|---|---:|---:|---|---|
| 1 (tie) | **Promoted Batch baseline** | **827** | **10.64%** | vector RAW 32; load→store 8; taken branch 3 | Baseline source is physical accepted; *model estimate* is not physically timed |
| 1 (tie) | Early scale-load / SU-VU interleave | **827** | **11.12%** | vector RAW 36; load→store 4; taken branch 3 | New ordering only, **NOT assembled or byte-checked** |
| 3 | Hoist weight-pointer increment (software-pipeline attempt) | **831** | **10.59%** | vector RAW 36; load→store 8; taken branch 3 | New ordering only, **NOT assembled or byte-checked** |
| 4 | Prior review's wrap-carry *concept* adapted to current Batch | **847** | **11.81%** | vector RAW 44; load→store 4; taken branch 3 | Based on `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-030614-4879/rsp_scaled_i4.wrap_candidate.patch`, but **not its original binary**; changed arithmetic, **NOT byte-checked** |

The two best cycles are tied, even though the early-load variant has more dual-issue slots. **Do not select based on dual-issue percentage alone:** critical RAW stalls and extra instructions dominate. In particular the wrap candidate changes arithmetic, so a faster timing model would not prove numerical equivalence. Only reordering under a proven instruction dependency graph followed by a host/Ares byte-exact full-tile oracle can create a correctness-qualified candidate.

## Frozen Tick behavior and tests

- **Before**, existing `codesign/event_sim/test_*.py`: **167 passed, 2 skipped, 10 subtests passed**, log `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-095203-7896/baseline_pytest.log`.
- **After** opt-in integration, final full Tick suite: **182 passed, 2 skipped, 10 subtests passed**, log /Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-095203-7896/final_pytest.log. The latest focused model/DAG tests, after tightening the fail-closed parser, passed **29 tests, 10 subtests**. The long full run started before the final parser tightening; the final parser changes are covered by those updated focused tests.
- **Explicit byte-for-byte default comparison:** ran a representative old-style resource-DAG task through evaluate_spec loaded from base HEAD and the new implementation; **3,211 output JSON bytes were identical**, SHA-256 cbd6aafb04bcc94f2f0c5c465f6c4091106b5a7901142c123d7c73b8f12f50a0. Reproduction receipt: task default_equivalence.json (both paths use the original default resource-DAG scheduler).
- Every file under tracked `codesign/event_sim/frozen/` had the **same SHA-256 before and after**, verified against `.../frozen_before.sha256` and `.../frozen_after.sha256` (`diff -q` exit code 0). No freeze fixtures or calibration constants changed. Existing task specs and event-category defaults unchanged; `cpsat_schedule.py`, legacy Tick engine, Sum untouched.
- All newly generated runtime and comparative claims remain **SIM-PIPE-UNVALIDATED** or **EMULATOR**, not MEASURED-PHYS.

## Single most valuable console measurement (proposal only; NOT RUN)

**RSP-only ABBA loop stopwatch ROM** under the existing SC64 exclusive lock, with one experiment containing two correctly linked 8-byte-aligned versions each of (A) exact `ScaledGemv_Batch` 2,048-MAC inner body and (B) arithmetic-/byte-equivalent alternate schedule (a separately byte-checked safe SU interleave), plus a small VCC/VCO/ACC-focused softmax-style vector loop. Preload all activation, weights, scale and output DMEM before the timed region, then launch RSP, issue the chosen body for fixed iteration counts (e.g. 64, 256, 1024 loops) **without SP DMA or CPU interactions inside the measured interval** and halt on completion. CPU surrounds SP start/halt with CP0 Count; subtract measured entry/exit/empty-loop overhead, convert clocks at explicitly recorded nominal CPU Count 46.875 MHz vs RSP 62.5 MHz, and report slope, per-tile counts, confidence interval and ABBA drift. Include independent CPU oracle for full signed Q6 outputs, output CRC, loop/IMEM hashes, temperature/profile, cart revision and ROM/SRAM hashes. Log Ares per-PC and physical total timing separately; change only one scheduling variable per comparison. First priority is distinguishing the current model's **register/ACC/vector-store stalls** without DMA or queueing. This is the missing physical gate before changing production microcode or pricing softmax optimizations in validated Tick.

**UNKNOWN / explicit blockers:** true physical active-RSP issue/stall counters, ACC and VCC/VCO scoreboard timing, reciprocal/RSQ scheduling, hardware's exact pairing treatment of second issue after load/move, pseudo-instruction expansion in all assemblers, dynamic branch probabilities outside a bounded loop, exact 8-byte branch PC from source without a linked ELF, DMEM bank conflicts/vector load addressing, SP DMA and shared RDRAM arbitration, RSPQ task startup/wait, timing variability per console, and byte correctness of proposed reorderings. Until separately measured, no pure inner-loop Pipe prediction should replace the physically calibrated token-level Tick duration.

## Integration handoff

**t64-codesign** owns review and integration. This branch is a locked leased worktree and is **not** merged or pushed. Recommended next action: review the parser and source/ELF provenance, then run the single physical stopwatch ROM after the hardware owner grants the SC64 lock. Keep the opt-in feature default off until held-out physical validation.

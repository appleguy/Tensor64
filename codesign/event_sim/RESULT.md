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

---

# Opt-in Q16 / Mamba2 / MoE arm pricing v1 (2026-10-24, d09)

**Scope:** `codesign/event_sim/arm_pricing_v1.py` is a synthetic **SIM-TICK / ANALYTIC / UNKNOWN** screening tool, invoked explicitly via `python -m codesign.event_sim.arm_pricing_v1` or `price_arm(ArmSpec(...))`. This is **NOT** a trained-checkpoint timing prediction, verified console execution, complete v3 head ABI, or replacement for frozen Tick. No physical experiment, GPU run, SD write, or canonical checkout change was performed.

**Critical distinction:** Q16 has five *physical* layers, one pass, width 512, FFN 1536, context 256 (compact-trunk manifest). The previously calibrated CDB3 Tick case has a different geometry (G5 × L2 × R2, FFN 1344). Its 836 ms/token forecast is **not** transferred to Q16. Here the `resource_dag.schedule_tasks` engine prices an opt-in synthetic weight-stream / RSP-GEMV pipeline, permitting at most two unconsumed layer slots by default. The numerical floor column is only the *conditional, known-work scheduling subtotal under the cited transfer-rate and MAC-throughput assumptions*. It is not a guaranteed universal mathematical bound on real hardware, nor a whole-token `ms/token` estimate. All omitted CPU, sync, PI-small, KV, scan, router, SD and cache work remains `UNKNOWN`, rather than a fictitious 0-ms Tick task.

## Candidate screen (control PI 14.76 MB/s, conditional layout: two staging slots)

| Arm | SIM-TICK known-work subtotal, ms/token | Whole token, ms/token | Accounted RDRAM MiB / **strict** 7,597,480 B | Cart minimum MiB | 667–1,000 ms/token verdict |
|---|---:|---|---|---:|---|
| Q16 A0' 8K dense tied | 574.0 | UNKNOWN (conditional modeled range 574.0 .. unbounded) | 5.26 / UNKNOWN peak | 9.26 | UNKNOWN; may flip |
| Q16 A2 16K dense tied | 608.4 | UNKNOWN (608.4 .. unbounded) | 7.30 / exceeds strict with two slots | 11.27 | UNKNOWN; may flip |
| Q16 A3 16K tied rank-128 | 557.3 | UNKNOWN (557.3 .. unbounded) | 4.31 / UNKNOWN peak | 8.28 | UNKNOWN; may flip |
| Q16 A9 16K separate-input rank-128 | 557.3 | UNKNOWN (557.3 .. unbounded) | 4.31 / UNKNOWN peak | 12.53 | UNKNOWN; may flip |
| H3 S-A-S-A-S | 631.0 | UNKNOWN (631.0 .. unbounded) | 7.50 / exceeds strict with two slots | 11.57 | UNKNOWN; may flip |
| H1 S-S-A-S-S | 638.0 | UNKNOWN (638.0 .. unbounded) | 7.50 / exceeds strict with two slots | 11.67 | UNKNOWN; may flip |
| H5 S-S-S-S-S | 645.0 | UNKNOWN (645.0 .. unbounded) | 7.50 / exceeds strict with two slots | 11.77 | UNKNOWN; may flip |
| MoE E10 top-1 + Engram slot128 | 613.2 | UNKNOWN (613.2 .. unbounded) | 7.02 / UNKNOWN peak | 31.82 | UNKNOWN; may flip |
| MoE E10 top-2 + Engram slot128 | 789.2 | UNKNOWN (789.2 .. unbounded) | 7.97 / exceeds strict with two slots | 31.82 | UNKNOWN; may flip |

**Interpretation:** Every subtotal is an **unvalidated SIM-TICK projection**, not measured latency. **No arm has established 1–1.5 tok/s or RDRAM fit**. All nine could cross the 1,000-ms limit once UNKNOWN work is included, and their actual ranking can reverse (for instance A9 needs a 272-B PI DMA and CPU decode per token; A3 needs an unimplemented tiled-B gather and A-transpose). All minimum cartridge payloads fit the `ROM_CAP = 64 MiB - 128 KiB` **on payload alone**, but complete ROM/linker layout and the USB-debug window need verification. Unknown package overhead means no full-build ROM PASS. The MoE+Engram cases also need explicit SD/PI cart arbitration; 138,422,272 B is **ANALYTIC** SD occupancy including the 4-MiB prefix, within 512 MiB; eight 512-B sector requests per token do not have certified latency.

**RDRAM interpretation:** `rdram_peak.value = UNKNOWN` for all rows. `accounted_analytic_bytes` includes head, INT8 KV for attention layers, INT16 recurrent states, **two resident active-layer staging slots**, one `float32` logit buffer and optional 272-B row staging. The true peak also needs code, stack, alignment, intermediate activations, DMA/dot buffers, routing and linker allocations. Strict overages are **only violations of this provisional two-slot layout**, not architecture-level impossibility: using one staging slot, streaming a different tensor, or a redesigned runtime can change the answer. Stretch budget 8,357,228 B is **not** automatically approved by passing the arithmetic. The reference E2E dense high-water actually exceeded its manifest estimate by 671,824 B (`codesign/event_sim/README.md`), which is a warning, **not** a uniform correction to apply to Q16.

## Provenance ledger (inputs are not output evidence)

| Constant / geometry | Value | Input evidence and locator | Limit |
|---|---|---|---|
| RSP INT4 GEMV body rate | 120.662 MMAC/s | **MEASURED-PHYS**, `docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md:8,18` (SOL5) | Different Q16/SSM projection shapes extrapolate analytically |
| RSP INT4 head rate | 121.866 MMAC/s | **MEASURED-PHYS**, `docs/research_notes/2026-10-20_vocab_cost_n64_v1.md:10-11` | Assumed for new V and rank geometry, not a new decoder capture |
| Control PI transfer rate | 14.760 MB/s | **MEASURED-PHYS long DMA**, `docs/research_notes/2026-10-14_trained_G3_PI_PWD5_physical_v1.md`, also `2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md:26` | **Not** short-read throughput |
| Fast PI what-if rate | 19.460 MB/s | **MEASURED-PHYS long DMA**, `docs/research_notes/2026-10-24_fast_pi_soak_v1.md:27-47` | Fast timing not the deployed default, contention and multihour soak open |
| INT4 packed with group scales | `N/2 + N/256` B | **SOURCE/ANALYTIC**, `codesign/event_sim/vocab_whatif.py:int4_bytes`, `experiments/t64_quality/e2e_decoder_v1/blobfmt.py` | Counts known 256-element groups only; excludes layout overhead |
| Q16 baseline shape / KV | d512, L5, FFN1536, 2 KV heads ×64, ctx256 | **SOURCE/ANALYTIC**, `docs/research_notes/2026-10-24_q16_compact_trunk_manifest_v1.md:4-6` | Frozen trainer topology may be revised; no Q16 target runtime |
| 16K separate-input embedding row | 272 B ×16,384 = 4,456,448 B | **SOURCE/ANALYTIC**, `head16k_tick_and_hardware_handoff.md:8-14` (zd `20261024-092928-97bb`) | New SC64 row DMA and 272-byte packing not built |
| Rank-128 A + B head | 33,024 + 1,056,768 = 1,089,792 B | **SOURCE/ANALYTIC**, same handoff and `vocab_whatif.py:76-93` | Requires output A→CPU_QUANT→B, not one fused existing Tick command |
| SSM mixer | 859,800 parameters, example inner512 / state64 / conv4 | **ANALYTIC**, `docs/research_notes/2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md` Amendment 2 | In/out GEMV MACs map to INT4 rate; convolution and recurrence **do not** |
| Falcon CPU recurrence reference | 75 CPU cycles/state update at 93.75 MHz nominal | **HISTORICAL CPU/ARES PROFILE**, `docs/HANDOFF_FALCON_RSP_SCAN_2026-10-03.md:44-60` | Not RSP timing, not a validated upper bound for Q16 |
| Engram | real-v2 rows (98,317,163,841), 4 heads, 128-B slots, 8 reads | **SOURCE/ANALYTIC**, `codesign/event_sim/engram_capacity.py`; `x5v6_engram_real.h` | Packed15 layout is analytical; SD timing independent of capacity |
| Limits | 7,597,480 B strict, 8,357,228 B stretch, ROM 64 MiB less 128 KiB | **PROJECT POLICY**, `codesign/event_sim/capacity.py:18-23` | Not a linker/ROM acceptance report |
| Scheduling integer timebase | 46,875 COP0 ticks/ms | **SOURCE**, `codesign/event_sim/trace.py`, `resource_dag.py` | SIM-TICK time units, not a new physical stopwatch |
| Capacity staging | two (configurable `staging_slots`) | **ANALYTIC IMPLEMENTATION ASSUMPTION** in this opt-in model | Not established by a Q16 linker map or scratch-floorplan |

## Explicit UNKNOWNs and sensitivity

- **Input:** `EMBED_PI_ROW_READ` (272-B transfer + bus acquisition, cart row/page crossing, cache invalidation) and `EMBED_CPU_DECODE` are each **UNKNOWN [0, unbounded] ms**, mathematical nonnegative bounds only. Tied rank-128 input instead requires `EMBED_B_ROW_GATHER`, `EMBED_RSP_A_TRANSPOSE` and conversion, all **UNKNOWN [0, unbounded]**. The measured ~18.4 microseconds computed from long-transfer throughput is *payload-only*, not a service-time estimate.
- **Head:** `HEAD_A` and `HEAD_B` MAC-based work is **ANALYTIC**; their causal dependency passes through `CPU_QUANT` **UNKNOWN [0, unbounded] ms**, never represented as 0-duration in an executable plan. The probe fixed-shift 0.141-ms conversion is **MEASURED-PHYS of another numerical contract**, not the dynamic CPU_QUANT cost. `HEAD_OUTPUT_CPU`, full-token sampling, norm, cache maintenance and synchronization also **UNKNOWN [0, unbounded]**.
- **SSM:** in/out projections are **ANALYTIC** INT4 GEMV projections. `SSM_CONV` (width × channels elementwise operations), `SSM_SELECTIVE_SCAN_STATE_RW` (32,768 recurrences per SSM layer, state read/write/cache, chosen precision and RSP microcode) each **UNKNOWN [0, unbounded] ms** because the existing GEMV throughput is **not** a scan/conv rate. For sensitivity only, the unrelated Falcon **CPU** baseline yields 78.643 / 104.858 / 131.072 ms over H3/H1/H5 state updates; *neither an RSP forecast nor an upper bound*. All unknown ranges are open-ended because no defensible physical upper exists.
- **MoE/Engram:** router/top-k dispatch and expert resident staging, SD request setup and coexistence with PI, sector cache and state are **UNKNOWN [0, unbounded] ms**. Setting top-k=2 raises the known active GEMV/stream subtotal, but it is not a measured MoE runtime or validated timing interpolation.
- **Non-SSM trunk:** CPU layer norm, attention/softmax, quantization, cache/DMA fences, buffer synchronization, PI+RDRAM contention and all real-runtime command overhead are **UNKNOWN [0, unbounded]**. As a result the `ms_token.value` and `rdram_peak.value` fields deliberately remain `null`.

**Flip conditions:** All nine latency verdicts are explicitly **UNKNOWN** (possible both below and above 1,000 ms if the missing work is small/large enough). For the stated two-slot memory implementation, A2/H3/H1/H5/MoE top-2 exceed **strict**, but a different slot policy can flip the memory decision. None is declared physically **PASS** or **FAIL**. H3/H1/H5 are geometry what-ifs, **not** matched-parameter Q16 training arms: the draft reports +4.07%, +5.42%, +6.78% nonhead parameters prior to freeze-time matching; matching could change performance and weight bytes. Q16 experiment pause remains in force.

**Event discipline:** `event_plan` uses opt-in semantic kinds `EMBED_PI_ROW_READ`, `EMBED_CPU_DECODE`, `EMBED_B_ROW_GATHER`, `EMBED_RSP_A_TRANSPOSE`, `HEAD_A`, `CPU_QUANT`, `HEAD_B`, `HEAD_OUTPUT_CPU`, `SSM_CONV`, `SSM_SELECTIVE_SCAN_STATE_RW`, `MOE_ROUTER_AND_DISPATCH`, `ENGRAM_SD_READ` and weight/RSP stages. IDs/dependencies are validated by tests; unresolved durations are literal `None`. This is a **symbolic pricing sidecar**, not the proposed full v3 ABI with buffer leases, RSP command IDs, calibrated runtimes and trace serialization. In particular, the conditional known-work resource-DAG schedule intentionally excludes unknown semantic tasks rather than substituting made-up timings.

### Verification and integration

- New test module: `test_arm_pricing_v1.py`, 26 tests covering shapes, source format, 8K/12K/16K geometry route, rank heads/input paths, causal DAG, SSM, MoE top-k, Engram layout, PI selection, budgets, unknown propagation, fail-closed validation, deterministic table and staging assumptions. The public frozen/legacy simulation files are not written.
- Baseline existing suite **before changes**: `189 passed, 2 skipped, 10 subtests passed in 266.24s` using `/Volumes/NVM/AI_Agent_Runtime/tensor64/eventsim-venv/bin/python -m pytest -q -p no:cacheprovider codesign/event_sim/test_*.py` (test runner exit 0).
- Post-change full event_sim regression: `208 passed, 2 skipped, 21 subtests passed in 246.66s` (exit 0). The 19 new tests passed separately (11 subtests).
- Frozen tree SHA-256 composite before changes: `46d70857f8ca3c28527b0e70f3201e5a9860b9153f1a20cfe5fe1197af85d63a` over sorted per-file digests from `codesign/event_sim/frozen` and `codesign/event_sim_freezes`.
- Before the physical N64 gate can **approve** an arm: pin its model pack, Q16 input/head numerical ABI and trained weights; implement the real loader/RDRAM plan and measure high-water; stopwatch 272-B PI row reads under SD coexistence, dynamic A→B quant and per-SSM scan/conv/state kernels; then freeze Tick parameters **before** a held-out console run. Next CPU-only step is a sweep of `staging_slots=1 vs 2`, fast/control PI and parameter-matched SSM/MoE geometry, with explicitly distinct throughput assumptions.

### Turn-2 refinement (detached-head follow-up, 2026-10-24)

This section amends the initial synthetic MoE subtotal: the original task allowed an expert PI prefetch **before routing selected an expert**, an inadmissible causal schedule. The corrected opt-in resource DAG now splits each MoE layer's common PI/RSP work and the chosen expert's PI/RSP work; expert PI is gated by completion of shared FFN and the (still UNKNOWN) router. The known-work conditional subtotal therefore rises from 555.6 to **613.2 ms/token** for E10 top-1 and from 731.6 to **789.2 ms/token** for E10 top-2 (control PI, two staging slots). No CPU router, SD arbitration, cache or short-transfer setup cost was guessed. At the assumed GEMV/PI rates, top-2's known subtotal exceeds the 667-ms threshold for 1.5 tok/s; that is **EXCEEDS_ASSUMED_BUDGET**, not a physical impossibility. Whole-token, RDRAM peak and the 1 tok/s gate remain UNKNOWN.

The symbolic SSM causal path is now explicitly **SSM_IN_PROJ → SSM_CONV → SSM_SELECTIVE_SCAN_STATE_RW → SSM_OUT_PROJ → FFN_ACTIVE_GEMV**. The two projection costs are individually ANALYTIC INT4 GEMV work; conv/scan/state traffic stays UNKNOWN [0, unbounded] ms. The MoE symbolic path similarly enforces shared FFN → UNKNOWN router → chosen expert PI → expert GEMV. The conditional resource-DAG subtotal excludes all UNKNOWN work rather than silently giving it zero-cost Task nodes.

**Full head sweep** (control PI, five-layer compact Q16 geometry, the same provisional two-slot layout; all ms are synthetic SIM-TICK work subtotals and all bytes are ANALYTIC minimum/accounted values, never physical decoder measurements):

| Vocab | Head/input | SIM-TICK work subtotal ms/tok | RDRAM accounted MiB | Cartridge payload minimum MiB | Whole-token timing |
|---:|---|---:|---:|---:|---|
| 8192 | dense_tied | 574.0 | 5.26 | 9.26 | UNKNOWN |
| 8192 | factor128_tied | 548.7 | 3.78 | 7.78 | UNKNOWN |
| 8192 | factor128_separate | 548.7 | 3.78 | 9.90 | UNKNOWN |
| 12288 | dense_tied | 591.2 | 6.28 | 10.27 | UNKNOWN |
| 12288 | factor128_tied | 553.0 | 4.04 | 8.03 | UNKNOWN |
| 12288 | factor128_separate | 553.0 | 4.04 | 11.22 | UNKNOWN |
| 16384 | dense_tied | 608.4 | 7.30 | 11.27 | UNKNOWN |
| 16384 | factor128_tied | 557.3 | 4.31 | 8.28 | UNKNOWN |
| 16384 | factor128_separate | 557.3 | 4.31 | 12.53 | UNKNOWN |

The 12K row is a hardware what-if, **not** an extra authorized Q16 training arm. A3 and A9 have equal projected GEMV work but the tied A-transpose versus 272-B cartridge-row input costs are *both* UNKNOWN, so the apparent tie is not a deployment recommendation. The 12K/16K RAM columns are conditional on resident output matrices and the two-staging-slot design. All nine head variants' true whole-token latency, linker high-water, cart packing and actual quality remain UNKNOWN. Neither this sweep nor the revised MoE schedule has a held-out physical token capture.

New tests enforce the full 3×3 head grid, monotonic vocabulary work, the SSM and MoE causal edges, expert PI after selection, variable staging, rejected invalid top-k, source labels, JSON serialization and persistent UNKNOWNs. Existing frozen files are unmodified. The physical acceptance queue remains: short cart-row DMA+cache, dynamic head A→B requant, recurrent conv/scan state traffic, MoE routing and SD contention, then Q16 linker/ROM+console verification before any physical pass or training-prune decision.

**Turn-2 deterministic verification:** exact command
`PYTHONDONTWRITEBYTECODE=1 /Volumes/NVM/AI_Agent_Runtime/tensor64/eventsim-venv/bin/python -m pytest -q -p no:cacheprovider codesign/event_sim/test_*.py`
returned **215 passed, 2 skipped, 24 subtests passed in 217.55s**, exit 0.
New focused tests: **26 passed, 14 subtests passed**. Unmodified prior HEAD full suite:
**208 passed, 2 skipped, 21 subtests passed**, exit 0. Frozen-file digest
(`codesign/event_sim/frozen` + `codesign/event_sim_freezes`) stayed
`46d70857f8ca3c28527b0e70f3201e5a9860b9153f1a20cfe5fe1197af85d63a`.
No canonical checkout, GPU, SC64, private data or running agents touched.

### Turn-3 capacity correction and staging/PI sensitivity (2026-10-24)

**Bug fixed:** a spec with `staging_slots > layers` formerly allocated the requested number of stage buffers, even though no more than `layers` can be live. `staging_slots_allocated=min(staging_slots,layers)` now governs the ANALYTIC RDRAM subtotal, while the requested scheduling parameter is preserved. This prevents artificial strict-budget rejections. No frozen decoder scheduling, memory allocator, or measured anchor was changed.

The previously missing *decision-facing sensitivity* is available as `resource_margin_table_markdown()`: all nine existing Q16/SSM/MoE proxy arms × both PI profiles × one/two staging slots. The displayed 667/1000-ms margins are **conditional scenario headroom** against SIM-TICK *known-work subtotals*, NOT physical decoder headroom, finite bounds for the UNKNOWN CPU/scan/SD/PI-short costs, a quality result, or an N64 pass. Signed strict RDRAM margins apply only to the analytical floorplan (resident head, INT8 KV, INT16 SSM state, `float32` logits, and provisional staging) and exclude code, scratch, fragmentation, linker and all true high-water receipts. The fast PI profile is a measured sustained transfer-rate input only, **not production authorization**.

At control PI, switching to one staged layer saves 1.45 MiB for dense Q16 A0/A2/A3/A9 but raises the synthetic subtotal ~99.9 ms/token; H3/H1/H5 save ~1.55 MiB and add 103.3/104.9/106.6 ms/token. MoE+Engram top-1 saves ~1.31 MiB / adds 32.6 ms; top-2 saves ~1.78 MiB / adds 65.2 ms. These tradeoffs are **SIM-TICK/ANALYTIC**, and are not proof of actual optimal streaming or free-space availability. For a spec with more slots than layers, allocating extra buffers no longer creates a false capacity refusal. Example: `staging_slots=100` on five-layer A2 accounts for only five simultaneous buffers.

**SSM state-work ledger extension:** one INT16 state-update touches at least one two-byte read and one two-byte write in the candidate recurrence storage representation; the module now exposes `ssm_state_updates_per_token`, `ssm_int16_state_read_write_payload_bytes` (=4× updates), and `ssm_conv_macs_per_token` as **ANALYTIC** counts, with the RSP scan, conv latency, and RDRAM/cache contention still **UNKNOWN [0,unbounded]**. This is a geometry counting aid for a future RSP kernel probe, *not* an inferred throughput or DMA byte tally.

| Screen result | Label | Caveat |
|---|---|---|
| One vs two staging slots | SIM-TICK known-work subtotal and ANALYTIC RAM | No full-token/physical latency or linker occupancy |
| Fast vs control PI | ANALYTIC scaling from MEASURED-PHYS sustained rates | Short DMA, contention, thermal qualification missing |
| Negative strict RAM margin | ANALYTIC assumed floorplan exceeds strict budget | A different buffer layout can change result |
| Positive RAM or token margin | **UNKNOWN physical fit** | Missing allocations and work may overturn screening verdict |

| Arm | PI profile | Staging slots | SIM-TICK known work ms/token | Conditional 667ms margin | Conditional 1000ms margin | Accounted RDRAM MiB | Strict RAM margin KiB |
|---|---|---:|---:|---:|---:|---:|---:|
| A0_frozen_8K | ctrl | 1 | 673.9 | -7.3 | 326.1 | 3.81 | 3519.9 |
| A0_frozen_8K | ctrl | 2 | 574.0 | 92.7 | 426.0 | 5.26 | 2036.4 |
| A2_dense_tied_16K | ctrl | 1 | 708.4 | -41.7 | 291.6 | 5.85 | 1423.9 |
| A2_dense_tied_16K | ctrl | 2 | 608.4 | 58.2 | 391.6 | 7.30 | -59.6 |
| A3_tied_r128 | ctrl | 1 | 657.3 | 9.4 | 342.7 | 2.86 | 4487.7 |
| A3_tied_r128 | ctrl | 2 | 557.3 | 109.3 | 442.7 | 4.31 | 3004.2 |
| A9_separate_r128 | ctrl | 1 | 657.3 | 9.4 | 342.7 | 2.86 | 4487.4 |
| A9_separate_r128 | ctrl | 2 | 557.3 | 109.3 | 442.7 | 4.31 | 3003.9 |
| H3_Mamba2_SASAS | ctrl | 1 | 734.3 | -67.6 | 265.7 | 5.95 | 1323.4 |
| H3_Mamba2_SASAS | ctrl | 2 | 631.0 | 35.7 | 369.0 | 7.50 | -260.6 |
| H1_Mamba2_SSASS | ctrl | 1 | 742.9 | -76.2 | 257.1 | 5.95 | 1323.4 |
| H1_Mamba2_SSASS | ctrl | 2 | 638.0 | 28.7 | 362.0 | 7.50 | -260.6 |
| H5_Mamba2_SSSSS | ctrl | 1 | 751.5 | -84.9 | 248.5 | 5.95 | 1323.4 |
| H5_Mamba2_SSSSS | ctrl | 2 | 645.0 | 21.7 | 355.0 | 7.50 | -260.6 |
| MoE10_top1_Engram | ctrl | 1 | 645.8 | 20.9 | 354.2 | 5.71 | 1569.0 |
| MoE10_top1_Engram | ctrl | 2 | 613.2 | 53.5 | 386.8 | 7.02 | 230.7 |
| MoE10_top2_Engram | ctrl | 1 | 854.3 | -187.7 | 145.7 | 6.19 | 1085.3 |
| MoE10_top2_Engram | ctrl | 2 | 789.2 | -122.5 | 210.8 | 7.97 | -736.8 |
| A0_frozen_8K | fast | 1 | 549.7 | 117.0 | 450.3 | 3.81 | 3519.9 |
| A0_frozen_8K | fast | 2 | 449.7 | 216.9 | 550.3 | 5.26 | 2036.4 |
| A2_dense_tied_16K | fast | 1 | 584.1 | 82.6 | 415.9 | 5.85 | 1423.9 |
| A2_dense_tied_16K | fast | 2 | 484.1 | 182.5 | 515.9 | 7.30 | -59.6 |
| A3_tied_r128 | fast | 1 | 533.0 | 133.7 | 467.0 | 2.86 | 4487.7 |
| A3_tied_r128 | fast | 2 | 433.0 | 233.6 | 567.0 | 4.31 | 3004.2 |
| A9_separate_r128 | fast | 1 | 533.0 | 133.7 | 467.0 | 2.86 | 4487.4 |
| A9_separate_r128 | fast | 2 | 433.0 | 233.6 | 567.0 | 4.31 | 3003.9 |
| H3_Mamba2_SASAS | fast | 1 | 604.9 | 61.7 | 395.1 | 5.95 | 1323.4 |
| H3_Mamba2_SASAS | fast | 2 | 501.7 | 165.0 | 498.3 | 7.50 | -260.6 |
| H1_Mamba2_SSASS | fast | 1 | 611.9 | 54.8 | 388.1 | 5.95 | 1323.4 |
| H1_Mamba2_SSASS | fast | 2 | 507.0 | 159.7 | 493.0 | 7.50 | -260.6 |
| H5_Mamba2_SSSSS | fast | 1 | 618.8 | 47.8 | 381.2 | 5.95 | 1323.4 |
| H5_Mamba2_SSSSS | fast | 2 | 512.2 | 154.4 | 487.8 | 7.50 | -260.6 |
| MoE10_top1_Engram | fast | 1 | 533.7 | 133.0 | 466.3 | 5.71 | 1569.0 |
| MoE10_top1_Engram | fast | 2 | 501.1 | 165.6 | 498.9 | 7.02 | 230.7 |
| MoE10_top2_Engram | fast | 1 | 701.7 | -35.0 | 298.3 | 6.19 | 1085.3 |
| MoE10_top2_Engram | fast | 2 | 636.5 | 30.2 | 363.5 | 7.97 | -736.8 |

**Verification scope:** the unchanged legacy `codesign/event_sim/test_*.py` and frozen artifact digest are the regression gates. New targeted tests require excess staging slots to behave exactly like `layers` slots in accounted memory and known-work scheduling; cover one/two-slot RAM/overlap tradeoff, margin arithmetic, SSM state-read/write byte geometry and deterministic 36-row control/fast scenario table. No GPU, SC64, WRX80, private asset or external repo touched.

**Turn-3 regression receipt (detached task worktree, before commit):** previous
HEAD unchanged suite **215 passed, 2 skipped, 24 subtests passed in
213.63s** (exit 0); after the opt-in resource sensitivity/capacity fix the
complete `codesign/event_sim/test_*.py` suite gave **220 passed, 2 skipped,
36 subtests passed in 206.86s** (exit 0). New pricing tests alone:
**31 passed, 26 subtests passed**. Commands:
`PYTHONDONTWRITEBYTECODE=1 /Volumes/NVM/AI_Agent_Runtime/tensor64/eventsim-venv/bin/python -m pytest -q -p no:cacheprovider codesign/event_sim/test_*.py`
and the same command with `codesign/event_sim/test_arm_pricing_v1.py` only.
The prior frozen digest was
`46d70857f8ca3c28527b0e70f3201e5a9860b9153f1a20cfe5fe1197af85d63a`;
no frozen file was changed. Full-token/RDRAM physical gates stay UNKNOWN.


## 2026-10-24 stopwatch implementation and Pipe residual correction (later addendum)

**Supersedes the unassembled ranking and proposal above.** The user-requested detached
worktree `Tensor64-chatgpt-d11-dual-issue-gap-20261024` now has a built
RSP-only ABBA ROM at `benchmarks/n64/rsp_stopwatch_probe/`, with exact source
and executable-byte audits plus Ares-only emulator evidence in its `RESULT.md`.
The original repository checkout and physical console were not touched.

**Bug fixed in ranking:** `rsp_pipe_rank.py` attempted to remove the original
`lhu t7,0(t4)` using an exact string without its trailing comment; it therefore
left that instruction and inserted a duplicate. The corrected same-multiset
instruction schedule changes the Pipe estimate from **827 to 823** RSP cycles
for early interleave. New order of opt-in **SIM-PIPE-UNVALIDATED** schedules:
early **823**, unmodified Batch **827**, pointer hoist **831**,
changed-contract carry-wrap concept **847**. Dual-issue occupancy alone does
not rank correctness or performance. The old tie table above is historical and
must not be used as the latest ranking.

**Linked, executable-byte-checkable evidence:** baseline, early interleave and
pointer hoist each 262 IMEM words / 1048 B, with 218 machine words in the
statically repeated 512-MAC body, aligned inner target PC `0x98`, identical
whole-program instruction-word multisets across all three. A fourth, shorter
empty-loop ucode calibrates the outer fixture/setup cost. The native
production C oracle passed **2432 rows** over 19 seeds × four scales; Ares v148
passed **108 samples**, with all 96 nonempty full 32-row outputs exact and 12
empty controls zero (including a 65535 unsigned-scale, ±8191 input fixture), `T64RSP,DONE,ok=1`. No silicon was used.
The first Ares attempt failed (RSP watchdog) because cache-dirty fixture
bytes were not written back before SP DMA. Accepted run fixes cache coherence
and a constants/output DMEM collision; rejected failure retained only in task
development history, not in accepted timing evidence.

**Scope correction of original 233.815 clocks:** `827` is one 2048-MAC Pipe
*hot inner body*, while `1060.815` is a nominal RSP-clock equivalent of
the measured *wider* 120.662 MMAC/s physical stage throughput. Their 233.815
difference is not a physically observed 233.815-cycle RSP stall; RSPQ/CPU
command setup, async SP DMA/busy polling, repeated activation/scale loads,
outer chunk loops, output DMA/stores, interference and timer boundaries are
inside the physical numerator but outside that Pipe loop.
Ares matched RSP-only slope is **651.008 CPU Count ticks / 2048-MAC
tile**, nominally **868.011 RSP-clock equivalents** including repeated
outer setup; matched empty control **43.924 Count ticks / tile**.
The follow-up adds a ROM SHA-256-bound emulator log, a script that terminates
only its own Ares process, and 3 corruption/sequence fail-closed parser tests. The two
rerankings show only near-noise differences in Ares. This is EMULATOR, not a
physical estimate; subtracting the empty control cannot fully certify every
VU/SU hazard. See `rsp_stopwatch_probe/RESULT.md` for source:line-ranked
hypotheses and falsification tests. A single RSP-only hardware ABBA can check
the slope and reordered arithmetic but **cannot partition DMA/queue/PI/CPU
contention** or certify per-instruction dual-issue timing. Default calibrated
Tick must remain unchanged; all Pipe rows remain SIM-PIPE-UNVALIDATED.

**Test receipt:** full `codesign/event_sim/test_*.py` suite 189 passed, 2
skipped, 10 subtests passed; native probe oracle and guest Ares exact. This
detached worktree fails `scripts/check_upstream_main_only.sh` start gate
because that gate demands a named leased branch. Per explicit owner scope no
branch was created and the guard was not bypassed or edited. Therefore
t64-codesign must review/integrate into a clean guard-approved worktree before
the separately authorized SC64-console run. No physical SC64 access here.


## 2026-10-24 later console-handoff hardening (no hardware run)

The initial instructions invoked `sc64_live.py upload` and `debug` as **two
separate lock acquisitions**, leaving a possible inter-agent race between
upload and the short ROM telemetry capture. The committed
`benchmarks/n64/rsp_stopwatch_probe/run_console.py` replaces those commands
with a **single** `sc64_session` for upload, USB capture, and guaranteed
park/teardown. Default execution is dry run with no SC64 access; a separate
`--execute` flag is required and the repository's lease/cleanliness guard
runs *before* lock acquisition. New unit tests mock the lock, deployer,
streaming debug subprocess, and child cleanup, including failed-upload
cleanup and an in-repo capture-path rejection before lock acquisition. This is source/mock evidence only. The ROM/source binary and its
existing Ares correctness remain unchanged; Pipe still remains
SIM-PIPE-UNVALIDATED and physical capture still belongs to t64-codesign.

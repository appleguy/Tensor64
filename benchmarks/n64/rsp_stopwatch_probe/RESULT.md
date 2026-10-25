# INT4 RSP GEMV inner stopwatch: emulator-validated candidate, physical gate OPEN

2026-10-24. **Decision: YES to one short RSP-only console session once t64-codesign has reviewed and integrated this source into an authorized clean/leased checkout; NO to claiming the two reorderings improve physical performance.** Source, native host oracle, linked IMEM byte audit and Ares guest have passed. No physical console or SC64 lock was touched.

## The 827 versus 1060.815 question

- Unit: `ScaledGemv_Batch` 32 rows × 64 columns = **2,048 scalar MACs**, four 512-MAC iterations. Exact promoted loop: `benchmarks/n64/kernels/rsp_scaled_i4.S:591-725`; `unpack_preloaded`: `88-124`.
- **827 cycles** = static `rsp_pipe.py` prediction **only** for the loop body, including its inner branch/delay slot, `codesign/event_sim/RESULT.md:36-40,61-72`. All Pipe estimates remain **SIM-PIPE-UNVALIDATED**.
- **1060.815 equivalent RSP clocks** = nominal 62.5 MHz × 2,048 MAC / 120.662 MMAC/s. That throughput is **MEASURED-PHYS** from an entire GEMV-body stage on N64, **not** a stopwatch of this RSP inner body (`docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md:8,18`; `2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md:19-22,116-118`). CPU Count measures nominal 46.875 MHz, and its wall ticks must be multiplied by 4/3 to express nominal 62.5 MHz RSP equivalents; neither becomes a true RSP active-issue counter (`2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md:19`).
- The numerical difference **233.815 RSP wall-equivalent clocks per tile (22.04% of 1060.815)** is a **cross-boundary residual, not a Pipe physical timing error**. Ares per-PC profiling of the actual body instead gives 205.5 versus Pipe 206.75 cycles per 512-MAC iteration (0.61%; **emulator only**, `codesign/event_sim/RESULT.md:38-43`).

## Ranked explanations, based on matching scope and available evidence

| Priority | Candidate cause | Exact evidence locator and strength | Discriminating result |
|---|---|---|---|
| **1** | **SP-DMA issue/drain and RSPQ command, CPU fence/wait** *outside* the inner body; partially overlapped transfers, so never add historical DMA latencies blindly. | **SOURCE** `rsp_scaled_i4.S:509-527,534-569,737-755`; `2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md:18-20,33,43-44,55` has old **MEASURED-PHYS** 1,024 B SP-DMA issue-to-drain rates 36–39 MB/s but NOT production wait cost. The physical stage timer is wider than the Pipe loop (`2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md:116-118`). | If **hardware no-DMA/queue** RSP-only slope is near ~827 (after harness correction) but full stage remains near 1061, work is mostly outside the loop. Isolate group setup/queue and busy-wait in a later separate comparison. |
| **2** | **Outer group/chunk setup and epilogue**: scale/sum fetch, activation setup, 128-byte output zero/DMA, ping-pong buffer swap, scalar command bookkeeping. The 218-instruction body omits it. | **SOURCE** `rsp_scaled_i4.S:418-590,727-755`, vs body `591-725`; **ARES-EMU** baseline full stopwatch slope ~868 nominal RSP-equivalent clocks/tile, empty control ~58.5, both including their own control loops (`ares_analysis.json`). Not a clean quantitative subtraction for production code. | Compare RSP-only (this probe) to production command RSP/CPU windows and correlate workload length/number of groups. |
| **3** | **RDRAM contention / bandwidth-dependent exposed SP DMA** when the full system streams weights; CPU cached/uncached and PI arbitration differ. | **SOURCE** prefetch/wait `rsp_scaled_i4.S:509-569`; **MEASURED-PHYS** only *pairwise* PI+SP and CPU+SP results at `2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md:26-27`. Simultaneous production triple overlap is **UNVERIFIED**. | RSP-only should be insensitive to cart PI traffic if no SP DMA is issued; compare full-command stage under matched PI/CPU loads afterward, without pretending this ROM itself measures contention. |
| **4** | **DMEM port contention and vector load/store timing**, especially if DMA overlaps DMEM accesses; possible bank effects. | **SOURCE** many LQV and SQV `rsp_scaled_i4.S:591-612,685,705-725`; SGI RSP Guide rev1 pp.96-97 DMA notes indexed at `/Volumes/NVM/n64-research/n64-reference/manuals/sgi/RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md`; **UNVERIFIED** any particular bank hazard or added cycle count (`codesign/event_sim/RESULT.md:28-30,84-86`). | If matched RSP-only silicon slope exceeds the verified Ares/model scope substantially, vary DMEM alignment as a *separate controlled ROM build* with unchanged operands/loads; do not mix with the first ABBA experiment. |
| **5** | **Pipe scoreboard assumptions**: vector RAW four-cycle rule is sourced, but ACC and VCC/VCO forwarding and a load-to-store edge are not all physically checked. | **SOURCE** `codesign/event_sim/RESULT.md:18-30`; `rsp_scaled_i4.S:613-640,691-725`. ACC/flags forwarding timing **UNVERIFIED**. Existing matched Ares residual is small (**EMULATOR**, `RESULT.md:38-39`). | A strong physical slowdown in DMA-free control relative to Ares/Calc plus unchanged correctness motivates a targeted ACC/VCO dependency probe. No evidence yet for 233.8 clocks from these rules alone. |
| **6** | **Branch delay slot, target alignment and dual pairing** modeled differently than real silicon. | SGI guide rev1 pp.39,43; Pipe source ledger `codesign/event_sim/RESULT.md:16-27`; production target `.align 3` at `rsp_scaled_i4.S:590`; each newly linked stopwatch inner target is **0x98, divisible by 8** (`bytecheck.json`). Physical branch timing **UNVERIFIED**. | If aligned physical A/B diverges while aligned Ares is flat, measure another target placement. Neither model nor Ares supports blaming the existing 233.8 on alignment. |
| **7** | **Clock-domain or denominator mistake.** Physical effective throughput, CPU Count and nominal RSP frequency are distinct. | **SOURCE/MEASURED-PHYS metadata** `2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md:8,19`; formula above. The factor **4/3** is accounted for, so **not a current explanation**, unless actual clock/calibration or source MAC tally proves wrong (**UNVERIFIED**). | Record raw Count and check Count-vs-time calibration and exact loop count; never relabel Count ticks as RSP instructions. |

These causes overlap, are not additive, and have no identifiable 233.815-clock partition. Neither the manual nor Ares yields measured per-cause physical cycles.

## Linked variants and required run set

1. **A baseline**: verbatim promoted `ScaledGemv_Batch` body, 218 machine instructions/512-MAC inner, 827 Pipe cycles per 2,048-MAC tile.
2. **B1 early scale load / scalar interleave**: exact same emitted instruction-word multiset, just moved `addiu t4,2` and the following `lhu`; **823 Pipe** after fixing a duplicate-`lhu` generator bug; first priority candidate.
3. **B2 weight pointer hoist**: same word multiset, pointer `addiu t8,256` moved next to final LQV; **831 Pipe**; useful falsification control, not a predicted speedup.
4. **E empty-loop control**: 3-instruction four-iteration inner, same outer reset/initialization and zero-output footprint; estimates harness slope only; **not** a GEMV arithmetic candidate.

**Do NOT run** the earlier wrap-carry concept as a speed variant: it changes arithmetic and has not passed guest edge-case oracle proof (`codesign/event_sim/RESULT.md:69-72`; review `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-030614-4879/REVIEW.md`). **Never promote a ranking solely because dual-issue percentage rose.** Existing production source is unmodified.

Emitted IMEM .text: baseline/early/hoist each **1048 B**, 262 words; GEMV body **218** words; inner target PC **0x98** (8-byte aligned), branch PC **0x3f8**. ELF32 big-endian exact word multisets match across all three candidates (`bytecheck.json`, **ASSEMBLED-HOST**). Reordering preserves operand instructions, but word equality alone is not a dependency/arithmetic proof; the C oracle on guest and native test are complementary.

## Emulator run receipt and commands

From the **isolated worktree**, not canonical:
```sh
cd benchmarks/n64/rsp_stopwatch_probe
make all host-test bytecheck
python3 run_ares.py --timeout 90  # launches/tears down its OWN Ares process only
python3 analyze_log.py > ares_analysis.json
make test  # includes 3 fail-closed parser/sequence corruption tests
```
Built executable `rsp_stopwatch_probe.z64` SHA-256 **030cfcfb690b900835e65b0f7361a6240f57b8391633e12b220163a3f2dd5817** (`make all` build; binary retained locally, not committed).

Ares v148 completed **108 samples**: each fixture (scales 512, 1, 32767, plus unsigned-max 65535 with alternating ±8191 activations) uses E at lengths 64/256/1024 then ABBA for A↔B1 and A↔B2 at each length, **96 nonempty + 12 empty**. All 32 rows of each nonempty sample match guest C oracle Q6 exactly, 0 errors, `T64RSP,DONE,ok=1`. The native HOST tests with the production C oracle (`benchmarks/n64/kernels/gemv_i4.c`) passed **2,432 row assertions** across 19 deterministic seeds × 4 scales (1/512/32767/65535). First Ares attempt crashed because the CPU had not written dirty fixture cache lines back before SP DMA; fixed explicit writeback/invalidation. A constants/output DMEM overlap was likewise corrected before accepted Ares run. Failed trial must **not** be reused for timing.

Ares median slope CPU Count ticks/tile (64→1024): **A 651.00833**, **B1 651.04115**, **B2 651.02760**, **E 43.92396**; nominal RSP clock equivalents A **868.011**, B1 **868.055**, B2 **868.037**, E **58.565** (all **EMULATOR wall** incl setup, no physical implication). The model's nominal **4-cycle B1 advantage is not resolved in emulator wall slope**. The 827 and 868 are different scopes because each stopwatch tile also repeats setup and output clear; subtracting E is a heuristic, not a validated active-RSP trace. Full sample log `ares_run.log`, means/ABBA by fixture `ares_analysis.json`; SHA-256 of the built ROM is included in the log and checked by the fail-closed analyzer. The analyzer also rejects missing/duplicated/out-of-order samples, nonzero errors and inconsistent oracle output hashes across a fixture. Three regression tests use deliberate capture corruption. Inspect actual slope variation before any hardware decision.

## Later physical-console handoff: exact command, **NOT RUN**

Review and integrate this source into a clean **guard-approved leased** worktree first: the current owner-specified worktree is **detached HEAD**, and `scripts/check_upstream_main_only.sh` rejects detached checkouts without a named live lease. We honored the owner-specific detached-HEAD instruction, **did not bypass/change the guard**, and the guard therefore prevents a direct console upload from this worktree.

After t64-codesign reviews and has a console session reservation, **from the authorized integrated repo root**:
```sh
make -C benchmarks/n64/rsp_stopwatch_probe test
python3 benchmarks/n64/rsp_stopwatch_probe/run_console.py
# Prints DRY_RUN_ONLY=1 and ROM hash; touches NO hardware.
# Only after independent review/authorization and a session reservation:
python3 benchmarks/n64/rsp_stopwatch_probe/run_console.py --execute \
  --capture /tmp/rsp_stopwatch_physical.log --seconds 70 --wait-lock 300
```
The `--execute` runner requires an explicit `--capture` destination **outside the checkout**. It fails before acquiring SC64 if the destination is inside the repository, avoiding a late dirty-tree gate failure after ROM upload. The `--execute` runner deliberately passes `scripts/check_upstream_main_only.sh` **before** it requests the lock, then performs ROM upload plus USB debug capture **inside the SAME** `sc64_session` (`docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md:68-110`). This prevents the old upload/debug split-lock race; the session teardown parks the console even if upload or capture fails. The debug subprocess is the one this runner creates and the only child it terminates. The ROM delays first measurement **3s outside timing** for listener attach. The runner writes an unreviewed raw log with its ROM SHA-256 and validates exactly 108 ordered, nonzero-error `SAMPLE` records, per-fixture exact-output hashes and `DONE,ok=1` before producing a separate `.analysis.json`. The physical label is **PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED**, never Ares. Record console/cart identity, temperature if available, Count calibration, toolchain/SDK, source and ROM hashes, sample/order/fixture checks and teardown outcome before promoting to accepted physical evidence. The runner passes four mocked host tests (default dry run, one-session success, upload failure cleanup, and in-repo capture rejection). This runner has only been exercised under **mocked SC64 command and session boundaries**; no physical upload or capture was performed here.

**What silicon can validate:** real CP0 Count **wall slope** of repeatable, DMA-free RSP work; whether these *specific* reordered schedules are correct on the console and win in matched ABBA; whether Pipe's *hot-code approximate cost* is in the right ballpark after explicit harness accounting. **What it cannot validate:** every Pipe dual-issue decision or ACC/flag stall in isolation; physical DMA bandwidth and RDRAM arbitration (absent from timed loop); full decoder speedup or assignment of the entire 233.815 clocks to a single mechanism; precise RSP instruction active cycles from Count alone. Until a matched physical capture, leave opt-in Pipe labels **SIM-PIPE-UNVALIDATED** and default calibrated Tick durations untouched.

## Physical result (2026-10-24 19:01 PDT)

First physical run done: 108 samples, 0 errors, oracle hashes all correct; A, B1 and B2 are a three-way tie within +/-0.09 clk/tile (95% CI), so Pipe's 4-clk separations are not seen on silicon; slopes match Ares within 0.01%. Details, raw capture path and caveats: `docs/research_notes/2026-10-24_rsp_stopwatch_physical_v1.md`. The "NOT RUN" handoff above is superseded; the port fix is `cc2452f9`.

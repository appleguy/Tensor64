# ISR race model check v1 (ANALYTIC, not MEASURED)

Bounded, exhaustive model check of the interrupt-chained PI ring state machines `w7_overlap_v1/w7_chain.h` (+ `w7_ring_sched.h`) and
`heldout_x5_v4/x5v4_chain.h` (+ `x5v4_ring_sched.h`). The production headers run **unchanged** apart from one mechanical text
substitution at build time (`volatile uint32_t`/`volatile int32_t` -> `sh_u32`/`sh_s32`, see `sh_types.h`), which lets the checker
preempt the CPU at every load and store of a shared word. Nothing here is a physical-console measurement; it says nothing about timing.

Origin: owner 2026-10-20 20:33 "We have to get the overlap and buffer schedule flawless. Any tooling / simulation to help us do this
would be great and we can get senior reviews on it over time." Task file: `docs/research_notes/2026-10-20_task_isr_race_model_check_v1.md`;
survey: `2026-10-20_schedule_tooling_upstream_survey_v1.md`.

## Run
`make check` (builds `build/mc_w7`, `build/mc_x5v4`, runs `run_checks.py`: every property at several bounds, the reachability guards,
the property-1 counterexample, and the mutation self-test; about 6 s). One property by hand: `build/mc_w7 --prop 2 --loads 6`.

## Model (single core, faithful to the comment block in `w7_chain.h`)
- **main** is an explicit state machine of the ROM's pass loop, in the ROM's call order (transcribed from `w7b_main.c` / `x5v4_main.c`,
  not extracted): `ring_pass_start` + `w7_chain_poll` with interrupts masked; at loop 0 the wait loop `while (finalized <= k)` with the
  stall predicate and a masked poll per iteration; the consumer's slot read (3 units: mark reading, check, release); `ring_token_end`.
  Masked sections are atomic against the ISR.
- **env** = hardware completion (busy -> 0, raise irq; any time, also while main is masked) and the ISR (`w7_chain_isr`, atomic; only
  when irq is raised and main is not masked). Between any two main units any env step may run.
- **inside the loop test and the stall predicate** env steps (hw completion, ISR) may run before *every* shared load/store of the
  production code (that is where the v2 bug lives). **Inside masked sections** the hw stub may complete the DMA just before any read of
  `busy`, and before `dma_start`'s busy check.
- Hardware stub through `w7_chain_hw`: `dma_start` fails if busy, tracks the slot being written; ghost state records which load each
  slot holds, who is reading it, and when its last pass finished. X5V4 adds the SD job: `sd_hold` armed nondeterministically at token start,
  `sd_service(force=false)` nondeterministically after a pass, forced at the wait-loop fairness phase and at token end; two yield units
  while the SD read is "running".
- Search: breadth-first over the full memory + main pc, deduplicated, so a verdict is exhaustive for the bound and a counterexample is a
  shortest unit-level schedule.

## Properties (one per run, `--prop`)
| P | meaning | expected |
|---|---|---|
| 1 | v2 predicate (`finalized` read first) mutant: false stall | **COUNTEREXAMPLE** (saved) |
| 2 | production `w7_chain_stalled`: stalled => k unfinalized at the verdict and after a fair continuation | VERIFIED |
| 3 | `stopped=1` before load 0 issues => production predicate reports the stall (positive control; k=0 only) | VERIFIED |
| 4 | `in_flight`/`max_in_flight` <= 1, hardware sees <= 1 active DMA, no `dma_start` while the chain has one pending or the PI is busy | VERIFIED |
| 5 | slot never DMA-written while read or while a DMA writes it; previous occupant (k-3) fully read and released (`ring.finished`); consumer never reads k before `finalized > k`, and the slot holds load k | VERIFIED |
| 6 | liveness under the bound: with the fairness assumption below, every load finalizes, no stall is reported, the run ends with nothing outstanding | VERIFIED |
| 7 (X5V4) | no PI DMA start while `sd_hold` or an SD read is in progress; no SD start while the PI is busy | VERIFIED |
| 8-11 | reachability guards (the run completes; ISR issued a load; poll issued a load; SD job ran) | REACHABLE |

Counterexample P1 (`counterexample_p1_*_n1.txt`, minimal; `_n6.txt`, full ring): the ISR completes the last load between the predicate's
`finalized` read (access #1) and its `pending` read (access #2); `pending=0`, nothing left to issue, so it reports a stall for a load
that just finalized. Access numbering inside the loop test: #0 the `while (finalized <= k)` read, #1 predicate `finalized`, #2 `pending`, then
the reads inside `w7_chain_may_issue`.

## Bound and assumptions (state this with any result)
Loads 1, 2, 6 (one token = the real ring: 3 slots wrapped by loads 3-5), 12, 18 (two and three tokens); 12 passes per token;
wait-loop spins 1 (WIDE rows: 2), fairness drain rounds 3 (WIDE: 4), <= 3 injected env steps per shared access (WIDE: 4).
**Fairness (P6):** after the spin budget the hardware completes the in-flight DMA and main keeps polling (the ROM's wait loop does the same
until its 1.5 s timeout), and the x5v4 SD deadline eventually forces the job. Without it a stuck DMA trivially starves the loop.

## Mutation self-test
`run_checks.py` builds nine deliberately broken copies of the production headers (slot-free always true / off by one, poll skips the busy
check, `may_issue` ignores pending / stopped / `sd_hold`, poll never issues, predicate reads `finalized` first, predicate treats `sd_hold` as a
stall) and requires each to be killed by its property. A first version of the builder silently applied only two of them; the survivors exposed
that, which is why the self-test is part of `make check`.

## What this does NOT prove
- Physical timing, DMA latency, PI/RI/RSP contention, SC64 behaviour: none modelled. Hardware completion is an unordered event.
- Cache coherence: `dma_done` (post-fence invalidate) is an opaque hook; stale-D-cache reads of a slot are not modelled.
- Compiler reordering beyond `volatile`: shared accesses are sequentially consistent and in source order (the type substitution makes each
  access a step, so it also cannot see the compiler merging, hoisting or splitting accesses to non-volatile fields such as `ring.prev_*`).
- The MIPS interrupt path: Status.IE/EXL, interrupt masking latency, `PI_STATUS` acknowledge, edge vs level, lost or coalesced irqs, EPC/ERET,
  the real `p5_pi_isr` / `x5v4` ISR wrappers (trace hooks, `p5_active`). The irq is a single latched flag cleared at ISR entry.
- The main-thread model is a transcription of the ROM's call order; drift between it and the ROMs is not detected. Review it against
  `w7b_main.c` / `x5v4_main.c` when those change.
- Bounds above; any state beyond them (more loads, longer spins) is unchecked. The PI "DMA|IO busy" pair is one busy bit.
- Properties not stated here (data correctness of the loaded bytes, SD LBA math, Engram numerics).

## Tools tried (survey section 3 order) and why a custom checker
- **ESBMC**: release zip 8.6 (`/Volumes/NVM/AI Agent Runtime/tools/esbmc-8.6`, removed) links Homebrew z3 5.1/boost/llvm@21 that this host lacks;
  `brew install esbmc` (8.6.0, `/opt/homebrew/bin/esbmc`) runs, but it switches contexts only between statements, so the `&&`-chain race is
  invisible: it reports VERIFICATION SUCCESSFUL on `tool_evidence/esbmc_misses_planted_race.c` (a 20-line replica of the v2 bug using the
  production header), and a first harness at 2 loads took 5 min with a context bound that also hid the bug.
- **CBMC 6.11.0** (`brew install cbmc`): refuses pointer-based shared access ("pointer handling for concurrency is unsound"); with
  `--no-standard-checks` it ran but produced an impossible trace (`hw_busy=1`, no writer), so none of its verdicts were used.
  `tool_evidence/cbmc_pointer_concurrency.c`.
- So `isr_race_mc.cpp` (about 400 lines, explicit-state) is the checker; its credibility rests on the planted-bug counterexample and the
  mutation self-test, not on a tool pedigree. Senior review of `isr_race_mc.cpp` and the ROM-order transcription is the next step; ESBMC/CBMC
  stay candidates once they handle intra-expression preemption of pointer-accessed state (or the headers are split into one access per statement).

# Task: bounded model check of the interrupt-chained PI ring (schedule tooling step 1) (2026-10-20 20:5x PDT)

From `t64-codesign`. Owner (20:33, verbatim): "We have to get the overlap and buffer schedule flawless. Any tooling / simulation
to help us do this would be great and we can get senior reviews on it over time." Survey: `2026-10-20_schedule_tooling_upstream_survey_v1.md`
(7479b19), section 3. This is its first integration: a model checker over the production C state machine, not a re-implementation.

## Target
`benchmarks/n64/w7_overlap_v1/w7_chain.h` (+ `w7_ring_sched.h`), included unchanged. Known bug to rediscover: v2's stall
predicate read `finalized` first; the ISR completed the last load between that read and the `pending` read, giving a false
`p5_deadlock` (W7 results note, B v2 s8). The fixed `w7_chain_stalled()` reads `finalized` last.

## Model (single-core interrupts, faithful to the comment block in w7_chain.h)
- Threads (ESBMC or CBMC pthreads): **main** (wait loop + `w7_chain_poll` with interrupts masked = atomic section + the consumer
  that reads slot data only for ids < `finalized` and then releases the slot as the ROM does), **hw** (nondeterministically
  completes the in-flight DMA: busy -> 0, raises irq; may fire while main is masked), **isr** (atomic body = `w7_chain_isr`; may run
  only when an irq is raised and main is not masked). Main is preemptible at every shared access outside masked sections.
- Hardware stub through `w7_chain_hw`: `dma_start` fails if busy; tracks which slot each load writes.
- Bound: 4-6 loads, the ring's real slot count; loop unwinding just enough; report the bound.

## Properties (each a separate assert, each run as its own check)
1. Old predicate (copy it into the harness as the mutant: `c->finalized <= k && !c->pending && !w7_chain_may_issue(c)`): the checker
   MUST find a counterexample (false stall while load k still completes). Save the trace.
2. Production `w7_chain_stalled`: no false stall (stalled => k truly never finalizes) under all interleavings.
3. Positive control: with `stopped=1` set before load k issues, the production predicate MUST report the stall (reachability).
4. At most one DMA in flight (`in_flight <= 1`, `max_in_flight <= 1`); no PI start while busy.
5. Buffer safety: a slot is never DMA-written while the consumer is reading it or before the consumer released its previous load;
   the consumer never reads load k before `finalized > k`.
6. Liveness under the bound: every load finalizes if the hardware eventually completes each DMA (assert at the end of the bounded run).
If `benchmarks/n64/heldout_x5_v4/x5v4_chain.h` is **committed** when you finish (another worker is writing it now; do not edit it),
add the same harness for it plus 7: no PI DMA start while an SD read is in progress and no SD start while PI is busy. If it is not
committed, add a `make` target stub and say so.

## Tooling
ESBMC first (survey pick): release binary for macOS arm64 under `/Volumes/NVM/AI Agent Runtime/tools/esbmc-<version>/` (never
home or hidden dirs). If ESBMC does not install or run within ~15 min, use CBMC (`brew install cbmc`) with the same harness
(macro-wrap the atomic/assume intrinsics). Record version, install path, and why if you fell back.

## Deliverables
`benchmarks/n64/verify/isr_race_v1/`: harness .c, Makefile (`make check` runs all properties), `run_checks.py` (asserts property
1 fails with a counterexample, 2-6 pass, 3's reachability holds; prints per-property verdict, bound, wall time), saved
counterexample for 1, README (model, assumptions, what it does NOT prove: physical timing, cache coherence, compiler
reordering beyond volatile, the MIPS mask/EPC path). Label results ANALYTIC (model check), never MEASURED.
Run `bash scripts/check_upstream_main_only.sh`; commit with `git commit -m "..." -- <your paths>` (shared checkout: never
`git add -A`); push to main. Do not touch the console, the x5 v4 files, or any ROM.
Final message: commit sha, per-property verdicts, tool + version, wall time, anything the harness could not model.

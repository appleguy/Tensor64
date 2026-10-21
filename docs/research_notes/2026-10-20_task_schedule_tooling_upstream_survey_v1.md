# Research task: tooling to make the N64 overlap and buffer schedule flawless (upstream-first survey) (2026-10-20 20:4x PDT)

From `t64-codesign`. Owner 2026-10-20 ~20:3x (verbatim): "We have to get the overlap and buffer schedule flawless. Any tooling /
simulation to help us do this would be great and we can get senior reviews on it over time."

## The system to schedule (facts; read the files for detail)
One decoded token on a physical N64 = a static schedule over 4 engines sharing RDRAM: VR4300 CPU (8 KiB D-cache, manual cache
maintenance before/after DMA), RSP vector unit (fed by a command queue; ~0.9-1.0k ticks per-command overhead), one PI DMA channel
from SummerCart64 SDRAM (14.76 MB/s, one DMA in flight; completion interrupt), and SD-card reads via the SC64 (0.889 ms per 512 B,
serialized with PI DMAs). Weights stream through a 3-slot ring of layer buffers; the next DMA is issued from the PI interrupt
(`benchmarks/n64/w7_overlap_v1/w7_chain.h`, `w7_ring_sched.h`, host test `test_w7_sched.c`); an ISR/wait-loop race survived host
tests and was found only on the console (`docs/research_notes/2026-10-20_w7_overlap_results_v1.md`, ROM B v3 section). The
current simulator prices schedules analytically (`codesign/tools/capacity_candidates_v1.py`, ring/group schedule functions around
lines 900-1100). A held-out ROM being built now records a per-event timeline (CPU stages, RSP commands, PI/SD transfers, ISR,
fences, slot states) and exports Chrome Trace Event JSON (`docs/research_notes/2026-10-20_task_heldout_x5_v4_combo_sd_trace_v1.md`).

## Questions
1. Schedule simulation: mature, maintained tools for trace-calibrated discrete-event simulation of multi-engine DMA/compute
   pipelines with buffer lifetimes (e.g. SimPy, salabim, SystemC/TLM, gem5-style models, dataflow SDF tools such as SDF3), and
   how others validate such models against hardware traces. Which is the smallest useful integration for a ~1k-event/token
   static schedule in Python?
2. Schedule optimization: methods that search the schedule itself (operation order, chunking, slot count, prefetch distance, SD
   read placement) under resource, buffer-capacity and deadline constraints: OR-Tools CP-SAT (no-overlap, cumulative, reservoir
   constraints), ILP/modulo scheduling, Halide/TVM/polyhedral double-buffering, Cell BE SPE / DSP ping-pong DMA practice. What fits
   a static per-token schedule with ~100-300 RSP commands and ~12-20 DMAs?
3. Correctness of interrupt-driven DMA chains: tools that find ISR/main-loop races in small embedded C (CBMC / ESBMC with
   interrupt modeling, TLA+ / PlusCal, SPIN / Promela, Frama-C, KLEE, systematic interleaving test harnesses). Which would have
   caught the W7 time-of-check/time-of-use race, and what does a first harness for `w7_chain.h` look like?
4. Timeline review: trace formats and viewers (Perfetto / Chrome Trace Event Format, others) and diffing measured vs simulated
   timelines; how senior reviewers can review a schedule from a trace.
5. A recommended stack for Tensor64: per question, the pick, the rejected candidates with reasons, maturity evidence (release
   cadence, maintainers, license), and a concrete smallest first integration step with its acceptance test.

## Depth bar
Open >= 25 primary sources (official docs, papers, repos; not blog summaries alone) and keep a search log. Label every claim
REPORTED (with source), ANALYTIC or HYPOTHESIS. Finish with a fact-check pass over the claims the recommendation depends on.

## Output
`docs/research_notes/2026-10-20_schedule_tooling_upstream_survey_v1.md` (+ search log appendix). Commit only that file with
`git commit -m "..." -- <path>` after `bash scripts/check_upstream_main_only.sh` (shared checkout; never `git add -A`); push to
main. Final message: commit sha + the recommended stack in 5 lines. Read-only otherwise: do not modify code.

# Tick with Perfetto and CP-SAT: status and first results (2026-10-24, 00:5x AM PDT)

Owner question (2026-10-23 late): "Is Tick using CP-SAT and Perfetto yet?" Answer before this note: Perfetto only for self-replay overlays of measured traces (`perfetto_overlay.py`, `cli.py --perfetto-dir`, explicitly "never predictions"); CP-SAT not at all (shortlisted in `2026-10-20_schedule_tooling_upstream_survey_v1.md`, "OR-Tools CP-SAT 9.15", never built). Upstream-first is satisfied by that dated survey; nothing new was built that OR-Tools or Perfetto already provides.

## Perfetto: SIM-TICK beside MEAS-PHYS (commit e96e6f39)

`codesign/event_sim/perfetto_sim_vs_phys.py` writes one Chrome-trace JSON (open at ui.perfetto.dev) with process 1 = Tick prediction and process 2 = the capture's own verifier trace, each clipped to one token period and shifted to 0 ms, lanes CPU / ISR / RSP / PI / SD / CPU wait, every event tagged `args.source`. 8 tests (`test_perfetto_sim_vs_phys.py`). Driver for A2: `codesign/tools/a2_fastpi_posthoc/perfetto_a2.py`. Output lives in Private `working/heldout_x5_v6_a2moe/perfetto_sim_vs_phys_20261024/`.

Example, a2f_r1 `p5_steady`, token position 1 (SIM = v1 inputs, same rate ratio, no refit): `forced_at="token_end"` SIM 931.03 vs MEAS-PHYS 907.59 ms (+23.44); `forced_at="pass_end"` SIM 904.67 (-2.92). CPU-wait lane 528.9 vs 528.7 ms, RSP 470.4 vs 471.2, PI 817.1 vs 823.5 (pass_end). The CPU lane is not comparable (measured stage spans enclose their waits).

## CP-SAT: SIM-CPSAT token schedule (this commit)

`codesign/event_sim/cpsat_schedule.py` builds the dependency graph from the same calibrated program Tick runs (CPU order, FIFO RSP, serial PI, fences, 3-slot ring) and solves it with OR-Tools CP-SAT 9.15 in two stages (optimal finish with bound, then earliest event times). Scope v1: non-SD `p5_steady` only; SD, router, overlap and MoE programs raise `CpsatError`. Env: `/Volumes/NVM/AI_Agent_Runtime/python/tick-cpsat` (Python 3.14, README inside) because ortools has no cp315 wheel yet; run `python -m codesign.event_sim.cpsat_schedule` there. Tests: `test_cpsat_schedule.py` (5; hand-computed synthetic cases, ring-depth knob, rejection of unsupported programs, equivalence with Tick on the real baseline; skipped without ortools).

**Reproduction.** Tick `p5_steady` period 933.3475 ms; CP-SAT 933.3475 ms, status OPTIMAL, bound equals optimum; an independent longest-path walk agrees to the tick. Token starts differ from Tick by a constant 1,999 ticks (0.043 ms = one ISR duration) from token 1 on, so spacing between tokens is identical. Cause not traced further (an ISR-sized delay before token 1 in Tick). The model charges no CPU time for ISRs (it keeps the ISR gap in the PI chain); Tick preempts CPU work with 6 ISRs in tokens 1-3 (2 per token) and the period is unchanged because the CPU has slack while the run is PI-bound. For a CPU-bound case this omission would matter.

**Optimum and headroom (SIM-CPSAT, fixed ROM program order; HYPOTHESIS until a ROM changes):**

| question | result |
|---|---|
| optimum vs Tick | 0.000 ms: with the program order fixed, as-soon-as-possible is optimal, so Tick's schedule is already the optimum for issue timing |
| ring depth 4, 5, 6 | 0.000 ms: no headroom; the PI chain is back-to-back from the first load (only a 26 ms warm-up gate on load 1243) |
| PI busy per token | 932.9 ms of a 933.3 ms period (about 100%): the baseline is PI-bound |
| PI free (loads cost 1 tick) | floor 823.73 ms (-109.61 ms, -11.7%) = Tick's own fence-wait total; set by CPU work 356.3 + RSP 467.1 = 823.4 ms serialised (submit then wait, no CPU/RSP overlap in this ROM) |
| RSP or CPU 2x faster while PI-bound | |change| < 0.02 ms |

Reading: below 933 ms the baseline needs less PI time per token (fewer bytes, faster PI: measured -51 ms with fast DOM1 on A2), down to 823.7 ms; below that only CPU/RSP overlap restructuring helps (the overlap ROM measured -74.8 ms). Ring depth and schedule shuffling alone give nothing here. No headroom number is a prediction for a new ROM; it bounds this program.

## Not done yet (next, in order)

1. CP-SAT with real discrete choices: where to place the SD service (pass boundary) and the deferred router chunks (these are the knobs Tick extensions already expose); needs SD/router instruction kinds in `extract`.
2. Optional ISR CPU charge (preemption) so token starts match Tick exactly and CPU-bound cases are covered.
3. Perfetto: emit the SIM side for each frozen prediction as a matter of course (today a post-hoc driver per case).

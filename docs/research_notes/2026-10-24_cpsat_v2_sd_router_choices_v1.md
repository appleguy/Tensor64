# CP-SAT v2: SD service placement and router chunk placement as discrete choices (SIM-CPSAT vs SIM-TICK)

2026-10-24 ~2:2x AM PDT. Code: `codesign/event_sim/cpsat_schedule.py` (`extract_hold`, `solve_hold`, `solve_hold_fixed_point`, `report_hold`). Tests: `test_cpsat_schedule.py` (11; env `/Volumes/NVM/AI_Agent_Runtime/python/tick-cpsat/bin/python -m pytest`; the 3-minute sched test needs `T64_CPSAT_LONG=1`). Evidence: `codesign/event_sim/results/cpsat_v2_hold_report_20261024.json` (`python -m codesign.event_sim.cpsat_schedule hold 900`). All numbers are SIM; none is a physical N64 measurement. Freezes unchanged, no refit, no contention term, Sum untouched.

## What is modelled
Case `p5_sd8_hold_steady` (A2 MoE, SD 8 hold, deferred router `forced_at=pass_end`), calibration P1G + P2G (freeze `a2_pifast_v2_passend`). CP-SAT chooses, per token, **which service hook hosts the SD job** (`hold` hooks: token start or the pass-1 deadline; `sched` hooks: also every stage begin, RSP wait end and fence begin before the deadline, 54 per timed token) and **how many of the 400 router chunks run in each fence wait** (rest forced at the last PASS_END, gating the next token's loads on their 40-chunk layer routes). Every time is a max-plus function of those choices; the objective is the finish of token 3.

## Results (period = steady token period, ms)
| mode | status | period | vs Tick hold | vs Tick sched | SD hooks (us after token begin) |
|---|---|---|---|---|---|
| Tick hold (SIM-TICK) | | 956.38544 | | | begin / deadline |
| Tick sched (SIM-TICK) | | 946.439968 | +9.9455 | | 0, 26875, 26937, 27100 |
| CP-SAT, Tick's own rules (`sd=hold`, `router=tick`) | OPTIMAL | **956.38544** | 0 | | identical to Tick; token starts differ by **0 ticks** |
| CP-SAT, free SD over hold hooks | OPTIMAL | 956.38544 | 0 | | Tick's rule is optimal |
| CP-SAT, free SD + free router over hold hooks | OPTIMAL | 956.38544 | 0 | | all 400 chunks run in fence waits (400/0) in every token |
| CP-SAT, free SD over sched hooks | OPTIMAL | 946.439968 (ISR-consistent) | **+9.9455** | 0 | 0, 26875, 26937, 27100 = Tick sched |
| CP-SAT, free SD + free router over sched hooks | OPTIMAL | 946.426144 | +9.9593 | +0.0138 | 0, 30882, 30196, 30358; chunks 400/0 |

Headroom: the hold policy leaves **9.95 ms/token** on the table that stage-checkpoint hooks recover (the SD starts ~15 ms earlier, when the in-flight preload completes at ~26.8 ms instead of waiting for the +42.1 ms deadline). Tick's sched policy already takes it: the ISR-consistent CP-SAT optimum equals Tick sched to the tick, with the same hooks. **Router chunk placement has zero headroom**: with the weight PI as the bottleneck, running every chunk inside the fence waits is optimal in every mode.

## Caveats (read before quoting)
- **ISR charges are a pinned approximation.** A PI completion costs the CPU an ISR where it lands, which depends on the SD hook, which depends on the pins; the pin sets can cycle. Across iterates the sched period ranged 946.412-946.440 ms (0.028 ms; `isr_history`, `isr_period_range_ms`). The earlier "946.426 converged in 7 iterations" came from a start with empty pins; the report run (start from Tick-rule pins) converged on 946.439968. Two self-consistent solutions therefore exist; the 0.014 ms gap to Tick sched is **below the model's ISR fidelity and is not a finding**. The robust numbers are the 9.9-10.0 ms headroom over hold and "Tick sched is within ~0.03 ms of optimal".
- A non-deadline hook runs with no waiting; the SD load window is win=6; the gate-chunk ISR edge is ignored; `rom_order` stays off (Tick default). The model uses calibration P1G+P2G only; no held-out score is claimed.
- OPTIMAL is for the final pin set of each fixed point, not a proof over the pin trajectory.

## Solver notes (so the next run is not slow)
Earlier "UNKNOWN after 400 s" results were **presolve** exhausting the time limit (probing and symmetry detection took >70 s of 74 s on the sched model), not search failure. Both are now off by default in `solve_hold`; the hinted sched solve proves OPTIMAL in ~16 s. Free solves get a complete hint (`hint_all`): the Tick-rule schedule re-solved in the free model (same structure). Owner (A41): long CP-SAT runs are fine when they can find better timings; `time_limit_s` is a per-call knob and `report_hold` defaults to 3600 s.

## Open
Fast-ROM layout vs contention for the ~3 ms/token bias: see `2026-10-24_fastpi_bias_layout_vs_contention_v1.md` (contention REFUTED as main cause, layout UNDECIDED; causal ROM-rebuild test gated).

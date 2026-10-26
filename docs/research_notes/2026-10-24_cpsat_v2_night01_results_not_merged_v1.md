> **Reconciliation banner (2026-10-26, t64-codesign).** This note came from the detached `chatgpt-night01-cpsat-v2-finish` worktree (commits 4db7e471, 9656b48e, bbe54301, 2026-10-24 02:24 to 03:04). Its code commits were **not applied to main**: they conflict with the CP-SAT v2 implementation already on main (`fix_sd`, `hint_all`, `solver_params` in `codesign/event_sim/cpsat_schedule.py`; main commits 3b4aaed4, 010163ee, 858ab76b; main's note is `2026-10-24_cpsat_v2_sd_router_choices_v1.md`). The numbers below were produced by that unmerged code and were **not reproduced on main**; treat them as a parallel run, not a result of main's code. The three commits are kept in `/Volumes/NVM/AI_Agent_Research/research/repository-hygiene/tensor64-cleanup/recovery/detached-chatgpt-night01-bbe54301.bundle` and in the rescue bundle under `recovery-lanes/`. Whether main's v2 reproduces these optima (in particular the empty-ISR hook false-gain guard) has not been checked.

# CP-SAT v2: A2 SD hook and router placement (2026-10-24)

**Status:** Partial: Hold and free-router optima certified for their fixed-point ISR instances; the **unrestricted** 54-hook Sched optimum is **NOT certified**. This is **SIM-CPSAT**, not MEAS-PHYS or SIM-SUM. Tick reference is **SIM-TICK**. No console, SC64, remote GPU, or paid calls were used.

## Inputs and results

Calibration: `codesign.event_sim.freeze_c.CROOT` P1G sessions P1 (five), P2G P2 (three), `calibrate("p5_sd8_hold_steady", capture_root=CROOT, sessions=P1/P2)` and `router_calibration(P1,P2)`. The four-token A2 deferred-router model uses `RouterPlacement(...,"defer",forced_at="pass_end")`, `stage_check=True`; source: `codesign/event_sim/{freeze_c.py,resim.py,router_extension.py,cpsat_schedule.py}` (see `extract_hold`, `solve_hold`, `solve_hold_fixed_point`, `landings`). Solver OR-Tools 9.15.6755, integer ticks (46,875 ticks/ms). Starting worktree commit `e38d5a0fcd62ee6b49fe715dd5eedd4c4c849afa`.

| Schedule | Evidence | Period ms/token | Final TOKEN_END tick | Solver statement |
| --- | --- | ---: | ---: | --- |
| Tick A2 Hold | SIM-TICK | 956.385440 | 178714156 | reference |
| CP-SAT fixed Hold hooks and Tick router | SIM-CPSAT | 956.385440 | 178714156 | OPTIMAL, exact Tick reproduction |
| CP-SAT free SD over Hold hooks, Tick router | SIM-CPSAT | 956.385440 | 178714156 | OPTIMAL, **0.000000 ms headroom** |
| CP-SAT Hold hooks, **free router** chunk counts | SIM-CPSAT | 956.385440 | 178714156 | OPTIMAL, **0.000000 ms headroom** |
| Tick A2 Sched | SIM-TICK | 946.439968 | 177314600 | reference; 9.945472 ms faster than Hold |
| CP-SAT Tick Sched **hook choices pinned** | SIM-CPSAT | 946.439968 | 177314600 | OPTIMAL within pinned choices, exact Tick reproduction |
| CP-SAT **all** Sched hooks free | SIM-CPSAT | **UNPROVEN** | **UNPROVEN** | previously UNKNOWN after 105 s; pinned solve does not certify unrestricted optimality |

Free-router Hold result: 400/400 router chunks scheduled in fence waits for every modeled token, 0 forced. No extra headroom **within the modeled Hold-hook/ISR-pinned setup**.

The pinned Sched service-hook witness, measured relative to **each token's own TOKEN_BEG** in the simulation (not physical timing):

| Token | Event index | SD hook | Start ticks | Relative microseconds |
| ---: | ---: | --- | ---: | ---: |
| 0 | 0 | token_start_idle | 0 | 0.000 |
| 1 | 527 | stage_checkpoint | 45610504 | 26875.221 |
| 2 | 1047 | stage_checkpoint | 89974768 | 26936.917 |
| 3 | 1567 | stage_checkpoint | 134349776 | 27099.755 |

## Proof scope and caveats

- Hold and free-router reported OPTIMAL bounds match makespan **with frozen ISR charges**; `solve_hold_fixed_point` reclassifies PI-completion ISR landings, then repeats until pins agree (both real Hold/router-free runs converged in two passes). Global optimization across all possible *alternative ISR pin maps* is **not separately proved**.
- A non-deadline SD hook starts without waiting for PI; only the deadline hook may wait. Weight-PI is held from preceding last PASS_END until SD service ends. The modeled lookahead window is **six** loads per token.
- The 400 router chunks share an evenly distributed CPU-time assumption taken from P2G-P1G; that per-chunk distribution is not independently instrumented. The **chunk-gate ISR edge** is ignored. These may matter for physical implementation.
- The 54 sched hooks per timed token include token begin, STAGE_BEG, RSP_WAIT_END, FENCE_BEG, and deadline; token 0 has two choices. The pinned Sched result is a known feasible upper bound, **not** a proof that no other hook wins.
- A2 fast-PI is MIXED by held-out evidence, not universally validated; this calculation uses P1G/P2G input timing and must not be sold as a fast-PI or hardware improvement. See `codesign/event_sim/README.md` and `docs/research_notes/2026-10-24_tick_stack_report_v1.md`.

## Follow-up: one-token decomposition and ISR accounting (2026-10-24)

A restricted search with all 54 hooks free on **token 1 only**, the other tokens held to Sched's known hook choices, and **empty ISR pins** reached `OPTIMAL 177305528` ticks. Crucially, the **same** empty-pin solve with *all hooks pinned to Tick Sched* independently reaches `OPTIMAL 177305528` ticks. The apparent 9072-tick (0.193536 ms) reduction relative to Sched's `177314600` finish was **an omitted-ISR artifact**, not a schedule improvement. `test_v2_empty_isr_sched_baseline_misleads` locks this comparison.

With ISR pins converged from the pinned Sched witness (10 work segments and 12 waits populated), the token-1-free subproblem returned `OPTIMAL 177314600` ticks and exactly matching lower bound with the other token hooks pinned. Its chosen alternative token-1 hook was event **533**, versus Tick's **527**, but ISR landings did **not** match the frozen pin map; this is a **fixed-pin lower bound only**, not a physical or even ISR-converged counterexample. There is no established headroom from either experiment.

A trial replacement of the router's `AddElement` chunk tables with an equal-chunk linear/min representation was **reverted**: the 54-hook token-1 diagnostic returned `UNKNOWN` at 45 s under that reformulation (where the original table form had solved at 70 s). It did not improve proof throughput and was not retained.

A final solve with **all 54 hooks free for tokens 1–3**, router Tick-fixed, and the **ISR pin map from the converged Sched witness frozen**, returned `UNKNOWN` (solver wall **217.583 s** despite a nominal 180 s cap, 12 workers; zero objective bound, no certified incumbent). Log: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-020017-a965/cpsat_v2_full_pinned_isr.log`. Thus even a fixed-pin global Sched proof was **not completed**, and a global proof over all ISR maps is strictly more demanding.

## Complete-schedule CP-SAT hints (turn 4)

`solve_hold(..., hint_solution=ref)` now reconstructs *all* model-variable values from a converged fixed-choice witness: CPU/RSP/PI event times, service one-hots and gate booleans, SD/PI statuses, router cumulative chunk work, and crossing-gate conditions. This is purely a **nonbinding search hint**; it does not restrict SD hooks. On the A2 Sched witness the full unrestricted model accepted **9016/9016 variables**; with `fix_variables_to_their_hinted_value=True` as an independent feasibility diagnostic, OR-Tools proved that exact assignment `OPTIMAL` in **0.074 solver seconds**, final tick **177314600**, with stable ISR pins. Log: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-020017-a965/turn4_full_hint_validation.log`.

Crucially, **that is not a global optimum**. With all 54 hooks still free per timed token and the Sched ISR pin map held fixed, the normal 12-worker optimizer returned `UNKNOWN` after **106.803 solver seconds**, with no incumbent or lower bound. A separate one-worker `HINT_SEARCH` trial also returned `UNKNOWN` after **109.552 solver seconds** (the nominal 55 s cap was exceeded on this host). Logs: `turn4_full_hint_search.log`, `turn4_hint_first_probe.log` in that same state directory. Therefore the complete witness improves reproducibility and initializes a rigorous feasibility test, **but does not satisfy the global proof requirement**. A future algorithm must handle the full hook/ISR decision space through a different decomposition or stronger propagation.

## Validation and continuation

Tests: `/Volumes/NVM/AI_Agent_Runtime/python/tick-cpsat/bin/python -m pytest codesign/event_sim/test_cpsat_schedule.py -q --disable-warnings` **14 passed in 221.98 s (0:03:41)** (the five v1 tests and nine v2 tests: hold, Hold-hook freedom, free-router, pinned Sched witness, synthetic hook, warm-bound regression, empty-ISR baseline regression, nonbinding full-hint synthetic optimum, and complete real-Sched witness replay). The allowed-hook diagnostic in `solve_hold` has an explicit restriction qualifier, preventing a constrained OPTIMAL from being mistaken for the full proof. The unrestricted 54-hook search also returned **UNKNOWN** after 125 s despite correct witness hints and upper bound 177314600 ticks.

Remaining: prove the globally free 54-hook Sched search OPTIMAL in <300 s with credible ISR treatment; report global hook choices and additional headroom if any. No canonical checkout or frozen prediction changes.

STATUS: CONTINUE

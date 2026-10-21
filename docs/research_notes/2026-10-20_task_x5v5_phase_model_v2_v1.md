# Task: ANALYTIC phase model v2 for the X5 v5 ROMs, calibrated on the v4 traces only (2026-10-20 22:0x PDT)

From `t64-codesign`. Host Python only (stdlib); no console. Output feeds predictions I freeze before the v5 console run, so use
NO v5 measurement (none exists yet). New file `codesign/tools/x5v5_phase_model_v2.py` + `codesign/tools/test_x5v5_phase_model_v2.py`;
leave `x5v4_phase_model_v1.py` unchanged.

## What v1 got wrong (MEASURED-PHYS, `docs/research_notes/2026-10-20_x5v4_physical_results_v1.md` "What the trace shows" + "verdict")
v1 fitted a 24.9 ms "untimed inter-step gap" and gave load L2 a head start. The trace shows: L2 (load 6t+2, slot 2) is released
and issued by `stream_token_end` -> `chain_token_end()` after pass 11 (before the head; prefill runs no head, so in the v4
last-token window L2 issues at TOKEN_BEG and completes one DMA later); L3 is slot-gated on pass 2 (26.5 / 27.1 ms PI idle);
L3-L5 then run back to back; the last-token window has no next-token loads. v2 has no free gap parameter: every term is a
quantity read from the v4 traces or the code.

## Model (follow the code, cite file:line in comments)
Schedule rules from `benchmarks/n64/heldout_x5_v4/x5v4_main.c`, `x5v4_chain.h`, `x5v4_ring_sched.h`: load k = step*6 + group*2 +
layer -> slot k%3, may issue when no DMA pending, chain not stopped/held, and load k-3 finished its last pass (retired at the
next pass start or at `stream_token_end`); ISR re-issues on completion; prefill steps have no head; `(i+1) % 16 == 0` prefill
steps quiesce the chain (PI drains, then resumes; model the drain, treat the untimed output as 0 ms of chain time); SD policies
tokstart / deferred exactly as in v4 (service points: pass-0 fence-wait loop when no DMA in flight; forced at the layer-pass-1
deadline; `stream_token_end` forced service). v5 additions, semantics fixed in
`docs/research_notes/2026-10-20_task_heldout_x5_v5_sd_hold_steady_v1.md` (read it; if `benchmarks/n64/heldout_x5_v5/` has landed
when you finish, check the code matches and report any difference): policy `hold` (hold armed in `stream_token_end` before
`chain_token_end`; at token start run the job at once if no DMA pending, else deferred service points) and `_steady` mode (4
timed tokens with head at positions 124-127, back to back, chain running across them; `steady_ms` = mean of tokens 1 and 2).

## Calibration (v4 captures only, `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/captures/*/trace/*.csv`, 3 sessions x 2 ROMs)
Per FFN width from the `p5` traces: per-pass CPU time (PASS_BEG..PASS_END minus fence waits, per pass index, ctx 127), embed,
head (STAGE events), per-load DMA time (PI issue -> complete), ISR cost. From the sd traces: SD job (SD_JOB_BEG/END), Engram
stand-in (ENGRAM_BEG/END). Prefill steps at other positions: scale the attention stage by ctx/127 (state the rule; attention
stage ticks per pass are in the STAGE events). Record each constant with its source file and the median over sessions.

## Outputs
1. `--validate`: rerun the 8 v4 cases (F1024 p5, p5_notrace, p5_sd8_tokstart, p5_sd8_deferred; F1344 p5, p5_sd8_tokstart,
   p5_sd8_deferred; ring_cr may be skipped with a reason) and print predicted vs measured median ms/token, residual %, plus
   L2 complete / pass-2 end / L5 complete times vs the table in the results note. This is in-sample; say so.
2. `--predict --json OUT`: for the 12 v5 cases (F1024, F1344 x `p5`, `p5_sd8_deferred`, `p5_sd8_hold`, `p5_steady`,
   `p5_sd8_deferred_steady`, `p5_sd8_hold_steady`): point ms/token (steady: tokens 0-3 + `steady_ms`), interval, deadline_hits and
   sd_pi_wait per timed token, PI busy % per token, and the binding resource (CPU or PI). Interval rule (fixed, not tuned):
   point +/- max(2 x the largest |in-sample residual| over the 7 validated cases, 1.5% of point), widened to cover a structural
   sweep you list (at least: hold job at token start vs at the pass-1 deadline; steady entry phase after the last quiesce; ISR
   cost 0 vs measured).
3. Tests: rules reproduce the v4 structure (L2 issue at TOKEN_BEG in the last-token window, L3 issue at pass-2 end, <= 1 DMA in
   flight, no SD read during a DMA), plus a hold test (load 6t+2 never issued between step t-1 token_end and step t's SD job end).
Label everything ANALYTIC in the module docstring and JSON. Write the JSON to `docs/research_notes/2026-10-20_x5v5_phase_model_output_v1.json`.
Git: `bash scripts/check_upstream_main_only.sh` first; `git add` only your files, `git commit -m "..." -- <paths>`, never `git add -A`; push to main.

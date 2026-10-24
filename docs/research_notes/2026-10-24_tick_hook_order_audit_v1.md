# Tick hook-order audit: M1-M8 checked against the ROM and applied as default-off options (2026-10-24, 00:3x AM PDT)

Owner: t64-codesign. Labels: SIM-TICK = Tick prediction; MEAS-PHYS = physical console capture; "source" = reading `benchmarks/n64/heldout_x5_v6/`. No freeze edited, no refit, Sum untouched, no console use.

Input: ChatGPT Web deep-review `zd 20261023-232037-07ad` (GPT-6 High, one task; REPORT.md + draft patch + draft tests in `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261023-232037-07ad/`). Its claims were not trusted: I read `x5v6_main.c`, `x5v6_overlap.h`, `x5v6_sd_stage_gate.h`, `x5v6_ring_sched.h`, `x5v6_chain.h` and `resim.py` myself for each item, then wrote the options and tests (commit 92ae9598).

## Dispositions

`TokenSim(..., rom_order={"M1",...})` or `rom_order="all"`; default `()` replays every earlier freeze (136 event_sim tests pass, were 113; the full A2 v1 and v2 freezes reproduce to the digit: 895.099 / -41.046 and 881.920 / -54.226). Each item is a separate flag so effects can be attributed. 23 synthetic tests in `codesign/event_sim/test_rom_order.py`; mutation-checked (with the options made no-ops, all 10 ROM-order and plumbing assertions fail).

| Item | ROM (file:line) | Tick legacy (resim.py) | Verdict | A2 effect (post-hoc) |
|---|---|---|---|---|
| M1 retire previous pass before the first-loop fence | `x5v6_main.c:1161-1175`, `680-684`; `x5v6_ring_sched.h:40-53` | release at PASS_BEG, after fence/cache/map | **CONFIRMED, applied** (release at FENCE_BEG, the nearest event after `chain_pass_start`) | 0.000 ms. Physical: 0 PI_ISSUE inside any of the 12 PASS_END to FENCE_BEG windows in a2f or a2c, so A2 never exercises it |
| M2 no SD service in a zero-iteration fence | `x5v6_main.c:1175-1188` (inside `while (chain.finalized <= k)`) | `FENCE_BEG` services if sched and idle, even when target loaded | **CONFIRMED, applied** | none: sched only, A2 cases are none/hold |
| M3 only GEMV waits offer the SD gap | `x5v6_main.c:296-300` vs `328-347` (`rsp_key`/`rsp_val` have no hook) | every `RSP_WAIT_END` | **CONFIRMED, applied** (kinds 0 and 3 only; kind = `arg>>12`) | none: sched only |
| M4 stage gate has no token-index test | `x5v6_sd_stage_gate.h:5-8`; `x5v6_main.c:249-259` | `current_token>0` | **CONFIRMED, applied** | none: sched + stage_check only |
| M5 overlap FFN ends with the SD gap hook | `x5v6_overlap.h:136-137` | no hook after `OVL_FFN` | **CONFIRMED, applied** | none: sched + overlap only |
| M6 hold asserted after `router_finish()`, not before | `x5v6_main.c:1250-1271` | `held=True` before `at_last_pass_end` | **CONFIRMED, applied** | hold-fast **+0.235 ms** (911.128 to 911.363); none and ctrl 0.000 |
| M7 forced SD service at token end | `x5v6_main.c:1263` | `ResimError` if `sd_pending` at `TOKEN_END` | **CONFIRMED, applied**, but unreachable in observed programs: `sd_pass1_ready` (`:1163`) always clears `sd_pending` when `sd_active`, so the branch only matters for counterfactual programs without `SD_JOB_BEG` | 0.000 ms |
| M8 last ring layer retired before the head | `x5v6_main.c:1250-1275`, `690-695` | `_release_last` at `TOKEN_END` | **CONFIRMED, applied** | 0.000 ms. Physical: 2 of 3 a2f tokens (no SD) show a PI_ISSUE inside PASS_END(19) to TOKEN_END (+13.8 and +32.3 ms after PASS_END), so next-token loads do start before the head; Tick reproduces those through router-gated issue, which is why M8 changes nothing here |

Nothing was rejected: every claim holds against the source. Corrections to the audit report: (a) its "+ / 0" Tick-too-long signs are pure-dependency guesses; M6 actually makes Tick slightly LONGER because the freed PI is then busy when the forced SD service waits for it. (b) It claimed pytest could not run; it can (`python3` default env has pytest and simpy). (c) Its draft patch is superseded: one flag for eight items, an extra `held` condition that adds nothing (`held` tracks `sd_pending` in Tick), tests not run. Draft files left in the zd directory untouched.

## Post-hoc use on the fast-PI ~3 ms bias (no refit; `codesign/tools/a2_fastpi_posthoc/`)

`rom_order_posthoc.py` runs freeze-v2 inputs (P1G r1-r5, P2G r1-r3, frozen ratio 0.76406) with every option subset. Result: the call-order options do **not** explain the bias. Best case is M6 on hold-fast: error -2.657 to -2.421 ms. p5 (no SD) is unchanged at -2.754 for every subset (PI-bound; the PI never idles at the boundaries M1/M8 move).

Localization from traces (`pi_load_cost_fast_vs_ctrl.py`, `stage_cost_fast_vs_ctrl.py`, 3 rounds each, p5_steady):

- **The per-load DOM1 hypothesis is not supported.** Measured fast per-load PI span 71.318 ms vs control 93.327 (ratio 0.76418); Tick predicts 93.327 x 0.76406 = 71.307: 0.011 ms per load, 0.11 ms per token. ISR total is 0.47 vs 0.50 ms per token. Nothing near 3 ms in the PI or ISR path.
- The residual is in **both** periods of A2 fast p5, including the one with no fence wait: period 1 to 2 SIM 904.668 vs MEAS 907.590 (+2.92), period 2 to 3 SIM 859.171 vs MEAS 862.900 (+3.73; fence 0.09 ms, PI 70% busy). So it is CPU/RSP-side time, not PI ordering.
- Where: fast minus control stage totals in period 2 to 3: ASOFT (stage 9, CPU-only softmax) **+1.26 ms (+1.6%)**, GEMV (3) +0.43 (this span encloses the RSP wait, which is +0.39 by itself), QUANT (2) +0.24, AQUANT (7) +0.15, NORM (1) +0.16 (period 1 to 2 the same shape: +1.31 / +0.65 / +0.48 / +0.27). Hold, period 2 to 3: +1.29 / +0.47 / +0.39 / +0.30. So a small broad CPU-side slowdown of the fast build, largest in the cache-heavy softmax; the stage differences are not an exact partition of the 3-4 ms (spans overlap). HYPOTHESES, untested: RDRAM contention at the higher PI rate, or the fast build's code layout. A Tick contention term would be a refit and is not added.

## Open

- A case that actually exercises M1/M8 (PI idle and slot-blocked at the group/token boundary: shallower ring or faster PI) would be the physical test; A2 cannot move them. The audit's `EV_CHAIN_PASS_POLL` probe is only worth building then.
- M2-M5 are sched-only; they await a sched case (the overlap sched freeze is the candidate), scored as a new pre-registered check, not a re-score.
- Ranked by this evidence, the ~3 ms bias is a CPU-stage effect in the fast build: next is a per-stage comparison with the PI idle (a2f hold) and a code-layout check (text addresses of `ASOFT`/`softmax` in the two ROM builds).

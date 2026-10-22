# Event token simulator v1, increment 1 results (2026-10-22)

**Lane:** C, co-design/validation. **Branch:** `agent/codesign-eventsim`, leased worktree only; no push, console, or canonical writes.

## Scope and verification

- New `codesign/event_sim/` package, pinned to **SimPy 4.1.2** at import, with integer CP0 ticks (46,875,000 Hz), and deterministic same-tick COMPLETE > ISR > CPU > ISSUE priorities, with insertion order tie-break.
- Trace CSV parser pairs token, stage, pass, cache, fence, RSP wait/submit, ISR, weight PI DMA, SD job/reads, Engram, and ring-slot transitions. A dependency-annotated graph keeps true operation IDs. Two initially READY slots originate before trace start.
- SimPy model: single CPU main preempted with `Process.interrupt`, RSP FIFO, shared PI/SD cart resource, at most one weight PI submitted, three slots with explicit retirement, and measured cache/fence/CPU stages in trace graph. Source-equivalent SD hold/sched service gates defined in `policy.py`.
- Resource-constrained self replay uses each hold capture's **own measured issue times and durations**, not any held-out policy or calibrated scheduling inputs. RSP submit-to-wait-end is an **upper-bound proxy** because the trace does not mark actual RSP idle.
- Perfetto JSON pairs **MEASURED-PHYS** capture tracks and **SIM_SELF_REPLAY** tracks using the existing `tensor64_codesign/perfetto.py` trace helpers. The strict Chakra plan-node ID exporter is available through `perfetto_bridge.py`; no guessed raw-trace-to-Chakra IDs.
- Command: `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/eventsim-venv/bin/python -m pytest codesign/event_sim -q`. **SIM test result: 20 passed in 1.43s** on the Mac Pro.

## Acceptance 1: synthetic exact-tick tests

PASS: CPU/RSP concurrency (CPU 0-100, RSP 10-80), one in-flight PI rejection, PI 0-17 blocking SD issued at 4 until 17 (SD 17-24), 3-slot loading/ready/consume/reuse, ISR at tick 30 for 11 ticks extending 100 ticks CPU work to 111, RSP FIFO, and same-tick ordering. These are **SIM synthetic** fixtures, not physical measured durations.

## Acceptance 2: three physical hold sessions, self-replay only

The physical trace metric is the mean of TOKEN_BEG periods 1→2 and 2→3, **not** four-token window/4. The SIM replays the *same* timestamps and measured operation durations, so matching wall time **is a consistency check, not validation of a predictive latency model**.

| Private capture `captures_stage_boundary/<session>/trace/p5_sd8_hold_steady.csv` | MEASURED-PHYS ticks/token | SIM self-replay ms/token | Self-replay error | PI+SD+RSP resource intervals matched |
|---|---:|---:|---:|---:|
| `20261022T155408Z_g5l2_stage_s1` | 44,586,615 | 951.181120 | 0.000% | 718 / 718 |
| `20261022T160240Z_g5l2_stage_s2_attempt1` | 44,588,582 | 951.223083 | 0.000% | 718 / 718 |
| `20261022T161111Z_g5l2_stage_s3_attempt1` | 44,585,893 | 951.165717 | 0.000% | 718 / 718 |

All three SIM CPU/ISR aggregate walls equal the observed main-event wall to **0 CP0 ticks**. Self-replay error for every per-token wall is also **0 ticks** by construction.

Physical input SHA-256 for each CSV, respectively:

- s1: `1ea36a3590b1434b29380f272ac506f51ae08ab0e402145c16368ee61e7be9a8`
- s2: `3f568ea8585bdc7a03170c13e36577308b528c7abc95c50d4b2fb71259fdab53`
- s3: `b1683f455b1662fa09fa38d2c0e26ed9cbfd1124170f738fdf33ffa03933d5f0`

Generated replay overlays are in `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/eventsim-perfetto/` (not committed; private capture-derived).

## Trace/policy ambiguities and limitations

1. `EV_PI_COMPLETE` is when completion was *observed* by main/poll or ISR, not necessarily hardware PI bus idle. Do not assign its late detection time to hardware DMA alone.
2. `EV_RSP_SUBMIT` and `EV_RSP_WAIT_END` bound the work and wait, but actual RSP start/end and CPU spinning versus blocked work aren't directly timestamped. The 648 RSP spans/session are upper-bound proxies and cannot independently predict displacement.
3. `EV_SLOT` contains only k modulo 1024, not the complete load ID. The first two READY events lack matching in-window LOADING and are explicitly treated as preloaded before the trace window. Slot *consumption* is inferred from ring policy, not directly emitted.
4. Main and ISR trace buffers are separate writers merged by CP0 tick on the host. Cross-writer equal-tick guest ordering cannot be recovered; deterministic simulator priority is a declared modeling policy, not physical evidence.
5. `EV_STAGE_BEG/END` includes decoder stage callbacks, and the stage-check hook calls SD service synchronously at the beginning of a stage when `begin && sched && pending && held && !dma_pending && !failed`. CPU work that the callback displaces cannot be isolated simply by subtracting an SD read duration from an observed stage. ROM C source establishes the gate, **not** the displacement cost.
6. Cache/fence spans are physically bounded CPU-thread intervals; the rest of CPU-thread gaps are **unattributed occupancy**, not proven useful CPU work. A future predictive scheduler must calibrate them from permitted traces rather than treating raw gaps as uniform compute.
7. Synchronous `cart_card_rd_dram` includes other uninstrumented software/MCU behavior; an ISR can be observed during an SD read without weight PI overlapping SD on the cart. The hold captures show no PI/SD read overlap.
8. Trace `detail` is empty in these captures. Stage IDs and RSP kinds are encoded in `arg`; detailed per-command latency, cache effects and true bus timing require extra evidence. The trace can compare *observed event spans*, not counterfactual hardware resource durations.

## Decision and next gate

**Acceptance 1: PASS. Acceptance 2: PASS (self consistency). Acceptance 3–5: NOT ATTEMPTED.** The predictive event model is not calibrated; therefore it cannot yet judge the **MEASURED-PHYS** SOL10 stage delta (-7.976 ms/token) versus **ANALYTIC** (-11.646 ms/token). Next increment: calibrate exclusively on SOL10 `p5_steady` and `p5_sd8_hold_steady`, construct counterfactual policy-driven issue/CPU intervals, commit frozen `p5_sd8_sched_steady` prediction plus SHA256SUMS before opening scheduled captures. A2 and other held-outs were not opened.

title: Tick architecture and full-stack status (2026-10-24)
summary: Tick is a deterministic event simulator of one N64 token: CPU, RSP, weight-PI DMA, SD service and the A2 router, driven by a calibrated program order. It reproduces control timing within 0.01-0.1 ms and the dense fast-PI case within 0.1%. A2 fast PI is mixed: no-SD p5 failed (20.3%), hold passed, and a ~3 ms/token fast-ROM bias remains. Contention is refuted as its main cause and layout is undecided. CP-SAT now reproduces Tick's hold period to the tick and is being used to size the SD-placement headroom (Tick's own sched policy already shows 9.9 ms).

Owner: t64-codesign. Written 2026-10-24 about 1:4x AM PDT at your request. Labels: **SIM-TICK** = Tick prediction, **SIM-SUM** = old analytical stage-sum simulator (frozen), **SIM-CPSAT** = CP-SAT schedule, **MEAS-PHYS** = physical N64 capture. SIM is never reported as measured. Sources: `codesign/event_sim/README.md`, `docs/research_notes/2026-10-24_*`, the cursor.

## 1. What Tick is

Tick (`codesign/event_sim`, module `resim.TokenSim`) re-executes one decode token of an N64 ROM as a dependency-driven state machine on SimPy. It is a counterfactual executor, not a replay: from physical captures it takes only **program order** (the sequence of stage, RSP, fence, pass, SD and token events) and **median durations per static instruction**. Measured issue or completion timestamps are stripped before scheduling, so every PI start, RSP end, CPU wait and SD start is produced by the model's own dependencies.

Components:

| component | what it models | source of numbers |
|---|---|---|
| CPU process | executes the program in order; work is preemptable by ISRs | per-instruction medians from 3 permitted traces (`p5_steady`, `p5_sd8_hold_steady`) |
| RSP | one FIFO engine; submit then wait | median RSP command ticks |
| Weight PI | serial DMA loads, one at a time, an ISR gap before the next issue, 3-slot weight ring (a load can issue only when its slot is retired) | median DMA ticks per load id; fast PI = same loads scaled by a measured ratio (0.76406) |
| SD service | a synchronous CPU job (346,900 ticks = 7.40 ms) that excludes weight PI on the cartridge bus | median |
| Router extension (A2 MoE) | 400 FP32 chunks per token (10 layers x 40), run inside PI fence waits or forced at the last pass end; next token's layer-j load waits for its 40-chunk route | P2G minus P1G router block, split uniformly |
| Overlap extension | opt-in CPU/RSP overlap (attention and FFN pipelines) | frozen overlap prediction, timing replication pending |
| Policies | Hold / Sched SD service rules (see glossary) | ROM source (`x5v6_*`) |

Time base: 46.875 MHz ticks. Output: per-token starts, the **period** = (start of token 3 - start of token 1) / 2 over four timed tokens (token 0 is warm-up), operation spans, counters. Same-tick events resolve in a fixed priority so runs are bit-reproducible. Extras: Perfetto export of SIM beside MEAS-PHYS (`perfetto_sim_vs_phys.py`), capacity and vocabulary what-if sweeps, a CLI that refuses unsupported shapes.

Discipline: every prediction is a **freeze** (committed, hashed, immutable) made before the physical capture is scored; no refit after scoring; `heldout_registry.json` records which case/domain is HELD-OUT-VALIDATED, EXTRAPOLATED, ANALYTIC-ONLY or REFUSED. Hook-order options M1-M8 (from a ROM source audit) exist but are default-off so old freezes replay unchanged.

## 2. Glossary

- **Token / period**: one decoded token; period = steady-state milliseconds per token (the metric the 1-2 tok/s goal rests on).
- **Pass / load / fence**: a pass is one layer evaluation; a load is one weight tile streamed from cartridge into RDRAM (A2 G5x2: 10 loads per token); a fence is the CPU wait until a load has landed.
- **PI (peripheral interface)**: the cartridge DMA path. **Fast PI** = DOM1 timing configured faster (ratio 0.764 of control). **Control (ctrl)** = default PI timing.
- **RSP**: the N64's vector coprocessor that runs the GEMV (matrix-vector) kernels; commands are queued FIFO.
- **ISR**: interrupt on PI completion; steals 1,296 ticks (27.6 us) of CPU and gates the next PI issue.
- **Ring (3 slots)**: the RDRAM buffer that holds in-flight weight tiles; a load cannot issue until the tile 3 loads earlier is retired.
- **SD job**: reading Engram table rows from the MicroSD behind the SummerCart64. It needs the cartridge bus, so no weight PI can run during it.
- **Hold (SD policy)**: at each token start the ROM sets a hold flag that **blocks new PI issue** and marks an SD job pending. The job is serviced at exactly two points: (a) the token start if no PI load is in flight then (reason `token_start_idle`); otherwise (b) the **pass-1 deadline** (`SD_JOB_BEG`, about 42 ms into the token in the A2 program), where the CPU waits for the in-flight load, runs the 7.4 ms job, then clears the hold. The hold is also asserted at the last PASS_END so an early-finishing load cannot start the next token's preload before the SD job. Cost: in A2 control, PI sits idle about 23 ms per token (load 1261 finishes about 26.8 ms into the token, the job does not start until about 42.1 ms).
- **Sched (SD policy)**: same hold flag, but the job may also run at any earlier hook: stage checkpoint, RSP-wait end, fence poll, overlap FFN gap, as soon as the PI is idle. Tick's Sched run serves it at the first stage checkpoint after the preload completes (about 26.9 ms).
- **Hook**: a ROM point where `sd_service` is polled. **Deadline hook**: the one that forces the wait.
- **Router (A2)**: the MoE expert router computed on CPU in 128-element chunks. **Defer** = chunks run inside fence waits (free while PI-bound); **block** = one CPU block. **`forced_at="pass_end"`**: the leftover chunks run right after the last layer pass (ROM order); the default `token_end` is kept for old freezes.
- **Engram**: the cartridge-resident (SD) learned memory table. **Stand-in** = untrained table with real layout and access pattern.
- **`p5_steady`**: the no-SD steady program. **`p5_sd8_hold_steady`**: the same program with the per-token SD job under Hold.
- **Held-out**: a prediction frozen before its physical capture was read. **Band**: min/max over calibration-session combinations, descriptive, not a CI.

## 3. Validation status (Tick, SIM vs MEAS-PHYS)

| domain | result | status |
|---|---|---|
| Dense G5x2xR2 F1344, real Engram, ctrl and fast PI | fast hold 836.201 SIM vs 835.497 MEAS-PHYS (n=3); paired fast-minus-ctrl errors +0.25 / +0.29 ms | HELD-OUT-VALIDATED |
| Dense G4x2xR3 F1344 ctrl | p5 +81.73 MEAS vs +80.13 SIM, hold +78.13 vs +76.05 (about 2%) | PASS n=3 |
| Dense G6, FFN 1600/1792 | source-generated sequencing | EXTRAPOLATED, not ROM-tested |
| A2 MoE (shared F704, 10 experts x 640, top-1), ctrl | hold 956.385 SIM vs 956.457 MEAS; p5 936.145 vs 936.766 | C physical gates PASS |
| A2 MoE fast PI, official freeze v1 | p5: -51.469 MEAS vs -41.046 SIM, error +10.42 ms (20.3%) **FAIL**, reproduced n=2 and n=3; hold: -42.601 vs -45.258 (-6.2%) PASS | MIXED, never whole-domain validated |
| Same, structure fix v2 (`forced_at="pass_end"`) | p5 error -2.76 ms (-5.4%) PASS; derived post-hoc from the same ROM pair, so it supports the mechanism but is not an independent held-out | credited as a check only |
| Overlap | frozen prediction 761.032 SIM; strict-verified n=1 only; timing replication pending | NOT a validated CLI choice |
| General MoE (top-k > 1, other widths), real Engram+MoE | parameter/image estimates only, no event time | ANALYTIC-ONLY |

**Open Tick bias (~3 ms/token, fast ROM only).** MEAS-PHYS minus Tick v2: fast hold +2.73 ms, fast p5 +3.37 ms; control +0.07 / +0.62. Diagnosis today (note `2026-10-24_fastpi_bias_layout_vs_contention_v1.md`): about 1.8 of the 3.4 ms sits in CPU-only stages (softmax +64 us/instance x 20 = 1.29 ms). **RDRAM contention: REFUTED as main cause** (85% of the softmax gap exists with weight PI idle; the control is the contended one yet faster; small PI-related share up to ~20% not excluded). **Per-DMA fixed PI cost: REFUTED** (span ratio 0.76418 vs 0.76406). **Code layout (I-cache aliasing): UNDECIDED**: compute functions sit at identical addresses in both builds, only glue moved, static conflict counts are 326 vs 320 lines. The causal test is a ROM rebuild with the glue at the control's addresses plus a console run (gated, mine to run).

**Capacity caveat.** Timing validation does not validate the capacity estimator: the dense fast ROM's manifest said 7,454,880 B, the strict capture reported a 8,126,704 B high-water (671,824 B under). Strict RDRAM budget 7,597,480 B, stretch 8,357,228 B.

## 4. CP-SAT and Perfetto (owner ask A37)

- **Perfetto**: SIM-TICK and MEAS-PHYS side by side per token (lanes CPU/ISR/RSP/PI/SD/CPU-wait, every event tagged with its source); 8 tests. Not yet emitted automatically per freeze.
- **CP-SAT v1 (`p5_steady`, committed)**: same calibrated program, OR-Tools 9.15. Optimum equals Tick: with program order fixed, as-soon-as-possible is optimal. The baseline is PI-bound (PI busy 932.9 of 933.3 ms); ring depth 4-6 gives 0.000 ms; with free PI the floor is 823.7 ms (set by serialized CPU 356 + RSP 467 ms), so below that only CPU/RSP overlap helps (measured overlap ROM: -74.8 ms).
- **CP-SAT v2 (today, commit d220582c, work in progress)**: SD service placement and router chunk counts become discrete choices on the hold program. Results so far (SIM-CPSAT): with Tick's rules fixed it reproduces Tick's hold period **exactly, 956.38544 ms**, with identical token starts and SD start ticks (ISR charges solved as a fixed point, 5 s). Free choice among the two Hold hooks is optimal at 956.385 ms (no headroom in Hold itself). **Headroom lives in Sched**: Tick's own Sched run gives **946.440 ms (-9.95 ms)**. The CP-SAT solve over all 54 hooks per token is still running into solver-time limits; a tighter bound is the next step. Router chunk choices are expected to be free at control PI rate (router fits inside fence waits) and are not yet run.

## 5. The rest of the stack, one line each

- **Physical**: Mac Pro owns the repo and console tools; N64 + Expansion Pak + SummerCart64 through `sc64_session` (shared lock, watchdog, park ROM, guest crash-recovery reboot). Strict verifier on every capture. Console is free now.
- **ROMs**: `x5v6` family (dense, A2 MoE, fast-PI builds, overlap, Engram ROWS12 packed rows); host replay and builders in `benchmarks/n64`.
- **Simulators**: Tick (only one I refine), Sum (frozen), Pipe (planned instruction-level pipeline/hazard tool feeding Tick; ChatGPT inventory grading dispatched 10-23), CP-SAT, Perfetto bridge, capacity and vocabulary what-if (16K vocabulary needs a non-dense head to fit RDRAM; GEMV and logits loops measured linear in rows).
- **Models**: A2 MoE shows a one-seed win over the dense partner (-0.0250 vs rule -0.0079; second seed cancelled by owner choice). Distillation: Qwen-derived 16K tokenizer is the design target (8K stays shipping); teacher survey ranks Flash-Next / Qwen3.5-35B-A3B / Gemma 26B as not statistically separated on the bakeoff; 9B teacher cache and KD runs depend on WRX GPU admission (state as of my cursor, 1:2x AM).
- **Training hosts**: WRX80 (Windows, 4090s plus GLM Flash) owned by wrx-lead; training by t64-training; Mac Pro does CPU dataset work.

## 6. What is next (mine unless noted)

1. Finish CP-SAT v2 (sched-hook optimum with a proven bound, router free run, tests, note, ledger). The Sched gain (about 10 ms/token in Tick on A2 hold) is SIM-TICK only and is not a measured number until A2 is captured under Sched.
2. Layout causal test for the fast-ROM bias (ROM rebuild + console, no reset expected).
3. Overlap timing replication and an M1/M8/sched case as new pre-registered checks.
4. Perfetto emitted per freeze; Pipe tool; vocabulary head quality test needs a GPU student trial.
5. Decision for you only if you want it: none open right now.

# Tensor64 program status — historical

**Historical snapshot only.** The current product, tokenizer and acceptance contract is the root [SPEC.md](../SPEC.md), with persona and curriculum requirements in [USER_REQUIREMENTS.md](../USER_REQUIREMENTS.md). The live plan and execution state are in Beads (`/Volumes/NVM/Beads`, the single work ledger): `t-train` (a real-data student shipped as an N64 ROM that matches its C sampler) and `t-demo` (five sustained generations on a real N64). Read them with `bd --readonly show t-train` and `bd --readonly show t-demo`. The former Paperclip plan, SCO-864 (Tensor64 major thread), is cancelled; Paperclip is a frozen archive. Source: [T-44 (source-of-truth repair)](https://mac.local/T/issues/T-44) and the mission-hierarchy review's Source-of-truth gaps.

## Superseded — 2026-11-05

The October 10 status and its former authority/queue statements are retained verbatim below. Their “active,” “current” and priority wording describes that historical snapshot, not today's assignments or runnable work. No measured numbers have been revised.

<details>
<summary>Tensor64 current program status — October 10 snapshot</summary>

# Tensor64 current program status

**Status date:** 2026-10-10  
**Authority: HISTORICAL as of 2026-10-29.** This status predates the Lightning teacher direction (2026-10-27) and the owner-directed RDRAM priority (2026-10-29). The live objective, missions and priorities are in the repository-root [`SPEC.md`](../SPEC.md); read it first. The hardware/co-design priority list below remains useful background only.
**Active execution queue:** [`ACTIVE_CODESIGN_EXECUTION_PLAN.md`](ACTIVE_CODESIGN_EXECUTION_PLAN.md). Use that document for named remaining work units, dependencies, and console serialization order.
**Agent portfolio routing:** [`PORTFOLIO_LANES.md`](PORTFOLIO_LANES.md). Agents should pick one coarse H/C/M/X lane while continuing to obey the Uxx dependency graph.

## Active mission

Tensor64 is now in a **hardware/model co-design phase**.

The immediate objective is to learn the physical Nintendo 64 well enough to design a language-model architecture around the machine, rather than continuing to optimize a pre-existing model architecture around constraints discovered after the fact.

The primary loop is:

> **measure physical hardware → fit/validate the co-design model → propose N64-native architectures → simulate their execution → prototype hardware-critical shapes even before checkpoints exist → train candidates → evaluate model quality → update architecture choices**

The end product is still a genuinely useful small language model whose inference runs on the Nintendo 64. The current work should maximize information toward that model choice.

## Priority order

### P0 — Physical telemetry and hardware characterization

Expand high-confidence physical measurements for effects that can change architecture or schedule decisions:

- cartridge PI service versus size, source placement, timing profile, and sustained stream shape;
- RDRAM/RI bandwidth and contention under CPU, RSP, PI, and SP-DMA combinations;
- CPU cache behavior, cache-maintenance cost, cached versus uncached access, and working-set transitions;
- RSP vector throughput by kernel shape, DMEM residency, instruction mix, and tail behavior;
- SP-DMA startup/throughput/alignment curves and interactions with RSP execution;
- synchronization, queue submission, interrupt, and ownership-transition costs;
- pairwise and multi-resource overlap, including interference rather than only yes/no concurrency;
- address/alignment/layout effects that could influence tensor packing;
- external calibration of physical timing units and repeatability across operating conditions.

Prefer measurements that discriminate between candidate architectures or invalidate simulator assumptions. Do not accumulate telemetry merely because it is easy to measure.

### P0 — Co-design simulator fidelity

The simulator should become a trustworthy architecture-selection instrument, not a Falcon projection estimator.

It must be able to represent and compare:

- arbitrary model-layer graphs and repeated token schedules;
- CPU, RSP, PI, SP DMA, RDRAM/RI, cache maintenance, synchronization, and queueing;
- partial overlap plus shared-resource interference;
- piecewise/alignment-sensitive cost curves where the hardware shows nonlinear behavior;
- memory capacity and buffer lifetime constraints;
- tensor layout / packing choices as first-class variables;
- model-level bytes/token and compute/token rooflines;
- schedules for architectures that do not yet have a trained checkpoint.

Every calibrated primitive should have a physically meaningful feature definition, a measured validity domain, provenance, and held-out checks. Composite benchmark timings must not be double-counted as independent primitive costs.

### P0 — Prospective N64-native architectures

Start defining concrete candidate model families now, before waiting for trained checkpoints.

Each candidate should specify enough geometry to simulate:

- layer count and hidden width;
- mixer type(s): attention, recurrent/state-space, convolutional, or hybrid;
- FFN structure and expansion;
- vocabulary / embedding / output strategy;
- weight precision and quantization grouping;
- recurrent/KV state;
- tensor layout and expected cartridge traffic;
- RSP-friendly tile shapes;
- opportunities for weight reuse across positions;
- expected CPU/RSP ownership boundaries.

Synthetic or randomly initialized weights are acceptable for performance-shape experiments when numerical model quality is not the question. Hardware probes should exercise the same shapes, movement, synchronization, and scheduling that a real candidate would require.

### P1 — Training and evaluation

Begin training small candidate architectures early enough that model quality participates in the co-design loop.

The training program should:

- compare candidate architectures under controlled parameter/token budgets;
- use a common evaluation harness wherever practical;
- track quality versus parameter count, active parameters, training tokens, and inference cost;
- distinguish architecture effects from data/post-training effects;
- include tiny/short runs for fast architecture rejection before expensive training;
- retain reproducible configs, seeds, checkpoints, metrics, and evaluation outputs;
- feed quality/performance Pareto results back into architecture search.

Do not wait for the physical simulator to be “finished” before starting useful training experiments; advance both workstreams in parallel and converge them through shared candidate manifests.

## Falcon-H1-90M status

Falcon-H1-90M has served its purpose as a demanding, bit-exact physical workload and remains useful for:

- regression testing;
- primitive calibration;
- validating overlap/resource models;
- exposing weaknesses in tensor movement and runtime scheduling;
- preserving known optimization ideas that may generalize.

**Further Falcon-specific latency optimization is paused.** The former approximately 1.0 s/token Falcon target is no longer the active project goal.

When a Falcon observation generalizes to the co-design system—such as a missing resource, a nonlinear cost curve, a packing constraint, or a useful RSP kernel shape—capture the generalized lesson. Do not spend engineering time chasing Falcon-only speedups unless the user explicitly reactivates that track.

## Decision criterion for near-term work

A task is high priority when it materially improves one of these questions:

1. What does the real N64 hardware actually cost for the operations a language model could use?
2. Can the simulator predict those costs outside the exact benchmark points used for fitting?
3. Which model geometries and dataflows map unusually well to those measured costs?
4. Can those geometries be trained to useful quality at the required scale?
5. What architecture/performance/quality Pareto frontier should determine the next physical prototype?

If a task does not advance one of those questions, it should normally wait.

</details>

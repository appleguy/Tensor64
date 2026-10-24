# Tick generalization: resource DAG extension for multi-engine tasks

**2026-10-24** | Branch `agent/life-tick-general-resources` | Independent checkout `/Volumes/NVM/Tensor64-Private/working/tick-general-resources-20261024` (base `e38d5a0f`). Owner approved extending Tick for standalone Neural Life while making the core broadly reusable. `t64-codesign` was notified on Claude Herdr before implementation. **No edits to the canonical Tensor64 checkout, frozen Sum data, Tick token policies, parser, engine, calibrations, or active `cpsat_schedule.py`.**

## Motivation

Existing `codesign.event_sim.engine.Machine` is useful and validated for language-model token programs, but has fixed resources tied to PI weight/SD transfers, CPU main/ISR, and an RSP FIFO. Neural Life instead uses tiled CPU packet preparation, SP DMA, RSP SIMD, RDP (optional), RDRAM arbitration, and asynchronously scanning VI. Other Tensor64 pipelines may also need arbitrary dependent task schedules without manufacturing synthetic token `STAGE_*` events.

**Proposal:** one new standalone, token-independent, deterministic resource-DAG scheduling primitive in Tick. Keep all legacy trace calibration, token order, frozen hashes and evidence labels untouched. An agent can model a tiled graphics workload or a modified token pipeline using the **same** resource constraint API.

## Implemented v1

- `codesign/event_sim/resource_dag.py`: `Task(name,ticks,resources,depends_on,ready_tick)`, `schedule_tasks(tasks,capacities)`, `Schedule`, `TaskSpan`, and `chrome_trace(schedule,ticks_per_second)`.
- Nonnegative exact **integer ticks**, task DAG, explicit dependency/ready times, capacities for arbitrary named resources, **atomic multi-resource acquisition** without deadlock, stable task-order issue priority, deterministic **COMPLETE-before-ISSUE** tie semantics and zero-length explicit fences.
- Output: each task's start/end/wait, per-resource occupied ticks and utilization, resource-agnostic dependency critical-path lower bound, makespan, and a separate Chrome/Perfetto span trace. All results have `SIM-UNVALIDATED` labels. Simulated idle or blocking **does not imply an observed CPU stall**; multi-resource waits are upper-bound attribution rather than proof of which resource caused the wait.
- `codesign/event_sim/resource_dag_cli.py`: JSON v1 schema to `schedule.json` + `trace.json`, rejects output overwrite or forged `MEASURED-PHYS` evidence. CLI does not infer timings, read private traces, touch Git, train, or run original N64.
- `codesign/event_sim/life_tick_example.py`: self-contained **two-buffer** CPU packet producer, SP DMA in/out, 8-lane RSP, CPU scatter, with a single outstanding RSPQ task. The example compares serialized packet preparation against one-tile-ahead CPU/RSP overlap while respecting DMA and packet buffer lifetimes. Both are explicitly **SYNTHETIC** for interface demonstration, not fitted to physical profiling.
- Focused tests cover deterministic concurrency, FIFO contention, capacity >1, release times, atomic multi-resource locks, zero-tick fences, resource critical path/union, cycle/missing-reference/type rejection, trace provenance, CLI overwrite prevention, and life packet DMA/order/slot integrity.

## Simple generic CLI

```sh
cd /path/to/pinned-Tensor64
P=/Volumes/NVM/AI_Agent_Runtime/tensor64/eventsim-venv/bin/python
"$P" -m codesign.event_sim.life_tick_example --tiles 8 --out /Volumes/NVM/AI_Agent_Runtime/tmp/<lane>/life-demo
# Result for *synthetic* sample: serial 336 ticks, overlap 280 ticks,
# 16.67% toy overlap. NEVER quote this as measured or predicted N64 speed.
"$P" -m codesign.event_sim.resource_dag_cli --spec /Volumes/NVM/AI_Agent_Runtime/tmp/<lane>/my-task-graph.json --out /Volumes/NVM/AI_Agent_Runtime/tmp/<lane>/my-results
```

```json
{
  "schema": "tick.resource-dag.v1",
  "name": "example only",
  "evidence": "SIM-UNVALIDATED",
  "ticks_per_second": 46875000,
  "capacities": {"cpu": 1, "rsp": 1, "sp_dma": 1, "rdram": 1, "dp": 1, "vi": 1},
  "tasks": [
    {"name": "pack", "ticks": 40, "resources": ["cpu"]},
    {"name": "dma", "ticks": 15,
     "resources": ["sp_dma", "rdram"], "depends_on": ["pack"]},
    {"name": "compute", "ticks": 100,
     "resources": ["rsp"], "depends_on": ["dma"]}
  ],
  "assumptions": ["Synthetic durations; no console calibration"]
}
```

A task claims each named resource **for its full duration**. For real SP DMA + RSP compute, split these phases rather than holding the entire RDRAM bus during compute. The RDRAM/VI/DP traffic relationship is **not yet physically characterized**; an arbitrary `rdram` lock is a conservative *assumption*, not a law of the hardware. Treat source RAM and framebuffer/VI sync with real cache and fence constraints outside the simulator. For fine-grained bandwidth arbitration, calibrate a separate shared service-capacity extension later, not a fabricated linear latency constant.

## Reuse in normal Tensor64

Potential other clients: CPU/RSP GEMV overlap, an unrolled FFN chunk pipeline, PI/SD concurrency under a shared cart bus, future RDP GPU task handoffs and diagnostics. Each program supplies its own task graph/durations/resource mapping. This extension **does not claim** to reproduce `engine.Machine` token semantics, ISRs, PI admission or current A2 MoE router ordering; those are already calibrated and should remain unchanged. The new scheduler is an opt-in planning primitive until independent predictions are validated.

## Calibration needed before LifeTick becomes predictive

V25 original-N64 A–B–B–A evidence is at `/Volumes/NVM/Tensor64-Private/working/neural-life-v25-physical-ab-20261024/`: per-display-iteration median **macro ~1.445M**, fine stage **~0.44M**, texture **~0.675M**, paint/flush **~0.186M CPU Count ticks** at 256×240 progressive, 120 tiles/generation, exact RSP oracle. These aggregate stages **cannot separate CPU packet packing, SP DMA, RSP instruction busy, syncpoint wait, and CPU scatter**, so they are insufficient to calibrate the new DAG. V26 512×240 fine resolution and seed profiles are being implemented in a separate experimental checkout. **Do not rescale V25 timings directly to V26 or 480i.**

Calibrate each stage with opt-in `LIFE_PIPELINE_PROFILE=1` per tile or band, distinguishing submit, CPU pack overlap, post-prepare join and scatter; add explicit DMA/tile RSP busy markers and RDP/VI state as instrumentation allows. Use a held-out physical run to score the DAG's **absolute full-generation wall time** and **paired speedup delta**. Only after an independent validation may its timing claims be upgraded from `SIM-UNVALIDATED` to a supported domain-specific label. NEVER propagate that promotion to existing Tick model-token evidence.

## Known limits

- v1 represents non-preemptive task occupancy; it does **not** simulate VR4300 cache misses, RSP instruction dual issue, PI/RI arbitration, RDP per-pixel throughput, the RAMBUS credit system or frame tearing.
- `resource_wait_ticks` attributes a waiting task's queue delay to each requested resource. It is a **conservative upper bound**, not a causal decomposition of resource stalls.
- Task declaration priority decides which equally ready task wins. This is a **chosen policy** rather than a claim about unknown hardware arbitration.
- No geometry/pattern quality predictions. Seed novelty/morphology need a separate offline biological evaluator and real TV visual scoring.

## Coordination / integration

Send the commit SHA and independent checkout path to `t64-codesign` via Claude Herdr. The lead can review and cherry-pick if appropriate. Avoid editing active `codesign/event_sim/cpsat_schedule.py`; generic improvements can be accepted without rebasing any frozen token data. If the lead has already built a similar DAG, prefer deduplication or port only the tests, API design and evidence protections.

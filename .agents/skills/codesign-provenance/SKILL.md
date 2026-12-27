---
name: codesign-provenance
description: Use when calibrating Tensor64 codesign simulation, comparing workloads, training candidates, or evaluating held-out hardware correlation and result provenance.
---
# Tensor64 codesign provenance

Use the current project assignment and measured profiles. The program status
and execution cursor in `docs/` are historical. Distinguish physical timing,
emulator counters, host arithmetic, model-quality checks and predictions.
Keep raw captures and model assets in their assigned stores. Publish
reproducible code and non-sensitive aggregates. Coordinate compute with Infra.

## From a solver choice to a bench result

1. Name the alternatives and what observation could change the choice.
   Separate service times from exposed time after overlap. Try the uncertain
   term at plausible extremes. If the choice can change, send a matched test
   to the [physical operator](../physical-evidence/SKILL.md) while continuing
   independent work. Include useful controls in the same authorized run.
2. Before seeing the result, record the linked revision, input, shape,
   representation, residency, cache and VI state, timing boundaries, units,
   assumptions and predicted components. Keep candidate and baseline on the
   same inputs. Label extrapolations, missing terms and previous exceptions.
3. Compare each observed interval with its own prediction. Retain both and
   their signed difference. A residual shared by all arms suggests a common
   cost. A change between arms can isolate the differing work. Test that
   interpretation before assigning the residual to a device or pipeline.
4. Feed the correction into the matching Tick resource and rerun the solver
   on the affected choices. Check a different shape, input or schedule for
   transfer. Keep failures, scope and the next useful measurement visible.
   Record what changed in the decision, including when the winner stayed put.

### Test release timing and exposed cost separately

For cold SD reads, replay both release policies on each observed HEAD trace.
Group results by the physical source policy. An observed batch includes
poll latency. Never add a second poll cost to the same timestamp. When the
consumer changes polling, check the new observations against a separate
[feedback model](../../../codesign/event_sim/image_c_sd_feedback.py).
Compare paired differences even when both individual walls fit. On the
[second SD window](https://studio.scottgoodson.com:15201/#/experiments/9/runs/90f3d83eb9164c9e91767726eeb8611d)
the modeled lead of about 33,450 Count narrowed to 795 on the console.
Moving only the first observed HEAD had no effect in the fixed-history replay.

For overlapping PI transfers, account for initial fill, final drain,
fragment order and capacity lost to padding. Price a failed early probe
by its exposed suffix bytes. A hit count alone cannot recover this cost.
Compare control and test compute with the nested probe time removed once.
Keep the measured alignment period separate from a full-vocabulary estimate.

For a carried PI request, the time from the length write through ACK
can include an entire consumer and idle time. Use serialized service for
the same fragment. Charge nested compute once, then the exposed join.
After changing the consumer, recompute which prefixes are eligible. The
[resident-activation pair](https://studio.scottgoodson.com:15201/#/experiments/9/runs/d4660fed7a664636a920cb722723b3f9)
lost one 52,224-byte prefetch as the consumer got faster.

When a smaller inner loop loses, compare the linked instruction addresses
of the hot loop and its callees, including interrupt helpers. An
[on-console comparison](https://studio.scottgoodson.com:15201/#/experiments/9/runs/81da6509809743189005650da382a4c3)
cut 224 issued instructions to 146 but took 39,953 more Count per bundle.
Use [ordered cache replay](../../../codesign/event_sim/icache_placement.py)
to select a placement control. Hold the instruction bytes and helper
addresses fixed. Keep a modeled refill count separate from its price.

### Example with the resident Q8 head

- Keep Count ticks, CPU cycles and RSP clocks distinct. The CPU interval
  around a launch and wait includes controller and completion observation.
  The output helper includes cache service. Avoid charging either twice.
- For an isolated synchronous RSP kernel, compare SP interrupt-on-BREAK
  set and clear with the same linked dispatcher and bounded HALT poll.
  Check the CPU, MI mask, SP status and restored flag. Preserve interrupt
  semantics for queued or asynchronous clients. The [physical comparison](https://studio.scottgoodson.com:15201/#/experiments/9/runs/e63fa5f15cab47df945031947f1a2952)
  moved input and reduction as well as run/wait. Use the measured whole
  band once in Tick and retain the stage deltas for diagnosis.
- Compare `sp_in + run_wait + sp_out + reduce` with
  `band_total - setup - winner` on the same pass. Vector quantization
  and writeback occur once per output. The compact 32,000-row scan has 250
  bands. Include the global merge and only the reads required by the layout.
- A RAM-only band cannot measure cart service. Separate controller costs
  from transfer curves. Powers of two may accelerate an FP multiply.
  Preserve a representative non-dyadic case to check generalization.
- For [two-slot prefetch](../../../scripts/q8_pipe_log.py), price launch,
  occupied compute, exposed join and intervening work once. Pair the same
  payload positions. Estimate service from serial reads and subtract the
  time already overlapped. The [boot run](https://studio.scottgoodson.com:15201/#/experiments/9/runs/e98cf8606c8c4ec0b0effc38e983db08)
  found all 14 later transfers busy at join. On [tuned image C](https://studio.scottgoodson.com:15201/#/experiments/9/runs/308661f1df0647cba364e74fcad032bb)
  all 14 were idle, yet occupied compute increased. Retain a separate
  compute comparison when changing code placement, VI phase or PI traffic.
  Charge page padding against expert capacity or model each dense split.
- [Replay and head comparison](../../../benchmarks/n64/tinybrain/V6-REPLAY.md)
  compares the same normalized vector and route history before testing
  independent continuations. A token change forks the two histories. Count
  later differences in that run as generation drift. Preserve the original
  threshold on fresh prompts and report missed ranks, triggers and stop IDs.

## Scoring and host-oracle numerics
- x5v6 timing is scored with `codesign/tools/score_sol10_v3_predictions_v1.session_metrics` (trace wall = mean of
  TOKEN_BEG periods 1-2), the metric of every frozen band. `window_ms/4` and SRAM ms/token are different metrics:
  report them apart, never against a band (A2 r1 P1: 955.628 vs 956.401 ms on the same capture).
- Host oracles compile `-fno-fast-math -ffp-contract=off` (`scripts/build_heldout_x5_v6.py`). Apple clang 21 -O2 fuses
  `s += w*x` into `fmadd` by default (MEASURED-HOST); the VR4300 has no FMA; Apple clang ignores `-ffloat-store`.
- An FP32 path that must match bit-for-bit (e.g. a router argmax) is exact by construction when weights are
  integer/2^k, inputs are clamped small integers and every partial sum stays below 2^24 in units of 2^-k.
- Guest/host mismatch with the right token but a different logits CRC: export the intermediate decisions (routes,
  margins, per-layer CRCs) after the timed window and compare by (position, layer) before guessing a cause.

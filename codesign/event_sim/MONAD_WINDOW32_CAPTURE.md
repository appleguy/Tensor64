# Retained Monad W32 physical capture: body timing only

Read-only reanalysis of the historical window-32 C decoder and four retained
guest logs (source lineage `2fac07a8`). These are **BF16 raw-SD weights,
FP32/FP64 scalar math, FP32 resident KV**. They do not qualify the unrun
full-context cart-KV ROM or the INT4/PI event forecast in
[checkpoint_tick_predictions.md](checkpoint_tick_predictions.md).
Monad remains parked under the owner's decision.

The token rows' `step_ticks` end at `monad_step` return, **before**
`monad_argmax` reads and scores the tied vocabulary. Boot, printing,
checkpoint save/restore, host session time and head latency are not part
of this timer. The capture matches all 128 ordered host window-32 **IDs**
over four sections (19+45+45+19); hidden CRC agreement is **0/128**. This
is not numerical parity or a quality pass.

| Evidence | Scope | Median |
|---|---|---:|
| Physical step stopwatch | Prefill body, 27 positions | 59.124 s |
| Cumulative card timer, unwrapped | Prefill card calls only | 29.131 s |
| Step minus card timer, paired per position | Includes CPU math, bounce memcpy, cache maintenance and other work | 30.019 s |
| Physical step stopwatch | Body of emitted positions, 128 samples; **excludes output head** | 59.551 s |
| Whole emitted token | No enclosing stopwatch in archive | Unmeasured |

The 32-bit prefill SD counter wraps eight times. Adjacent modulo deltas
are unique provided each body stopwatch spans less than a full CP0 period
(~91.6 s) and each SD delta is bounded by that body wall. All retained rows
are consistent with these bounds. The historical source times only
`cart_card_rd_dram`, not bounce copies or cache invalidations. The byte
plan is 109,118,464 B and 1,858 card calls per prefill position, giving
3.699 MB/s aggregate on this particular callback. It is **not** a PI rate,
a hardware maximum or a Falcon W8 SD calibration.

The emitted-token byte plan adds a 4,194,304 B, 64-call tied head to
that body. It independently reconciles the **last** session's aggregate
2,152,942,592 B and 36,518 reads for 19 positions. These counters reset on
reboot, exclude checkpoint I/O, and contain no per-token head timing.
Do not divide these totals by 128 or price head time by applying the
prefill rate as if measured. No RSP/SP-DMA occupancy was captured.

Reproduce: `python3 -m codesign.event_sim.monad_window32_capture`.
The [receipt](monad_window32_capture.json) includes hashes, extrema and scopes.
Leave b-jmxjy open for a separately admitted matched physical model/path;
a residual between this scalar body's time and a different-model or
different-path estimate is not a prediction error.

# Event-based token simulator: engine check (SimPy re-verified), 2026-10-22 09:4x PDT

Owner ask (selector 09:26): "ares RSP profiler (Recommended), Event-based token sim (Recommended), Plan to do the CPU pipeline
work later. I like using CP-SAT for schedule search and Perfetto for timelines. Verify the SimPy choice."
Prior survey: `2026-10-20_schedule_tooling_upstream_survey_v1.md` (SimPy + CP-SAT + Perfetto; salabim, SystemC/TLM, gem5, SDF3 rejected).

## Verdict: keep SimPy 4.1.2, behind a thin model layer that reads our own plan and trace formats

| Check (checked 2026-10-22) | Finding |
|---|---|
| Current release | PyPI `simpy` 4.1.2 (uploaded 2026-05-24, MIT, Python >= 3.8) is still the latest. Alternatives: `salabim` 26.0.8 (2026-06-24); Rust `nexosim` 1.0.0 (crates.io, 2026-02-03, github.com/asynchronics/nexosim) |
| Determinism | Same-tick order = (time, priority, event id) heap: `simpy/core.py:172` `heappush(self._queue, (self._now + delay, priority, next(self._eid), event))`. Reproducible for a fixed model |
| ISR modeling | `Process.interrupt()` (`simpy/events.py:378`) preempts a waiting process: fits "PI completion ISR preempts the CPU main thread" |
| Speed (HOST, this Mac, `codesign/event_sim/des_engine_bench_v1.py`, ~900 model events/token) | SimPy 0.73-0.75 M events/s = 1.2 ms per simulated token; plain `heapq` loop 5.9-6.1 M/s = 0.15 ms (8x faster). Real x5v6 traces have ~2,700 events/token -> ~3.6 ms/token in SimPy |
| Is that fast enough? | Held-out replay (4 tokens): ms. CP-SAT candidate replay (10^3-10^4 schedules): seconds to a minute. Broad sweep of 20k designs x 4 tokens: ~5 min. Fine now; a 10^6-design sweep would need the hot loop in heapq or NeXosim (O-056) |
| Existing dependency first | The repo already has `codesign/tensor64_codesign/chakra_plan.py` (MLCommons Chakra execution plans), `scheduler.py` (resource-constrained list scheduler over those plans) and `perfetto.py` (trace export). The event sim must take the same plan nodes and the x5v6 ROM trace (`t_ticks,engine_src,type,arg,detail`, enum `benchmarks/n64/heldout_x5_v6/x5v6_trace.h`) as input and write Perfetto through `perfetto.py`: no new data model |
| salabim | Credible and current, but its extra features (animation, monitors) are not needed; not benchmarked. Not adopted |
| NeXosim | Mature Rust DES (1.0). Kept as the escape hatch if sweep speed becomes the bottleneck; not adopted now (Python model, small event counts) |

Conditions on the choice: (1) integer CP0 ticks everywhere; (2) explicit same-tick ordering rules with exact-tick unit tests (the
bench's two "identical" models differ by one 600-tick ISR because of tie order, which is the failure this guards against);
(3) model semantics live in our layer, so the engine can be swapped for `heapq`/NeXosim without changing calibration or scoring.

## First held-out targets (event replay must explain what the analytic SIM missed)

1. SOL10 stage-boundary SD checkpoint (53fe4b5): MEASURED-PHYS sched-hold -7.976 ms/token (n=3) vs analytic SIM -11.646 (MISS +3.67).
   The analytic SIM gets the SD start right (~30.1 ms) but ignores the CPU/RSP work displaced by the synchronous SD callback.
2. A2 CPU FP32 router: MEASURED-PHYS P2G-P1G +13.2 ms/token (n=1, n=3 running) vs SIM +2.38.
Task spec for the build (local GLM/DS via glm-lead, I review every diff): `2026-10-22_task_event_token_sim_v1.md`.

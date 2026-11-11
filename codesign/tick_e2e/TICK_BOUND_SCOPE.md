# G3 scaled-group bound sensitivity

Run `PYTHONPATH=<simpy-and-jsonschema> python3 -m codesign.tick_e2e.analyze_tick_bound`. The script uses `g3_tick_bound_real_capture.json` and `g3_rsp_pi_chain_calibration.json`, not the 777/778 ms observations, to set counts and prices. It rounds each mean slope up to an integral CP0 tick, as the service catalog does. The sensitivity assigns a **full-command CPU-wall** slope to each RSP group: that includes DMA, queue, polling and syncpoint costs and is not a measured exclusive RSP duration. It is not a calibration change to `token_triage`.

| Group price | Dependency path ms | Max resource ms | Relaxed max ms | Scheduled replay ms | Conditional serial ms |
|---|---:|---:|---:|---:|---:|
| isolated 608 ticks | 579.665 | 708.197 | 708.197 | 780.491 | 1811.823 |
| paired command idle 591 ticks | 573.781 | 708.197 | 708.197 | 778.709 | 1801.947 |
| paired command + PI 597 ticks | 575.858 | 708.197 | 708.197 | 779.338 | 1805.432 |

The relaxed max takes the maximum of the dependency-only longest path and the separately summed CPU, PI and RSP resource loads. It permits overlap and omits resource ordering, so it is a weaker conditional graph lower-bound calculation than a scheduled replay; it is not a certified physical lower bound. PI is the largest load at 708.197 ms, CPU 33.765 ms, RSP 343.341/346.827 ms in idle/PI scenarios. The replay imposes a particular resource arbitration and modeled dependencies; it is not an optimized lower bound. The serial total is conditional on incomplete-graph coverage and assumed upper prices and is not a certified physical upper bound. In particular, all prices are fitted estimates, and CPU-wall command timing cannot establish an exclusive group-service minimum. Zeroed unpriced services and the partial graph remain explicit.

Both relaxed results are below the physical default 777.092 ms/token and the held-out PI-fast 778.197–778.218 ms/token. Both scheduled replays remain above the default; 778.709 and 779.338 also exceed the PI-fast held-out range. The new calibration reduces but does not explain the whole replay discrepancy. PI-fast telemetry's 17.886 ms PI wait is an overlapping CPU counter, not the replay's PI-service gap or an exclusive group exposure; it cannot validate a direct subtraction.

| Matrix family | Captured and modeled groups | Idle service ms | PI service ms |
|---|---:|---:|---:|
| q, o (each) | 2560 | 32.276 | 32.604 |
| k, v (each) | 320 | 4.035 | 4.076 |
| wg, wu, wd (each) | 3520 | 44.380 | 44.831 |
| eg, eu, ed (each) | 3200 | 40.346 | 40.755 |
| engram projection | 256 | 3.228 | 3.260 |
| rank_a | 32 | 0.403 | 0.408 |
| rank_b | 1024 | 12.911 | 13.042 |

The service columns are totals before overlap, not additive contributions to elapsed time. The script compares every matrix-family count with the instrumented physical capture: 27,232 groups, 103 records, zero lost events. Instrumented/plain physical runs were 783.705/777.540 ms/token and both exact; this rules out a group multiplicity discrepancy for that captured synthetic workload, not every possible workload.

The paired-command probe measured mean slopes 590.848 idle and 596.872 ticks/group with alternating PI (+6.024, about 1.0%; held-out max relative error 0.329%). It uses CPU-polled PI, not the production interrupt chain. The older isolated 607.451-tick slope uses the legacy unpaired body, resident inputs and CPU Count timing, with fixed launch/observation overhead reduced by empty-control subtraction and slope fitting. Its higher value is consistent with a scope/body mismatch but does not isolate Count-spin overhead as the cause. The newer measurements constrain (c) for this workload and (a) for this probe; they do not prove which remaining difference drives the replay gap.

All scenarios retain **61,984 unpriced events**, including 27,232 weight SP-DMAs, 7,680 attention bank DMAs, 7,680 attention chunks, 6,863 activation SP-DMAs, 4,228 output SP-DMAs and 3,588 scale DMAs; the script prints the full operation breakdown. Missing work includes SD/input PI, attention, CPU setup, queue/synchronization and routing. Needed: measure actual in-situ RSP group/command boundaries and PI issue/completion under the real interrupt-driven chain, with instrumented and plain controls and representative runtime geometry; distinguish exclusive service, observation overhead and overlap before asserting a physical bound or replacing catalog pricing. No console or flash was used in this pass.

## Capture versus replay overlap (2026-11-11)

Run `PYTHONPATH=<simpy-and-jsonschema> python3 -m codesign.tick_e2e.analyze_capture_overlap --intervals` to print each observed window and modeled service interval in CP0 ticks. Without `--intervals`, it prints summaries. The observed windows are CPU timestamps; expert-pair completion can be an upper bound. One expert completion predates capture, so its missing begin is reported rather than invented. These are not CPU, RSP, PI-bus or SP-DMA physical busy edges; the capture has no RSP-group or SP-DMA timestamps. Clock origins and trace boundaries differ from replay.

For the default isolated-group, warm-numerics, PI-idle DMA scenario, replay is **793.594 ms**, with **25,618 unpriced events**. Its 708.197 ms PI service overlaps 289.585 ms RSP service and 86.971 ms CPU service; its 54.658 ms priced SP-DMA service overlaps 40.857 ms RSP service. Thus the graph already credits these modeled overlaps. Physical capture has 20 complete shared/expert PI windows totaling 714.309 ms, 180 overlapping GEMV enqueue-to-observed-completion windows with 318.345 ms union, and 292.246 ms window intersection. The latter is an overlap of inclusive observed windows, not exclusive hardware service or proof of a particular missing SP-DMA edge. CPU and SP-DMA busy intervals cannot be extracted from these events.

There is a concrete **ring scheduling mismatch**: at token 127's first layer-0 WQ enqueue, physical PI window 1272 (relative load 2) is active; at replay's first WQ computation, `load01.shared` is active. The capture starts with completion of expert 1271 and later includes PI loads 1280/1281 for the next token. `g3_recipe.compile_g3_reference` instead initializes loads 0–2 after `token.input_decode`, and `token_sequence.compile_sequence` waits for token completion before starting the next token. This shifts ring work between token boundaries and removes cross-token prefetch; it does not establish its quantitative contribution to the full replay overshoot. Enqueue and actual compute are different boundaries, and the current capture does not provide comparable token boundaries or exclusive execution intervals.

The prior paired-command 591-tick sensitivity includes full command DMA/queue/polling in the RSP group price and additionally prices modeled SP DMAs, so its 791.813 ms replay is not an exclusive-service decomposition; it is a sensitivity, not a corrected after result. The default 608-tick isolated-body price is a different calibration, not that full-command slope. No model edge was removed: a defensible correction needs a multi-token ring schedule with prior/next load ownership, route and input/SD holds, and token boundary/PI completion observations; replay the steady-state interval without dropping either token's transfers. Establish exclusive paired RSP group and SP-DMA occupancy before substituting calibrated services. The missing physical edges prevent attributing the remaining error to a particular SP-DMA or CPU dependency or reporting a justified corrected replay. No console or flash was used.

## Cross-token ring-prefetch sensitivity

`PYTHONPATH=<dependencies> python3 -m codesign.tick_e2e.analyze_ring_prefetch` replays two expanded tokens with the same 608-tick group, warm CPU and PI-idle DMA prices as the 793.594 ms scenario above. It measures the interval between the two bookkeeping completions. The serialized baseline is 793.594 ms and the opt-in prefetch scenario is **774.089 ms** (-19.505 ms); the two-token total is 1587.189 versus 1567.683 ms. These prices were not fitted to the 777.092 ms default or 778.197–778.218 ms PI-fast observations. This is a finite, priced-only scheduling sensitivity, not a steady-state measurement or a certified physical lower bound. The default compiler remains serialized.

The six adopted phase gates are derived from `benchmarks/n64/heldout_x5_v6/x5v6_ring_sched.h:75-83`: three slots are reused by load k after k-3, with shared-prefix and full-slot retirement separately checked. The previous token's loads 7, 8 and 9 last use passes 15, 18 and 19, respectively:

| Next-token event | Previous-token gate |
|---|---|
| load00.shared | p15.shared_retired |
| load00.expert_allowed | p15.retired |
| load01.shared | p18.shared_retired |
| load01.expert_allowed | p18.retired |
| load02.shared | p19.shared_retired |
| load02.expert_allowed | p19.retired |

The previous route publication remains a prerequisite. `x5v6_chain.h:79-118` also keeps each logical load pending through its expert phase; the sensitivity therefore orders each shared transfer after the preceding expert transfer, including across the token boundary. Without that extra FIFO gate the PI resource alone can allow overtaking. Actual input/SD handoff, runtime stop/hold and arbitration remain incomplete, so the option rejects concrete input rows and SD jobs; source-backed timing and repeated-token validation are still needed.

The script prints all **25,618 unpriced events per token**, rather than silently treating them as measured zero. Largest classes are attention chunks (7,680), activation SP DMA (6,721), output SP DMA (3,908), scale SP DMA (3,556), attention-vector DMA (640), and RSP command submission/synchronization and CPU/cache/numerics events. Needed probes are exclusive attention RSP and command/queue timing at runtime geometry; SP DMA occupancy for the unmatched activation, output, scales and attention-vector geometries; CPU cache, routing, numerics and synchronization in situ; and actual input/SD PI handoff and contention under the interrupt chain. RDRAM bus contention is unmodeled, not zero: measure concurrent PI, RSP and SP DMA service under representative memory traffic before using this replay as a bound. No console or flash was used.

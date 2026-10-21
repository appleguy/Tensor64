# Upstream survey: tooling to make the N64 overlap and buffer schedule flawless

**Checked:** 2026-10-20, 8:45 PM PDT
**Lane:** C — Co-design & Validation
**Scope:** upstream-first tooling survey and smallest integration plan; no code or hardware changes.

**Driving request (relayed verbatim in the task brief):** “We have to get the overlap and buffer schedule flawless. Any tooling / simulation to help us do this would be great and we can get senior reviews on it over time.”

## Recommendation

**[ANALYTIC]** Use four focused pieces, with a small adapter between them: **SimPy 4.1.2** for deterministic discrete-event replay, **OR-Tools CP-SAT 9.15** for bounded schedule search, **ESBMC plus explicit C interleaving hooks** for the ISR/main-loop race harness, and **Perfetto UI + Trace Processor** for timeline review. Keep the held-out ROM's Chrome Trace JSON as an interchange view and retain an independent canonical event record with raw CP0 ticks and stable event IDs. The optimizer proposes schedules; the simulator replays them; the C harness checks embedded state transitions; Perfetto presents evidence. No single upstream tool supplies all four jobs.

**[ANALYTIC]** This is the smallest useful integration for the current Python-centric model because it adds a DES library and a solver library at the host-model boundary, while the C race harness can use a verifier only after its interrupt semantics have been made explicit. SystemC/gem5 would be larger platform-model commitments; Halide/TVM are kernel schedulers; Perfetto is a viewer and query engine, not a schedule optimizer.

**[HYPOTHESIS]** CP-SAT will be useful for the real 100–300-command / 12–20-DMA schedule if search is limited to a dependency-valid operation graph and a small set of chunk, slot, prefetch, and SD-placement choices. The solver can still become expensive; benchmark it on a reduced schedule before expanding the search. A CP-SAT objective is not a calibrated performance prediction: replay every candidate in the calibrated DES model and validate finalists on physical hardware.

**[REPORTED]** Current upstream ownership, release, and license evidence for the recommended stack is: SimPy 4.1.2 is maintained in `team-simpy`, has an MIT license, and its release tags show a 2026 release after a 2023 release; OR-Tools 9.15 is released by Google under Apache-2.0; ESBMC lists v8.6 and weekly pre-releases, while its `COPYING` file calls out licenses across bundled solver dependencies; Perfetto is maintained by Google, publishes v58.2, and its repository is Apache-2.0. See the [SimPy tags](https://gitlab.com/team-simpy/simpy/-/tags) and [license](https://gitlab.com/team-simpy/simpy/-/blob/master/LICENSE.rst), [OR-Tools release](https://github.com/google/or-tools/releases/tag/v9.15) and [license](https://github.com/google/or-tools/blob/stable/LICENSE), [ESBMC releases](https://github.com/esbmc/esbmc/releases) and [COPYING](https://github.com/esbmc/esbmc/blob/master/COPYING), and [Perfetto releases](https://github.com/google/perfetto/releases) and [license](https://github.com/google/perfetto/blob/main/LICENSE).

**[ANALYTIC]** These are mature upstream projects, but their fitness differs: SimPy's release interval is uneven; OR-Tools and Perfetto are actively released by large upstreams; ESBMC's solver mix makes build/license review part of adopting its verifier. Do not vendor any of them for this survey; install/use them as host-side development tools and pin versions in a future implementation change.

## System facts and evidence boundary

**[REPORTED]** The current W7 physical result gives `p5_ring_irq` 469.97 ms/token against the 492.76 ms/token control, with 24/24 strict passing sessions. The reported race was in the deadlock detector: the ISR could finalize the last load after the wait-loop's `finalized <= k` check but before its pending/issuable checks. The host random-interrupt test injected progress only between statements and missed the within-expression interleaving. The fix reads `finalized` last in `w7_chain_stalled()`. See [W7 overlap results](2026-10-20_w7_overlap_results_v1.md) and [the detector implementation](../../benchmarks/n64/w7_overlap_v1/w7_chain.h).

**[REPORTED]** The latest physical SD tail report is the 2026-10-19 probe: one card, one run, 201,600 random reads, no read errors; 512 B random-read p50 0.889 ms, p99.9 1.186 ms, max 1.327 ms; eight-read token p50 6.930 ms and p99.9 7.556 ms. It found SD and PI serialize and add linearly at p50; the probe measured 14.76 MB/s for 64 KiB PI chunks. The report notes the single-card/single-run limitation and leaves the cause of the latency change unresolved. See [physical SD tail results](2026-10-19_sd_tail_probe_physical_results_v1.md).

**[REPORTED]** The 2026-10-17 SD report measured 793 µs p50 over three console repeats / 1,000 trials, and also directly demonstrated PI/SD serialization. This is an earlier baseline, not the current planning value: the later tail probe explicitly reports 889 µs versus that baseline and instructs planning at about 0.89 ms/read. See [the earlier SD measurement](2026-10-17_sd_measured_v1.md) and the later report above.

**[REPORTED]** The held-out x5 brief specifies a detailed event set (CPU stages, RSP commands, PI and SD transfers, ISR, fences, cache operations, slot state) and plans a Chrome Trace Event JSON plus CSV export. It is a build and host-test plan, not yet a physical held-out trace or validation result. See [held-out trace brief](2026-10-20_task_heldout_x5_v4_combo_sd_trace_v1.md).

**[ANALYTIC]** A useful model needs independent CPU, RSP, PI, and SD activity; explicit cache maintenance/fences; PI and SD mutual exclusion; buffer-slot lifetimes; and measured contention modes. Do not make all engines globally exclusive: CPU/RSP/PI overlap is central to the measured W7 result. Do not infer a measured SD-to-cartridge-SDRAM overlap path from the design brief; it is an open hardware/runtime question.

## 1. Discrete-event schedule simulation

**[REPORTED]** SimPy is a process-based Python discrete-event simulation framework. Its official docs describe shared resource capacity, priority/preemption, containers/stores, manually stepped or real-time simulation, and monitoring hooks. The official tag page shows 4.1.2 on 2026-05-23, following 4.1.1 on 2023-11-12; that is evidence of a current release, but also an uneven release interval, so do not claim a rapid cadence. PyPI describes generator-based processes and shared limited-capacity resources. See the [SimPy resources API](https://simpy.readthedocs.io/en/stable/api_reference/simpy.resources.html), [resource guide](https://simpy.readthedocs.io/en/stable/topical_guides/resources.html), [monitoring guide](https://simpy.readthedocs.io/en/stable/topical_guides/monitoring.html), [core environment API](https://simpy.readthedocs.io/en/stable/api_reference/simpy.core.html), [official tags](https://gitlab.com/team-simpy/simpy/-/tags), and [PyPI](https://pypi.org/project/simpy/).

**[ANALYTIC]** SimPy is the best first integration for a roughly 1,000-event/token Python model. Represent each measured operation as a process or event; use a capacity-one resource for PI and an explicit shared bus rule so SD reads cannot enter while PI DMA owns the cartridge path; model the calibrated RSP queue and CPU work separately; track buffer allocation/use/final-pass/free as intervals. Keep all model time in integer CP0 ticks (or another integer hardware timebase) and convert only for display, to avoid float rounding at event boundaries. SimPy supports arbitrary numeric simulation time; integer ticks are an integration choice for reproducibility.

**[ANALYTIC]** Start with a replay adapter, not a replacement for existing candidate-generation logic. Feed it a deterministic operation list with IDs, dependencies, resource, duration estimate/range, buffer slot, and operation kind. Emit start/end events plus queue and slot-state transitions. Implement explicit behaviors for interrupt dispatch and cache/fence costs; a generic queue cannot infer N64 semantics. Feed it the raw event plan from the held-out ROM when that capture exists.

**[HYPOTHESIS]** First acceptance step: replay a small synthetic trace with CPU/RSP overlap, one PI DMA, a blocked SD request, and a three-slot ring; assert exact expected CP0 start/end times, no PI/SD overlap, at most one PI request in flight, and no slot reuse before its final consumer. Then replay one frozen physical trace without fitting its parameters and report per-event start/end residuals, token makespan, per-engine busy/idle, queue wait, and invariant results. Do not tune to the same held-out trace being scored.

**[REPORTED]** Salabim is another maintained Python DES package. Its official project describes resources, queues/stores, tracing, and statistics; its repository is MIT licensed and exposes a changelog. It is a credible alternative, not a clear complement. See the [salabim repository](https://github.com/salabim/salabim), [changelog](https://github.com/salabim/salabim/blob/master/changelog.md), and [release page](https://github.com/salabim/salabim/releases).

**[ANALYTIC]** Select SimPy over salabim because the needed abstraction is small and SimPy's process/resource API directly matches asynchronous waits and capacity constraints. Avoid depending on specialized tracing features: emit Tensor64's own canonical events from either package. Do not add both DES engines.

**[REPORTED]** SystemC with TLM is a long-established standardized system-level modeling route. Accellera describes TLM-2.0 as part of SystemC 2.3.0 onward; the current reference implementation is C++, includes TLM, and documents IEEE Std. 1666-2023. Accellera lists SystemC 3.0.2 (including TLM), dated 2025-10-31; the repository's development guide describes Apache-2.0 contributions. See [Accellera's TLM group](https://www.accellera.org/activities/working-groups/systemc-tlm), [reference implementation](https://github.com/accellera-official/systemc), [development guide](https://github.com/accellera-official/systemc/blob/main/docs/DEVELOPMENT.md), and [release table](https://www.accellera.org/downloads/standards/systemc).

**[ANALYTIC]** SystemC/TLM is a good option if Tensor64 commits to a C++ virtual platform or must co-simulate software and hardware blocks. For one measured per-token schedule, it adds a language/build boundary without providing a ready N64/SC64 model. Keep it as a later escalation path, not the first integration.

**[REPORTED]** gem5 provides a configurable architectural simulator and a simulator API; its official release page shows ongoing 25.x releases, and its source is BSD-style licensed. It can support detailed CPU/system studies, but the upstream project does not provide the Tensor64 N64 + SummerCart64 device model required here. See [gem5 overview](https://www.gem5.org/about/), [simulator API](https://www.gem5.org/documentation/general_docs/stdlib_api/gem5.simulate.simulator.html), and [releases](https://github.com/gem5/gem5/releases).

**[ANALYTIC]** Reject gem5 for the smallest schedule-model integration: the missing device, cartridge, SD serialization, N64-specific DMA and calibrated RSP timing would still need to be built. Use gem5 only if the question shifts to CPU microarchitecture or a full-system emulator/simulator comparison.

**[REPORTED]** SDF3 is a specialized synchronous-dataflow graph tool/library; its primary paper describes mapping synchronous dataflow actor graphs. See the [official repository](https://github.com/TUE-EE-ES/SDF3/) and [ACSD paper](https://sstuijk.estue.nl/publications/acsd06_sdf3.pdf).

**[ANALYTIC]** Reject SDF3 as the main replay engine because the current trace has asynchronous interrupts, DMA completions, SD bus blocking, and stateful slot ownership. A synchronous-dataflow model may help reason about a regular repeated kernel, but it does not remove the need for those event semantics.

## 2. Schedule search and optimization

**[REPORTED]** OR-Tools CP-SAT is a maintained Python-accessible constraint solver. Its scheduling guide and model proto cover interval variables, precedence, `NoOverlap`, `Cumulative`, and reservoir constraints; the repository publishes Apache-2.0 licensing and v9.15 (2026-01-12). See [CP-SAT scheduling](https://github.com/google/or-tools/blob/stable/ortools/sat/docs/scheduling.md), [model proto](https://github.com/google/or-tools/blob/stable/ortools/sat/cp_model.proto), [job-shop example](https://developers.google.com/optimization/scheduling/job_shop), [v9.15 release](https://github.com/google/or-tools/releases/tag/v9.15), and [license](https://github.com/google/or-tools/blob/stable/LICENSE).

**[ANALYTIC]** CP-SAT is the best first search method for this mixed schedule because it handles discrete choices and integer-time resource constraints directly. Use CP0 ticks; define an interval per operation; add precedence constraints; apply `NoOverlap` to the single PI channel and the SD/PI shared-bus occupancy; encode slot reuse and lifetime; use `Cumulative` for live-byte limits and optionally a reservoir for queue/counter levels. Model cache work, fences, CPU ISR service, and RSP command issue as explicit intervals. Leave CPU/RSP overlap legal where evidence allows it. Represent measured contention with discrete calibrated modes or let the DES replay calculate it; do not silently model a slowdown as a hard exclusive resource.

**[ANALYTIC]** Constrain the search space at first: preserve the known dependency DAG and command order except at explicitly legal reorder points; try a finite set of chunk sizes, 2/3-slot choices, prefetch distances, SD placement windows, and issue policies. Optimize makespan or a reviewed weighted objective, then pass each solution through the DES replayer. Keep a per-operation/event trace for every candidate so the resulting schedule is inspectable. A reservoir is useful for a changing cumulative quantity; it is not required if buffer occupancy is more naturally expressed as interval lifetimes with `Cumulative`.

**[HYPOTHESIS]** First acceptance step: formulate and solve a two-layer miniature schedule with a three-slot ring, one PI channel, CPU/RSP overlap, one SD read, memory capacity, and deadlines. Compare CP-SAT's result against exhaustive enumeration of that tiny case; require identical optimum, feasible buffer/resource constraints, and deterministic output under a fixed solver seed. Next increase to the measured schedule size and set a bounded solve budget; accept a candidate only if the DES replay confirms constraints and it is no slower than the frozen incumbent. The solver's scaling on 100–300 RSP commands is unproven until this measurement.

**[REPORTED]** Iterative modulo scheduling is a published software-pipelining method for innermost loops. It is designed around periodic loop iterations and a machine resource model. See Rau, [“Iterative modulo scheduling: an algorithm for software pipelining loops”](https://doi.org/10.1145/192724.192731).

**[ANALYTIC]** Use modulo scheduling as a lower-bound/seed technique for the regular repeated portion of a ring pipeline, not as the whole-token optimizer. A token schedule has finite warm-up/flush, boundary dependencies, interrupt-driven chaining, slot lifetimes, and non-periodic SD placement that a steady-state initiation interval does not fully describe.

**[REPORTED]** Halide's official scheduling tutorials include asynchronous producers and double buffering, and its autoscheduler generates schedules for tensor/image pipelines. See [asynchronous scheduling lesson](https://halide-lang.org/docs/tutorial/lesson_24_async.html), [autoscheduler lesson](https://halide-lang.org/docs/tutorial/lesson_21_auto_scheduler_generate.html), and [releases](https://github.com/halide/Halide/releases).

**[REPORTED]** Apache TVM's official TensorIR and MetaSchedule documentation focuses on tensor program representations and tuning schedules for compute backends. See [TensorIR](https://tvm.apache.org/docs/deep_dive/tensor_ir/index.html), [MetaSchedule tutorial](https://tvm.apache.org/docs/deep_dive/tensor_ir/tutorials/meta_schedule.html), and [releases](https://github.com/apache/tvm/releases).

**[ANALYTIC]** Halide and TVM can inform local kernel tiling, compute/store placement, and ping-pong-buffer choices; they do not directly optimize this full CPU/RSP/PI/SD event schedule. Do not introduce either as a top-level scheduler unless the scope changes to kernel generation or TensorIR/Halide becomes the schedule source.

**[REPORTED]** IBM's Cell SDK index lists SPE programming and full-system simulator documentation; IBM describes the Cell processor's heterogeneous CPU/SPE model and software pipelining. Texas Instruments' C5000 DMA application note explains ping-pong double buffering: DMA fills one pair while the DSP computes on another. See [IBM Cell SDK documents](https://public.dhe.ibm.com/linux/cellsdk/docs/), [IBM Cell paper](https://research.ibm.com/publications/the-cell-broadband-engine-exploiting-multiple-levels-of-parallelism-in-a-chip-multiprocessor), and [TI TMS320C5000 DMA Applications](https://www.ti.com/lit/an/spra641/spra641.pdf).

**[ANALYTIC]** Treat Cell and DSP documentation as design-pattern evidence, not as Tensor64 tools or transferable timing evidence. Ping-pong buffers motivate explicit slot ownership and overlap; they do not imply that N64 PI, SC64 SD, cache, or RDRAM paths behave like those processors.

## 3. Interrupt-driven DMA correctness

**[REPORTED]** ESBMC's official concurrency documentation describes thread interleavings, context bounds, and partial-order reduction; its release page shows v8.6 as current with weekly pre-releases. Its source tree includes a `COPYING` file that documents licensing of the project and included solver dependencies, so the exact binary/build dependency set should be checked before redistribution. See [concurrency theory](https://esbmc.github.io/docs/theory/concurrency/), [releases](https://github.com/esbmc/esbmc/releases), and [COPYING](https://github.com/esbmc/esbmc/blob/master/COPYING).

**[ANALYTIC]** A model checker can expose the W7 class of race only if the model permits an ISR transition between the exact observations in the predicate and preserves the N64 single-core interrupt model. Start with an explicit tiny harness and then ask ESBMC to enumerate the harness's nondeterministic event order. Do not treat POSIX thread behavior or `volatile` alone as a faithful formalization of bare-metal MIPS interrupt semantics.

**[ANALYTIC]** Smallest harness for the observed failure: set `k` to the last load, `pending=1`, `finalized=k`, and `may_issue=false`; let main read the old `finalized <= k` condition; inject the ISR completion before main reads `pending`; ISR sets `pending=0` and `finalized=k+1`; resume main and show the old detector reports a stall. Assert `reported_stall => finalized <= k`. Then run the same exact interleaving against `w7_chain_stalled()` (which reads `finalized` last) and require no false stall; also require a genuine stopped, unfinished chain to report stalled. For the full ring, add invariants: at most one PI DMA is in flight, finalized is monotonic, each load is issued/finalized once, and a slot is not reused before its final pass/fence.

**[HYPOTHESIS]** First acceptance step: compile the minimal C harness with the old predicate as a mutant and show a counterexample; verify that the fixed predicate passes the bounded/exhaustive harness and the genuine-stall positive control. Then add one ISR event and explicit yield point per state observation to cover each in-flight read boundary. Use a two-switch context bound for the minimal “main → ISR → main” counterexample and deepen only if the model needs more switches. Report the scope as proof of the harness/model, not proof of the physical console.

**[REPORTED]** CBMC's current CPROVER manual exposes `__CPROVER_ASYNC_` for asynchronous threads; its release page shows 6.11.0. The source license is a four-clause BSD license. See [async API](https://github.com/diffblue/cbmc/blob/develop/doc/cprover-manual/api.md), [releases](https://github.com/diffblue/cbmc/releases), and [license](https://github.com/diffblue/cbmc/blob/develop/LICENSE).

**[ANALYTIC]** CBMC is a reasonable alternate bounded checker, but either it or ESBMC needs the same hand-written ISR transition points; the checker does not infer MIPS interrupt priority, status-register masking, PI completion, or `volatile` ordering from the C source. Keep one verifier in the first integration to limit tool and build maintenance.

**[REPORTED]** TLA+ / PlusCal is suited to specifying concurrent algorithms and checking finite-state behaviors with TLC. The official tools repository is MIT licensed, has a current 1.8.0 pre-release line, and notes that the Eclipse-based Toolbox is unmaintained; the CLI/TLC tools remain the relevant parts here. See [PlusCal tutorial](https://lamport.azurewebsites.net/tla/tutorial/intro.html), [TLA+ tools repository](https://github.com/tlaplus/tlaplus), and [releases](https://github.com/tlaplus/tlaplus/releases).

**[REPORTED]** SPIN/Promela is another mature process-interleaving model checker; its official manual describes Promela processes and atomic/non-atomic execution. See the [SPIN manual](https://spinroot.com/spin/Doc/Manual.pdf).

**[ANALYTIC]** TLA+ or SPIN is useful for a compact ring-state specification and reviewer-readable invariants. Neither verifies the production C implementation without a refinement/linking step. Add one only if the team wants a maintained abstract protocol model beyond the direct C harness.

**[REPORTED]** Frama-C WP proves C contracts expressed in ACSL; its current WP manual describes proof obligations for C functions and logic. KLEE performs symbolic execution of LLVM programs, but its latest numbered release is 2.2 from 2020-12-07. See [Frama-C WP](https://frama-c.com/fc-plugins/wp.html), [WP manual](https://frama-c.com/download/wp-manual-30.0-Zinc.pdf), [KLEE docs](https://klee-se.org/docs/), [KLEE releases](https://github.com/klee/klee/releases), and [KLEE license](https://github.com/klee/klee/blob/master/LICENSE.TXT).

**[ANALYTIC]** Frama-C WP is a good option for sequential invariants around helper functions, but it does not itself supply interrupt scheduling. KLEE is useful for symbolic inputs and path exploration, but it is not the shortest route to ISR interleavings and its old numbered release is a maintenance concern. Keep both out of the first race-focused integration.

## 4. Timeline review and measured/simulated diff

**[REPORTED]** Perfetto imports Chrome Trace Event JSON and maps events into its trace tables; it supports duration, instant, counter, metadata, and flow-style event phases. Its Trace Processor CLI and PerfettoSQL support queries and custom metrics; current releases include v58.2 and are Apache-2.0 licensed. The official FAQ calls JSON trace support a legacy format maintained on a best-effort basis. See [external trace formats](https://perfetto.dev/docs/getting-started/other-formats), [Trace Processor CLI](https://perfetto.dev/docs/reference/trace-processor-cli), [PerfettoSQL guide](https://perfetto.dev/docs/analysis/perfetto-sql-getting-started), [trace summaries](https://perfetto.dev/docs/analysis/trace-summary), [FAQ](https://perfetto.dev/docs/faq), [releases](https://github.com/google/perfetto/releases), and [license](https://github.com/google/perfetto/blob/main/LICENSE).

**[ANALYTIC]** Keep a canonical event schema independent of Perfetto: run/profile ID; stable `event_id` and parent/job ID; event kind; engine/track; start and duration in raw CP0 ticks; slot/layer/command; dependency IDs; calibration source and uncertainty label. Export canonical JSONL or CSV plus a Chrome Trace view. Put CPU, ISR, RSP, PI, and SD on separate tracks; use duration events for intervals, instant events for transitions, and flow IDs for issue/completion or producer/consumer relationships. Preserve the raw tick values in event arguments, even if the display timestamp is converted to microseconds.

**[ANALYTIC]** Show physical and simulated traces as separate processes in one normalized view, with original run IDs and clock origins retained. Perfetto makes the trace inspectable and queryable; it does not provide a semantic measured-versus-simulated diff. Build a small SQL or host-side comparison keyed on stable event IDs to report start delta, duration delta, missing/extra events, and per-engine totals. Do not move the source timestamps to align a plot without recording that derived offset.

**[HYPOTHESIS]** First acceptance step: import one synthetic Chrome trace into Perfetto; confirm all five engine/ISR tracks, event IDs/args, slot-state instants, and flows survive. Run a Trace Processor query that returns event count, total duration by engine, PI/SD overlaps, and the keyed measured/simulated delta table. Senior reviewers should be able to identify the critical path, uncovered gaps, buffer reuse, waits, and model residuals from the trace and an accompanying invariant/metric summary.

## Tool choice summary

**[ANALYTIC]** Each row below is a recommendation, not a claim that an integration has already been implemented or validated.

| Concern | Pick | Rejected or deferred | Smallest acceptance |
|---|---|---|---|
| Event simulation | **[ANALYTIC] SimPy** | [ANALYTIC] salabim: credible, no need for a second engine; SystemC/gem5: larger C++/device-model commitment; SDF3: wrong event semantics | [HYPOTHESIS] deterministic fixture replay, exact timing and buffer/resource invariants; then frozen physical trace replay |
| Schedule search | **[ANALYTIC] OR-Tools CP-SAT** | [ANALYTIC] modulo scheduling for steady-state seed only; Halide/TVM for local kernels; Cell/TI are patterns, not schedulers | [HYPOTHESIS] tiny model matches exhaustive optimum; larger candidate replays feasible and meets incumbent |
| ISR/main race | **[ANALYTIC] ESBMC + explicit C interleavings** | [ANALYTIC] CBMC is a capable alternate; TLA+/SPIN are abstract models; Frama-C WP lacks scheduler; KLEE is not a concurrency-first fit | [HYPOTHESIS] old mutant fails at exact read boundary; fixed predicate passes; genuine stall remains detected |
| Trace review | **[ANALYTIC] Perfetto + Trace Processor** | [ANALYTIC] Chrome JSON alone is a lossy/best-effort interchange; no evidence found for a better drop-in semantic diff | [HYPOTHESIS] import fixture, query metrics, and join measured/simulated events by stable ID |

**[ANALYTIC]** The sequence should be: (1) define and freeze the canonical event schema, (2) implement deterministic SimPy replay and invariant checks, (3) add the exact ISR interleaving harness, (4) prove CP-SAT on a tiny enumerated problem, (5) search bounded schedule knobs and replay each result, and (6) review the held-out physical trace in Perfetto after predictions are frozen. This sequence first makes the measurement contract inspectable, then adds optimization pressure.

## Fact-check pass over recommendation-dependent claims

**[REPORTED]** Primary-source checks confirmed: SimPy 4.1.2's tag date is 2026-05-23; OR-Tools v9.15 is available; ESBMC release listings show v8.6 and weekly pre-releases; CBMC release listings show 6.11.0; TLA+ repository describes TLC/PlusCal and MIT licensing; Perfetto v58 release notes describe trace merging and its FAQ describes JSON as best-effort. The source register below links the exact docs/releases used. Release pages are moving URLs and were checked on the report date.

**[REPORTED]** The SD `0.889 ms` task input is supported by the newer 2026-10-19 physical tail report (100,000 random-read observations, p50 0.889 ms; total probe 201,600 random reads across cases). The earlier 2026-10-17 793 µs report is a distinct prior run and remains valid as its historical measurement. The cause of the 96 µs p50 difference is not established; the tail report lists candidate explanations, and the single-card/single-run limitation remains. Therefore the report uses 0.89 ms/read for current planning and does not assert a cause.

**[REPORTED]** W7's 24/24 result is physical validation of the v3 ring ROM over those sessions, while the host harness missed the prior race. It supports a concrete counterexample model but does not demonstrate that a new verifier has already found it. The ESBMC/CP-SAT/SimPy acceptance steps above are proposed work, not completed experiments.

**[ANALYTIC]** The recommendation depends on APIs and modeling capabilities shown in the linked primary manuals, not on claims that any upstream project has an N64 device model or that the proposed integration has already matched held-out hardware data. No simulation accuracy, solver scale, or C-proof result is claimed here.

## Search log appendix

**[REPORTED]** Search pass date: 2026-10-20 PDT. Search results were used to locate primary documentation, project repositories, release records, papers, and vendor manuals; claims in this note point to those primary sources rather than to search-result summaries. More than 40 primary source pages/papers were opened directly.

| Area | Representative queries run |
|---|---|
| DES and system simulation | `SimPy official discrete event docs resources monitoring`; `salabim official repository DES changelog license`; `Accellera SystemC TLM official reference implementation`; `gem5 simulator API TLM system-level model`; `SDF3 synchronous dataflow paper repository` |
| Schedule optimization | `Google OR-Tools CP-SAT scheduling no_overlap cumulative reservoir official`; `OR-Tools v9.15 release license`; `Rau iterative modulo scheduling 1994 DOI`; `Halide asynchronous double buffering schedule lesson`; `TVM TensorIR MetaSchedule official docs`; `IBM Cell SPE DMA double buffering official`; `TI C5000 DMA ping-pong application note` |
| Concurrency and C | `ESBMC concurrency context bound official documentation`; `CBMC __CPROVER_ASYNC_ concurrency API official`; `TLA+ PlusCal tutorial TLC official`; `SPIN Promela manual atomic interleavings`; `Frama-C WP ACSL official manual`; `KLEE symbolic execution official releases license` |
| Trace tooling | `Perfetto Chrome Trace Event JSON external formats Trace Processor SQL official`; `Perfetto best effort JSON FAQ`; `Perfetto v58.2 release license`; `Chromium trace event format specification` |

## Primary-source register

**[REPORTED]** The following primary sources were directly opened for feature, release, license, or limitation checks. Moving branch documentation was checked on 2026-10-20 PDT; versioned release/paper links are pinned where available.

| # | Primary source | Used for |
|---:|---|---|
| 1 | [SimPy resources API](https://simpy.readthedocs.io/en/stable/api_reference/simpy.resources.html) | Resource types and capacity |
| 2 | [SimPy resources guide](https://simpy.readthedocs.io/en/stable/topical_guides/resources.html) | Shared-resource patterns |
| 3 | [SimPy monitoring guide](https://simpy.readthedocs.io/en/stable/topical_guides/monitoring.html) | Event/resource observations |
| 4 | [SimPy core API](https://simpy.readthedocs.io/en/stable/api_reference/simpy.core.html) | Environment and event stepping |
| 5 | [SimPy official tags](https://gitlab.com/team-simpy/simpy/-/tags) | Versions and release dates |
| 6 | [SimPy PyPI](https://pypi.org/project/simpy/) | Package description and distribution |
| 7 | [SimPy license](https://gitlab.com/team-simpy/simpy/-/blob/master/LICENSE.rst) | MIT license |
| 8 | [salabim repository](https://github.com/salabim/salabim) | DES capabilities and license metadata |
| 9 | [salabim changelog](https://github.com/salabim/salabim/blob/master/changelog.md) | Maintenance history |
| 10 | [salabim releases](https://github.com/salabim/salabim/releases) | Release record |
| 11 | [Accellera SystemC/TLM group](https://www.accellera.org/activities/working-groups/systemc-tlm) | TLM status and standard context |
| 12 | [Accellera SystemC downloads](https://www.accellera.org/downloads/standards/systemc) | SystemC 3.0.2 release date |
| 13 | [SystemC reference implementation](https://github.com/accellera-official/systemc) | Reference implementation and IEEE status |
| 14 | [SystemC development guide](https://github.com/accellera-official/systemc/blob/main/docs/DEVELOPMENT.md) | Contribution and license process |
| 15 | [gem5 overview](https://www.gem5.org/about/) | Simulator scope |
| 16 | [gem5 simulator API](https://www.gem5.org/documentation/general_docs/stdlib_api/gem5.simulate.simulator.html) | Simulation control |
| 17 | [gem5 releases](https://github.com/gem5/gem5/releases) | Maintenance/release activity |
| 18 | [SDF3 repository](https://github.com/TUE-EE-ES/SDF3/) | Tool scope and license |
| 19 | [SDF3 ACSD paper](https://sstuijk.estue.nl/publications/acsd06_sdf3.pdf) | Dataflow scheduling model |
| 20 | [OR-Tools CP-SAT scheduling](https://github.com/google/or-tools/blob/stable/ortools/sat/docs/scheduling.md) | Interval and resource constraints |
| 21 | [OR-Tools CP-SAT proto](https://github.com/google/or-tools/blob/stable/ortools/sat/cp_model.proto) | Cumulative/reservoir model API |
| 22 | [OR-Tools job shop](https://developers.google.com/optimization/scheduling/job_shop) | Precedence/no-overlap pattern |
| 23 | [OR-Tools v9.15 release](https://github.com/google/or-tools/releases/tag/v9.15) | Release status |
| 24 | [OR-Tools license](https://github.com/google/or-tools/blob/stable/LICENSE) | Apache-2.0 license |
| 25 | [Rau modulo scheduling paper](https://doi.org/10.1145/192724.192731) | Modulo scheduling scope |
| 26 | [Halide asynchronous scheduling](https://halide-lang.org/docs/tutorial/lesson_24_async.html) | Async producer/double-buffer example |
| 27 | [Halide autoscheduler](https://halide-lang.org/docs/tutorial/lesson_21_auto_scheduler_generate.html) | Kernel schedule generation scope |
| 28 | [Halide releases](https://github.com/halide/Halide/releases) | Project maintenance |
| 29 | [TVM TensorIR](https://tvm.apache.org/docs/deep_dive/tensor_ir/index.html) | Tensor schedule representation |
| 30 | [TVM MetaSchedule](https://tvm.apache.org/docs/deep_dive/tensor_ir/tutorials/meta_schedule.html) | Kernel tuning scope |
| 31 | [TVM releases](https://github.com/apache/tvm/releases) | Project maintenance |
| 32 | [IBM Cell SDK documentation index](https://public.dhe.ibm.com/linux/cellsdk/docs/) | SPE/DMA/simulator manual inventory |
| 33 | [IBM Cell architecture paper](https://research.ibm.com/publications/the-cell-broadband-engine-exploiting-multiple-levels-of-parallelism-in-a-chip-multiprocessor) | Heterogeneous CPU/SPE context |
| 34 | [TI C5000 DMA Applications](https://www.ti.com/lit/an/spra641/spra641.pdf) | Vendor ping-pong DMA example |
| 35 | [ESBMC concurrency theory](https://esbmc.github.io/docs/theory/concurrency/) | Interleavings/context bounds |
| 36 | [ESBMC releases](https://github.com/esbmc/esbmc/releases) | Current release cadence |
| 37 | [ESBMC COPYING](https://github.com/esbmc/esbmc/blob/master/COPYING) | Project/dependency license notes |
| 38 | [CBMC CPROVER API](https://github.com/diffblue/cbmc/blob/develop/doc/cprover-manual/api.md) | `__CPROVER_ASYNC_` interface |
| 39 | [CBMC releases](https://github.com/diffblue/cbmc/releases) | Current version |
| 40 | [CBMC license](https://github.com/diffblue/cbmc/blob/develop/LICENSE) | Redistribution terms |
| 41 | [PlusCal tutorial](https://lamport.azurewebsites.net/tla/tutorial/intro.html) | Concurrent algorithm modeling |
| 42 | [TLA+ tools repository](https://github.com/tlaplus/tlaplus) | TLC/PlusCal, maintenance, MIT license |
| 43 | [TLA+ releases](https://github.com/tlaplus/tlaplus/releases) | Release history |
| 44 | [SPIN manual](https://spinroot.com/spin/Doc/Manual.pdf) | Promela process/interleaving semantics |
| 45 | [Frama-C WP plugin](https://frama-c.com/fc-plugins/wp.html) | ACSL weakest-precondition proof scope |
| 46 | [Frama-C WP manual 30.0 Zinc](https://frama-c.com/download/wp-manual-30.0-Zinc.pdf) | Current proof capabilities |
| 47 | [KLEE documentation](https://klee-se.org/docs/) | Symbolic execution scope |
| 48 | [KLEE releases](https://github.com/klee/klee/releases) | Latest numbered release date |
| 49 | [KLEE license](https://github.com/klee/klee/blob/master/LICENSE.TXT) | License and maintainers |
| 50 | [Perfetto external formats](https://perfetto.dev/docs/getting-started/other-formats) | Chrome JSON import behavior |
| 51 | [Perfetto Trace Processor CLI](https://perfetto.dev/docs/reference/trace-processor-cli) | Query/export interface |
| 52 | [PerfettoSQL guide](https://perfetto.dev/docs/analysis/perfetto-sql-getting-started) | SQL-based metrics |
| 53 | [Perfetto trace summary](https://perfetto.dev/docs/analysis/trace-summary) | Timeline summaries |
| 54 | [Perfetto FAQ](https://perfetto.dev/docs/faq) | JSON best-effort limitation |
| 55 | [Perfetto releases](https://github.com/google/perfetto/releases) | Release activity |
| 56 | [Perfetto license](https://github.com/google/perfetto/blob/main/LICENSE) | Apache-2.0 license |
| 57 | [Chromium trace event format](https://chromium.googlesource.com/catapult/+/HEAD/docs/trace-event-format.md) | Event phases/format reference |

# SC64 observability simulation

T-38 / T64-T10B. **Verdict: feasible with limits for the passive counter core
and simulated PI/arbiter/SDRAM subsystem. Integrated-cart feasibility remains
unresolved. T-38 remains blocked on the requested whole-design resource delta.**

Default `make` passes both counter suites and three seeds of one million
post-reset cycles. This establishes behaviour neutrality in the tested model;
it does not establish full-top equivalence, capacity fit, routed timing or a
usable cart API. No device commands, flashing, GPU/WRX actions, network source
acquisition, upstream issue or PR were performed. Only Paperclip control-plane
networking was used. The research corpus was read only.

## Provenance and scope

Design: [T-37 DESIGN.md](../design/DESIGN.md). Upstream SC64 revision:
`a1e7996d2cbe`, corpus source ID `sc64-repo-a1e7996`. Corpus revision
`f4eeadbfd629` is a separate identity. Official mocks/harness source:
`b37d687ed345`, documented in
`/Volumes/NVM/n64-research/n64-reference/flashcarts/sc64/SC64_VERILATOR_TESTS.md`.
These are source/simulation results, not evidence of deployed gateware.

`prepare.sh` copies the pinned RTL and official test tree under ignored `work/`.
`counters.patch` adds `fw/rtl/sc64_observe.sv`; `observe.sv` is its editable
source. The module was unchanged in this continuation. It implements the
77-accumulator logical schema, six ages/maxima, sticky carries/clipping,
arm/freeze/reset control and indexed readout. `TARGETS=1` is the SDRAM profile;
`TARGETS=7` enables all three target banks. GPL licensing is preserved.

The patch remains a **counter-core patch**, integrated in `path.sv` only.
Production top-level taps, cfg register allocation/exposure, legacy-register
compatibility and a cart retrieval API have not been implemented or verified.

The adapter uses real PI, arbiter, DMA and SDRAM controller RTL, official
FIFO/DMA/SDRAM mocks, and fixed-delay flash/BRAM targets. The SDRAM mock returns
a synthetic sequence rather than stored addressed contents. SD DAT/CRC and
USB FT1248 are outside this path; their observer events receive synthetic unit
stimulus. No SD-card timing or end-to-end SDRAM write/read integrity is claimed.

Preparation removes three unused complex slave modports from both copies of
`n64_reg_bus.sv` for Verilator compatibility. The PI controller modport remains
unchanged. The production top would need those slave semantics preserved.

## Startup diagnosis and passing checks

The old testbench recursively instantiated its own top as the baseline while
building with `-GOBSERVE=1`. Inspection of its generated model found a baseline
trace declaration/read sites but no baseline datapath or trace driver. The
initial and post-reset failures therefore did not establish a functional
counter-induced divergence. This continuation replaces recursion with sibling
`path_core` instances, explicitly selecting `OBSERVE=0` and `OBSERVE=1`.
The generated model now contains both datapaths. Field-group and XOR diagnostics
remain enabled, with **no idle-value masking**. Register selects were added to
the trace to complete PI output coverage.

| Check | Result |
| --- | --- |
| Default `make` | PASS; binary failures propagate directly |
| Reduced-width independent model | PASS, 10,667 cycles; 4-bit +1/+2 wraps, clipping, capture priority, censoring, errors and indexed reads |
| Production-width independent model | PASS, 76,205 cycles; all 77 counters and six ages/maxima checked each edge, all eight latency bins, 16-bit clipping, freeze/censor/control and indexed reads |
| Seed 1 | PASS, 1,000,000 post-reset cycles / 3,000,000 phase comparisons; 10,840 PI words and 168,196 PI output phases checked |
| Seed 27 | PASS, 1,000,000 post-reset cycles / 3,000,000 phase comparisons; 11,351 PI words and 178,856 PI output phases checked |
| Seed 1996 | PASS, 1,000,000 post-reset cycles / 3,000,000 phase comparisons; 10,986 PI words and 175,039 PI output phases checked |
| Depth analyzer | Go race tests and vet pass; tests reject cycles/undriven inputs and verify FF boundaries |

Each seed checks the full observer bank against an independent software model,
including SD/USB transfers to all three targets, PI SDRAM completions, overlap,
gating and odd-byte totals. The trace contains every arbiter, SDRAM and PI
interface output at pre-rise, post-rise and post-fall phases. The extra 16 reset
cycles are excluded from the million-cycle denominator.

PI data checks use an independent four-word queue of data entering the read
FIFO, enforce ordering/occupancy, and check forwarding through the output
pipeline while output-enable is asserted. This verifies delivery of mock data
through PI; it does not create an addressed memory model. Production 32-bit
accumulator wrap was not forced; reduced-width instances exercise the same
parameterized carry expressions.

Native target was rechecked as Apple M2 Ultra, 24 cores, arm64 macOS, Apple
Clang 21, NEON and ARM SHA-512 available. Verilator 5.054's effective compilation
uses `-mcpu=apple-m2 -std=c++17` and ends with `-Os`, overriding earlier `-O3`;
no O3 claim is made. Binaries are arm64 Mach-O. The depth tool records
`GOARM64=v8.5`, `CGO_ENABLED=0`, Go 1.27.3.

## Yosys estimates — observer only, not a whole-design delta

Yosys 0.70, `synth_lattice -family xo2`; both standalone mappings complete
with zero check problems. SDRAM mapping is the preserved prior result for the
unchanged observer; the full profile was synthesized in this continuation.

| Profile | LUT4 | CCU2D | TRELLIS_FF | EBR |
| --- | ---: | ---: | ---: | ---: |
| SDRAM, TARGETS=1 | 1,557 | 865 | 1,611 | 0 |
| Full, TARGETS=7 | 2,463 | 1,409 | 2,667 | 0 |

**These are not patched-minus-baseline whole-cart resources.** Carry cells also
consume logic; LUT4 alone is not occupancy. No remaining 7000HC capacity or
capacity fraction can be established from these results.

The native SV frontend silently creates one-bit interface members under
permissive parsing. Strict probes with `-defer -noautowire` reject the
unbound-controller case and explicit bound-interface wrapper in
`frontend_probe.sv`, before synthesis, on unresolved interface members.
The bound probe fails at `bus.request`; the controller probe at `mem_bus.wdata`.
Further attempts were stopped under the repeated-failure rule. No baseline
netlist from that frontend was accepted. `read_slang` is unavailable; neither
Slang nor sv2v is installed. No tools, licenses or source were downloaded.

`make frontend-check` is an opt-in reproduction of the known frontend failure,
outside default `make`. Do not remove strict checking to manufacture a resource
delta. The unblock action is a validated offline SV frontend or independently
behaviour-verified interface lowering, followed by actual baseline and
instrumented production-top synthesis.

## Logic-level estimate — not routed timing

`go/main.go` traverses mapped observer nets from top inputs/FF Q to FF DI/CE/LSR
and outputs, with FFs as boundaries. Each LUT4 or CCU2D is one mapped-cell level.
All cell-input/output arcs are conservatively included; this can overestimate
paths and is not a vendor delay model. Unrecognized cells, undriven inputs and
combinational cycles fail analysis.

| Sink group | SDRAM profile levels | Full profile levels |
| --- | ---: | ---: |
| Accumulators, per enabled counter | 16–30 | 16–30 |
| Sticky overflow | 32 | 32 |
| Running ages | 10 | 10 |
| PI maximum | 13 | 13 |
| Read/write wait maxima | 12 | 13 |
| Clipping flags | 3 | 3 |
| Capture sequence | 8 | 8 |
| Indexed data output | 9 | 10 |

The longest overflow witness has six LUT4 and 26 CCU2D levels. Per-counter and
control results are in `evidence/observer-*-depth.json`. This covers observer
logic only; it excludes production tap decode/loading, register exposure,
placement and routing. The source LPF requests **100 MHz / 10 ns**
(`source/fw/project/lcmxo2/sc64.lpf:217`); levels cannot be converted to
nanoseconds or slack here. No Fmax, fit or timing closure is asserted.

An authoritative check needs integrated RTL, exact
`LCMXO2-7000HC-6TG144C`, existing LPF constraints, Diamond synthesis,
place-and-route, and setup/hold/resource reports for observer paths and functional
paths loaded by the taps. Diamond installation/licensing remains an owner choice.

## What working counters would explain

The attributed physical engram-streaming study
[`2026-10-21_sd_pi_overlap_physical_results_v1.md`](../../../docs/research_notes/2026-10-21_sd_pi_overlap_physical_results_v1.md)
reports an eight-read token at 77.61 ms serialized versus 72.18 ms overlapped
(50 paired trials), a 64 KiB weight DMA at 4.432 ms, and SDRAM-targeted reads
hidden in 0/20 trials. These are historical physical observations, not results
of this simulation.

SD bytes by target during PI activity, overlap/gating cycles, behind-DMA counts
and overlap-tagged PI latency would separate productive SD→BRAM overlap from
SD→SDRAM suppression and residual already-accepted DMA service, following
T-37's pinned arbiter analysis. Counters would not measure the MCU command
round trip or prove token speedup; no retrospective values are invented.

## Evidence and continuation

`evidence/` holds passing logs, per-path depth/cell summaries and frontend
failures. Prior failed differential logs remain preserved. Larger netlists and
compiler/synthesis logs are under
`/Volumes/NVM/Tensor64-Private/working/sc64_observability_v1/T-38/resume/`,
with hashes in `evidence/resume-private.sha256`.

The startup blocker is resolved. Remaining acceptance gap: faithful
baseline/instrumented production-top synthesis and its 7000HC capacity fraction;
production exposure/compatibility also remains unimplemented. Do not repeat the
strict native frontend failures without changing the frontend/lowering method.
After simulation/integration acceptance, the owner-choice next step remains
Diamond place-and-route, then an explicitly authorized flash on a spare cart.

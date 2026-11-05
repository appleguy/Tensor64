# SC64 observability simulation — incomplete prototype

T-38 / T64-T10B. **Verdict: not feasible in the current prototype.** The
mandatory behaviour-neutral check fails before stimulus begins. This is a
failure of the current simulation prototype's acceptance criteria, **not a
finding that MachXO2 instrumentation is inherently infeasible**. Gateware fit,
timing and hardware feasibility remain unresolved. T-38 must remain blocked.

No device commands, flashing, GPU/WRX actions, network source acquisition,
upstream issue or PR were performed. Paperclip control-plane access was used.
The research corpus was read only; local working copies are under `work/`.

## Provenance and implementation

The design is [T-37's DESIGN.md](../design/DESIGN.md). Upstream SC64 is
`a1e7996d2cbe`, recorded by corpus source `sc64-repo-a1e7996`; the corpus
revision `f4eeadbfd629` is a separate identity. The official harness/mocks are
from branch `b37d687ed345`, documented by
`/Volumes/NVM/n64-research/n64-reference/flashcarts/sc64/SC64_VERILATOR_TESTS.md`.
The source paths below are relative to that corpus SC64 directory.

`prepare.sh` copies the pinned main RTL and the official branch test tree.
`counters.patch` adds `fw/rtl/sc64_observe.sv` against the pinned upstream tree.
`observe.sv` is its editable source; rerunning preparation regenerates the patch.
The copied trees are ignored rather than committed. The upstream repository is
GPL-3.0; new prototype files carry GPL-3.0-or-later identifiers.

The passive observer implements the logical 77-accumulator T-37 schema, six
16-bit ages/maxima, wrapping accumulators with sticky carry flags, clipping,
freeze/arm/reset priority, a sequence and indexed read interface. `TARGETS=1`
is the recommended SDRAM bank; `TARGETS=7` retains all three target banks.
The test adapter instantiates the full profile next to an uninstrumented
instance. **The patch does not yet wire a production N64 cfg register extension,
modify the real top-level gateware, or establish a usable cart telemetry API.**

`path.sv` combines the real main-snapshot PI, memory arbiter, two DMA engines
and SDRAM controller with the official DMA-controller/FIFO/SDRAM mocks. The
SDRAM mock supplies synthetic sequential read data, not an addressed memory
array. Flash and BRAM use new fixed-delay target mocks. The SD DAT/CRC engine
and USB FT1248 protocol are outside this adapter. Their event accounting is
exercised with synthetic inputs only; the legacy USB bench was copied but has
not been ported into the new default target.

Verilator 5.054 cannot parse the unused complex slave modports in
`rtl/n64/n64_reg_bus.sv:42–64`. Preparation removes those three **unused slave
modports** from both copied variants; the controller modport used by PI remains
unchanged. This is a simulator compatibility edit outside `counters.patch`,
explicitly recorded in `prepare.sh`. No functional RTL was intentionally changed.

## Results and failed checks

| Check | Recorded result |
| --- | --- |
| Native compilation | Verilator and Apple Clang 21 compiled both benches for the actual Apple M2 Ultra host with `-mcpu=apple-m2 -std=c++17`. The requested `-O3` is followed by Verilator's `-Os`, so effective optimization is `-Os`; the build log records this. Output is arm64 Mach-O. |
| Independent counter model | PASS: 10,340 event-level cycles using 4-bit accumulators and 4-bit ages; all 77 values, six ages/maxima, overflow/clipping and capture metadata compared after every edge. |
| Carry/control boundaries | PASS within that unit test: +1/+2 wraps, age clipping, frozen stability, freeze over arm, arm-crossing request censoring, synthetic SD stop/error accounting. |
| Initial differential suite | FAIL at cycle 0 for seeds 1, 27, 1996, before reset completed. Preserved in `evidence/initial-differential-failure.txt`. |
| Retry with comparison after 16 reset cycles | FAIL at cycle 16 for those seeds. Preserved in `evidence/post-reset-differential-failure.txt`. Cause remains undiagnosed. |
| Three million-cycle equivalence runs | **NOT PASSED.** Each intended run exited at its first comparison. No million-cycle, data-integrity or PI/SD/USB coverage claim is justified. |
| Final `make` | Not rerun after repeated failures. Expected to fail on the unresolved differential check. |

The original recipe used `binary | tee log`; local make/bash did not propagate
the binary's failure, so it launched every seed despite the first failure.
The recipe now uses a standalone binary command redirected to a file, followed
by `cat` only on success. The repeated-failure rule stopped further bench
attempts. This recipe correction has not been verified by another bench run.
The counter unit source's inaccurate mention of a future `unit16` suite was
also corrected; a production-width histogram boundary suite is still missing.

The checker compares a packed trace containing arbiter downstream request,
write/mask/address/data and upstream ack/data, SDRAM command/address/mask/data
and output-enable, and PI memory/register/pin/debug outputs at three phases per
cycle. A mismatch fails immediately. Next work must diagnose the baseline /
candidate startup mismatch before changing what the comparison includes. It
must not suppress or mask genuine functional divergences. The current driver
uses HIGH→LOW→VALID pin phases and active-low read strobes, but successful
handshake, output-data correctness and randomized coverage remain unverified.

## Preliminary yosys estimate — observer only

Command: `make observer-estimate`, using Yosys 0.70 and
`synth_lattice -family xo2`. The completed synthesis reported zero check
problems. Raw log and netlist are retained with private evidence.

| Standalone SDRAM-profile cell | Count |
| --- | ---: |
| LUT4 | 1,557 |
| CCU2D | 865 |
| TRELLIS_FF | 1,611 |
| EBR | 0 |

**This is not the requested patched-minus-baseline whole-design delta.** There
is no unpatched baseline synthesis yet. Carry cells also occupy logic resources;
the LUT4 count alone must not be quoted as total logic occupancy. Therefore no
7000HC fit or spare-capacity percentage is claimed. The indexed read mux and
observer state are present; production tap decoding and register integration
are absent. The full-profile synthesis has not been run.

The native Yosys frontend accepted interface syntax during a probe but produced
implicit one-bit members instead of correctly lowering the SC64 interfaces.
Such a result is unsuitable for a baseline estimate. The optional Slang plugin
was not installed. No tools or licenses were installed and no network was used
to work around that limitation.

## Logic-level timing estimate — not completed

The relevant constraint is 100 MHz / 10 ns, from
`source/fw/project/lcmxo2/sc64.lpf:217`. No per-path mapped depth analysis has
been completed. Source-level risks are 32-bit increment/+2 carry with overflow
capture, 16-bit saturating ages and maximum comparators, histogram decode,
read-index muxing, and capture-control fanout. No Fmax or slack is asserted.
Standalone mapping demonstrates that Yosys can lower this observer; it does
not demonstrate that an integrated design meets the clock constraint.

An authoritative fit/timing check needs a correctly integrated top-level
design, the exact LCMXO2-7000HC-6TG144C part and existing LPF constraints,
Lattice Diamond synthesis/place-and-route, and a timing report covering all
counter paths and functional paths loaded by the new taps. Check setup/hold,
fanout/routing and remaining resources. Installing/licensing Diamond is an
owner choice; no license or installation is requested by this prototype.

## What working counters would explain

The physical engram-streaming study in
[`2026-10-21_sd_pi_overlap_physical_results_v1.md`](../../../docs/research_notes/2026-10-21_sd_pi_overlap_physical_results_v1.md)
reports an eight-read token at 77.61 ms serialized versus 72.18 ms overlapped
(50 paired trials), with a 64 KiB weight DMA at 4.432 ms. Its C6 SDRAM-targeted
reads were hidden in 0/20 trials. These are attributed physical results from
that pinned historical experiment, not measurements made by this prototype.
The study distinguishes SD reads into SC64 BRAM from SDRAM-targeted reads
during a PI weight stream. T-37's
source study independently identifies the relevant mechanism:
`source/fw/rtl/memory/memory_arbiter.sv:39–52,54–99,148–193` masks non-N64
SDRAM requests while PI is active and does not apply that mask to BRAM.
Per-target SD bytes during PI-busy time, overlap denominators, gated cycles,
behind-DMA counts and overlap-tagged PI latency would distinguish productive
SD→BRAM overlap from SD→SDRAM suppression and residual accepted-DMA service.
They would not measure the MCU command round trip or prove an end-to-end token
speedup. This failed bench supplies no retrospective counter values.

## Continuation and owner choice

1. Diagnose the post-reset differential mismatch; preserve both failed logs.
   Add diagnostic XOR/field reporting before another attempt. Keep immediate
   failure propagation and stop after two identical failures.
2. Verify the PI handshake and data checks; run all three seeds for at least
   one million **post-reset compared** cycles each. Independently verify every
   production-width counter and boundary, not only reduced-width arithmetic.
3. Integrate passive taps/readout in the real gateware, test legacy register
   behavior and coherent frozen reads, and produce a baseline/patch XO2 delta
   with a correct SV frontend and per-path logic-depth estimate.
4. Only after simulation acceptance, the owner-choice next step is Diamond
   place-and-route/timing review, then an explicitly authorized flash on a
   spare cart. Nothing in this prototype authorizes that step.

The useful next action is software diagnosis, not hardware access. Source and
evidence stay under the T-38 write boundary; unrelated shared-main changes are
preserved.

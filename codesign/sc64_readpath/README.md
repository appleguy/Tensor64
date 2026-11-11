# Experimental PI read bypass — no flash

`fast-read.patch` applies to the **stock** `fw/rtl/n64/n64_pi.sv`, not the
profiler-instrumented version. It keeps the two-flop /RD synchronizer and
captures the prefetched memory FIFO word into the existing PI output register
on the synchronized falling edge, one 100 MHz clock before the stock path.
The normal `read_op`, FIFO pop, debug and address handling are unchanged.
Use either this patch or the current profiler, not both. This is an experiment,
not a validated hardware image.

Run `SC64_SRC=<profiler source tree> ./codesign/sc64_readpath/simulate.sh`.
The bench compares patched and stock complete PI controllers, with an ideal
zero-wait memory returning address-dependent words. It reads 16-word blocks
from non-adjacent starts, including the stock 128 KiB memory-address wrap, across ten 100 MHz clock
phases. It tests simplified PWD=3 and PWD=4 strobes (64 and 80 ns /RD low,
respectively) with 16 ns high for RLS=0. The project physically observed PWD=3
failures at `(5,3,15,0)`; see `docs/research_notes/2026-10-24_fast_pi_headroom_v1.md`.
Sampling 1 ns before /RD rises, the ideal model has zero failures for **both**
controllers: it does not reproduce the physical failures. At an assumed 17 ns
setup budget the patched path passes all 320 samples while stock misses 96;
this is a sensitivity test, not a measured N64 sampling aperture. It also
retains earlier synthetic 48/32 and 64/32 ns timing stress tests. LAT, PGS,
page timing and real bus turnarounds are not modeled.

The bench also models 10 ns extra delay on both /RD edges (a digital sensitivity
case, not an analog metastability model), and a single stalled-prefetch wait and
recovery followed by eight words, four register-bank reads, and 800
combinations of /RD phase and memory-release offset around a second read.
Those 800 cases match stock and return the next word with the immediate-address
memory model. A wait/flush/nonsequential-restart case exposes a pre-existing
stock hazard in an alternative model: if the backend latches the first request
and returns it after the new-window FIFO flush, **both** controllers return the
old word instead of the new one. The separate `pi_arbiter_tb.sv` connects both real PI controllers to the stock
SC64 `memory_arbiter.sv`, holds an SDRAM response across the address change,
and reproduces the same stale word; an unstalled control returns the correct
new word. The downstream SDRAM responder is deliberately held by the bench;
actual SDRAM service time, PI abort/restart timing and physical reachability
remain unverified. This hazard must be resolved or ruled out before deployment,
not counted as a data-integrity pass. The bench checks that
an ideal /RD edge first passes through both synchronizer stages before the read
event and early output capture. The two-flop synchronizer is unchanged. Digital simulation cannot
represent metastability: the first flop is assumed to resolve before the second
samples it, and phase or delay coverage does not establish MTBF. Overlapping
pending waits with other strobe/flush patterns, a realistic memory backend,
real N64 setup and multiple memory-bank cases require further tests.

The PI v2 model uses 13,786,880 weight bytes and **20** requests per G3 token,
from `docs/research_notes/2026-11-10_pi_timing_v2_physical_results.md`.
`python3 codesign/sc64_readpath/pi_projection.py --requests 20` gives 708.197 ms
stock and 590.168 ms fast PI service, assuming only its byte-dependent term
scales by 5/6; at 817.8 ms baseline and serialized non-overlap, the PI share is
86.60% and projected token time is 699.771 ms. This is extrapolation, not a
validated five-cycle result, and ignores extra input/SD traffic and contention.

## Hazards and post-approval validation

* FIFO-empty/wait remains handled by the stock path; bypass is inhibited while
  waiting, so it offers no early-data guarantee when prefetch cannot keep up.
  An old backend response arriving after a new FIFO flush can produce stale
  data in the real arbiter simulation with a deliberately stalled SDRAM
  responder on both paths; physical reachability and other overlaps need testing.
* Output enable and /RD synchronization are unchanged, but data changes earlier.
  Digital simulation excludes output pad delays, contention, hold time, and
  metastability; timing closure alone cannot establish console compatibility.
* ROM and SDRAM-selected memory ports share this bypass; flash-backed, boot ROM,
  SRAM, shadow, bank switching and 128 KiB address wrap need individual tests.
  Register-bank reads stay on the original path. Prefetch/burst alignment and
  non-sequential starts must be exercised at all boundaries.
* Only after the separate recovery, backup and flash-approval gates, run the
  existing `pi_dom1_soak_probe` byte-exact readback across the stock (5,4,15,0)
  setting and candidate faster settings, long sequential and randomized reads,
  alignments, page/bank edges, warm/cold starts, then G3 exact-output and timing
  tests. Never treat this simulation as authorization to flash.

## Offline Diamond build (no flash)

With the lead-authorized Diamond flow, a stock-PI-only build for
`LCMXO2-7000HC-6TG144C` completed in the separate
`/Volumes/NVM/Tensor64-Private/working/sc64_fpga_profiler_v1/src_fast_readpath_seed7`
copy. Its `release.sty` selects one placement iteration, start cost table 7,
and stop-on-zero; the original strategy is saved alongside it. The stock PI
baseline (SHA-256 checked by `simulate.sh`) was renamed to `n64_pi` and this
patch applied; the profiler is not integrated. The build used
`MAC_ADDRESS=02:54:36:34:53:43 ./docker_build.sh fpga`.

The routed timing report gives **+0.035 ns** worst setup slack for the
100 MHz `clk` preference, maximum 100.351 MHz, and zero scored setup/hold
errors. Map uses 3158/3432 slices and 26/26 block RAMs. This is a very small
margin, not a safety qualification: the report lists 47 unconstrained input
setup and 75 unconstrained output paths, including relevant asynchronous I/O;
PI input/output timing is not established. The same report lists an
unconstrained /RD input path with 1.461 ns pad-to-register delay (1.644 ns
including setup), and an unconstrained `n64_pi_ad[8]` clock-to-pad path of
3.332 ns. The testbench separately sweeps phases with illustrative rounded
2 ns input and 4 ns output/enable delays; this is not post-route simulation,
a worst-case bound across pads/corners, or a PI setup/hold constraint. Both
paths pass that test at the assumed 1 ns pre-rise sample point; it does not
reproduce the physical stock failures. The `.jed` and timing report are
in the copy's `fw/project/lcmxo2/impl1/`; the `.jed` SHA-256 begins
`bdf48f6b`. This is a Diamond result, **not** the originally requested open-flow
nextpnr result. No console was accessed and the image is not cleared for use.

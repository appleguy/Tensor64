# Experimental PI read bypass — no flash

`fast-read.patch` applies to the **stock** `fw/rtl/n64/n64_pi.sv`, not the
profiler-instrumented version. It keeps the two-flop /RD synchronizer and
captures the prefetched memory FIFO word into the existing PI output register
on the synchronized falling edge, one 100 MHz clock before the stock path.
The normal `read_op`, FIFO pop, debug and address handling are unchanged.
Use either this patch or the current profiler, not both. This is an experiment,
not a validated hardware image.

Run `SC64_SRC=<profiler source tree> ./codesign/sc64_readpath/simulate.sh`.
The bench compares patched and stock complete PI controllers, with a zero-wait
memory model returning address-dependent words. It reads 16-word blocks from
non-adjacent starts across ten 100 MHz clock phases. Its **synthetic** five
PI-cycle waveform is 48 ns low, 32 ns high, sampled 1 ns before /RD rises;
the six-cycle waveform is 64 ns low, 32 ns high. These are strobe assumptions,
not a validated G3 register-to-waveform model or analog pad timing. Simulation
cannot represent metastability: both flops and all later logic are ideal; the
first flop is assumed to resolve before the second samples it. Phase coverage
does not establish synchronizer MTBF. FIFO starvation, turnaround, actual N64
sampling/setup and back-to-back page-boundary behavior require further tests.

## Hazards and post-approval validation

* FIFO-empty/wait remains handled by the stock path; bypass is inhibited while
  waiting, so it offers no early-data guarantee when prefetch cannot keep up.
  Overlapping a pending wait, a new strobe or FIFO flush needs explicit testing.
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

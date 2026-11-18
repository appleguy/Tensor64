# SC64 profiler: isolate the byte-count increment in the next area experiment

**Keep the flash hold.** Of five module-only Yosys mappings on the actual
48-bit-tick SD-safe profiler, sharing the byte-count increment is the only
tested cut that saves area. It removes 31 LUT4 and 16 carry primitives
without adding registers or using another EBR. Prefer it as a single-factor
variant for the next admitted full-design Diamond MAP/TRACE comparison.
Do not bundle the registered counter predicates: they raise LUT4 cost and
have no routed timing evidence.

## Why test the counter cones?

The archived 100 MHz Diamond TRACE reports show different dominant paths
with the same source and different placement:

| Seed | Example failing setup cone |
|---|---|
| 17 | profiler `seq[31]` to `serial_word[1]` |
| 19 | profiler `failure_total[6]` to `failure_total[31]` |
| 27 | SD RX FIFO `count_pipe_12` to `sd_scb.clock_stop`, +0.001 ns past its budget |

Seed 27 independently misses the PI /RD NET ceiling (1.247 ns vs 0.931 ns).
Optimizing profiler-local arithmetic cannot be credited with fixing either
non-profiler path. The source TRACE sections come from
`src_prof_summary_c1/sim/flash_readiness_20261117/route_async_seed{17,19,27}/out/route.twr`
under the retained private profiler root, SHA-256 respectively
`9729822efa1623548c6032b4bc0ac21c9c4bfc24abeb2fccaea2407b655a8a39`,
`60c75903ef73a22e3b9022146cb09e204f641ae844d5c4909c3b5dd0bb7b939d`, and
`b41fc7928e69590ce607eb54692abef7c39fb2636897d7069b473ca5cff5bfe8`.

## Isolated measurements

The [reproducible receipt](counter_cones_sd_safe.json) pins source, each
generated RTL variant and tool. All variants use the same automatic RAM
mapping, so this is independent of the earlier RAM style experiment.

| Profiler-only variant | LUT4 | CCU2D | FF | EBR |
|---|---:|---:|---:|---:|
| Baseline SD-safe source | 833 | 127 | 602 | 1 |
| Register sequence nonzero | 872 | 127 | 603 | 1 |
| Also split 32-bit saturating counters into 8-bit increments | 856 | 127 | 606 | 1 |
| **Share byte-count increment only** | **802** | **111** | **602** | **1** |
| Combine all cuts | 887 | 111 | 606 | 1 |

The preferred variant computes `byte_count + 2` once and selects old vs
incremented bytes at the raw serialization boundary. Both existing strobe
paths already require active/strobe. Update edges and MMIO layout are
unchanged. The SAT check proves arithmetic equivalence for all 32-bit
states and the wrap/saturation invariants for the other variants, not
full sequential or mapped-netlist equivalence. Baseline and preferred
variant both pass the 8- and 10-window 4 KiB summary tests and the added
raw/summary test with a final data strobe on the same edge as window end.
The exact private SD-safe prefix is in [the previous note](RECORD_RAM_MAPPING_20261118.md).

Run:

```sh
python3 compare_counter_cones.py /path/to/pinned/n64_profiler.sv --candidate /new/path/shared.sv
iverilog -g2012 -s counter_boundary_tb -o /tmp/counter_boundary /new/path/shared.sv counter_boundary_tb.sv
vvp /tmp/counter_boundary
```

Primitive deltas cannot be converted to Diamond packed slices or added to
the previous EBR result. Neither closes the 230-slice deficit or proves
timing closure. Keep the SD/MCU initialization RAM and original PI NET
limits; require full-design comparison plus existing functional,
timing and owner admission gates. No private source, bitstream, or
cartridge was changed.

## Follow-up: whole-module state transition and readback proof

The isolated **shared increment only** arm now has a full source-level
transition proof, not just the arithmetic identity above. Yosys elaborates
both pinned versions and maps their 64×16 record RAMs to state vectors for
the proof only. The checker pairs every positive-edge DFF by exact named Q
bits, cuts out each DFF, and presents its current value as the same
arbitrary input in both circuits. It compares each next-state bit and every
MMIO read-data bit, with no host-transaction, strobe, reset, or current-state
legality constraints. This proves equal cycle-by-cycle behavior from equal
defined state, including arbitrary identical initial RAM contents.

| RTL | Compared state | Compared readback |
|---|---:|---:|
| [SD-safe 48-bit](shared_increment_transition_sd.json) | 93 vectors / 1,602 bits, including all 1,024 RAM bits | 16 bits |
| [Public 64-bit](shared_increment_transition_public.json) | 93 vectors / 1,698 bits, including all 1,024 RAM bits | 16 bits |

The SD-safe candidate digest exactly matches the earlier 802 LUT4 / 111
carry result. A deliberately wrong late-end arm ignores the strobe in the
capture selector. With an earlier strobe already seen, no strobe on the
raw-window end edge and a count of `0xfffffffe`, the checker finds the
baseline retaining `0xfffffffe` and the mutant wrapping to zero. A wrong
source digest is rejected. Host integrated raw, both 4 KiB summary cases,
and both decode tests pass; the exact SD-safe baseline and candidate also
pass both summary cases and the raw/summary same-edge boundary test.

```sh
python3 prove_shared_profiler_state.py /path/to/pinned/n64_profiler.sv
```

This abstracts the RAM to logical flip-flops, not physical EBR behavior
during power-up/read-write collisions. It does not prove stock-vs-profiler
PI equivalence, clock/CDC margins, SD boot or mapped/full-design timing.
Do not substitute it for admitted full-design testing, actual Diamond
MAP/TRACE limits or the independent owner flash gate. No bitstream was
built or flashed.

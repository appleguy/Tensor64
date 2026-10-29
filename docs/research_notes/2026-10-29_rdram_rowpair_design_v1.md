# Matched RDRAM row-pair probe design

**Evidence class: HOST-DESIGN / HOST-BUILD.** This note records source behavior and the new host-built experiment. No ROM capture or console run exists. No independent review was requested or performed.

## What the existing probes call a pair

A “pair” means two physical addresses, A and B. In both source probes, their timed kernels alternate uncached 32-bit reads between A and B. One loop iteration is one 32-bit read; two consecutive iterations visit both addresses once. At 2,048 operations, each source window therefore contains 2,048 loads (1,024 A/B cycles). The stock baseline note calls its 3.77 Count-tick difference a “two-address iteration”; reading its code and case manifest, that divisor is one access/loop iteration. The new capture records operation counts and raw ticks so a full A/B cycle cannot be confused with one access.

| Source case | Address definition | Timed code and loop overhead | Cache state and window |
|---|---|---|---|
| Stock same-row | `A = slice_base + 0x80000`; `B = A + 64` | `k_alternate()` chooses A for even `i`, B for odd `i`, then performs one volatile 32-bit load. `loop_control_hot_pair` calls the same kernel over two cached hot addresses 64 bytes apart. That control is a separate case, not paired with each row case. | Target loads use KSEG1. The 2,048-operation window is `C0_COUNT()` immediately around the loop with interrupts disabled; digest work follows the window. VI is explicitly turned off before cases. |
| Stock row conflict | Same A; `B = A + 2048` | Same one-load loop. | Same target cache and timing window as stock same-row. Seven repetitions; the stock generator shuffles the case table once. |
| Geometry same-row | `A_d = d * 2 MiB + 1 MiB`; `B = A_d XOR 8` in the published 8-byte case | `k_pair()` emits alternating A and B loads in an eight-load unrolled body. `ovh_pair` calls that same function on two cached addresses 2 KiB apart. It is a separate overhead case, not paired per target sample. | Target pair uses KSEG1. The geometry main loop has one untimed pass and seven timed passes; target runs quiesce cache before timing. The timed window brackets the `k_pair` call with Count and interrupts disabled. In the cited physical capture, VI was off at boot. |
| Geometry row conflict | `A_d`; `B = A_d XOR 2048` | Same unrolled `k_pair()` path. | Same geometry cache preparation and timing window. |
| Geometry bank crossing | `A_1 = 3 MiB`; `B = A_1 XOR 1 MiB = 2 MiB` | Same `k_pair()` path. This crosses a 1 MiB boundary while staying in the 2 MiB selector. | Same geometry cache preparation and timing window. |
| Geometry selector crossing | `A_1 = 3 MiB`; `B = A_1 + 2 MiB = 5 MiB` | Same `k_pair()` path. This is the historical adjacent-selector geometry pair. | Same geometry cache preparation and timing window. |

The stock and geometry cases have the same total number of 32-bit loads, but the code differs: one load per counted loop iteration in stock versus eight loads in an unrolled geometry loop body. Their nulls also differ: stock’s pair is 64 bytes apart; geometry’s is 2 KiB apart. Stock counts seven timed passes without a target warm-up; geometry has one untimed warm-up pass. Both do checks after timing, but their measured raw totals include their own loop/control costs. Neither old format pairs a null window directly with each target repetition.

The geometry ROM’s CPU pair sweep uses the addresses described above. Its wider probe also contains PI/SP work and special VI-blank windows; those are separate families and do not form part of the paired CPU window. The stock-timing probe likewise has separate DMA and sequential-access families. This design note compares only CPU pair windows.

## What the published summaries establish

The stock baseline note reports same-row medians of 40,426–40,439 ticks and 2 KiB conflict medians of 48,157–48,159 ticks over 2,048 loads. It summarizes the difference as about 7,719 ticks, or 3.77 ticks per counted operation.

The geometry expansion note reports 35,454 ticks for the 8-byte same-row pair and 43,189 ticks for the 2 KiB conflict pair. Its derived per-access difference is 80.6 ns using the nominal 46.875 MHz Count rate. The raw difference is 7,735 Count ticks over 2,048 loads: 3.778 ticks/load. At the nominal Count rate, that is 80.59 ns/load. These reported locality deltas agree to about 0.2%; 3.77 Count ticks and 80.6 ns are not contradictory when the nominal clock is used.

The absolute windows differ: in the cited summaries the stock same-row and conflict totals are each about 2.43 ticks/load higher than their geometry counterparts. The different loop, warm-up, and null paths are plausible contributors, but this is an inference until the new matched kernel runs. The main experiment tests the differential penalty and whether per-case hot-null subtraction removes that absolute offset. It does not change or reinterpret any old capture.

## New probe protocol

`benchmarks/n64/rdram_rowpair_probe/` builds one ROM with six explicit pair geometries: the two stock definitions, the geometry 8-byte same-row and 2 KiB conflict definitions, the geometry 1 MiB bank crossing, and the geometry 2 MiB selector crossing. Each geometry has load and store rows. The only timed kernel selects A or B once per operation and either loads or stores one word; this is shared by target and null windows.

Each target row is paired with a cached hot control at `g_hot` and `g_hot + 64`. Its order relative to the target is randomized per repetition. The six geometries and two operation modes are shuffled independently for each of seven repetitions. Every sample prints raw Count start, end, delta, mode, addresses, VI control, status, and digest. The verifier computes target-minus-null Count ticks per repetition, preserving both raw windows. It reports no MB/s or nanoseconds from the row windows.

The heap is capped below `0x80000`; row targets begin at or above that limit, and the runtime checks stack placement in the top 128 KiB. Readback snapshots include PI DOM1 and static readable RI configuration. The ROM reads these fields but writes none. Changed static RI or PI boot-to-end values reject a capture; dynamic RI current-load and write-only RI WERROR are reported but not compared. VI is off for all pair windows.

A standalone final calibration case calls libdragon `display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_DISABLED)`, counts 120 `VI_V_CURRENT` rollovers with CP0 Count, records the VI control/sync/current values and region, then closes display and blanks VI. It can estimate Count ticks per nominal NTSC/PAL VI field and cross-check the nominal Count clock. VI is not an SI-traceable independent frequency source: its timing shares the console oscillator, and the nominal region cadence may not equal the realized field rate. The case cannot establish an absolute calibrated second, RDRAM timing, or row cost. The ROM has not been run on hardware, so the standard VI calibration’s behavior remains unverified on the target console.

## Verification and launch sequence evidence

`verify_capture.py` requires the case-list hash bound to the build receipt, exact build ID, schema, all seven randomized orders, each adjacent null/target pair and expected role order, raw Count arithmetic, data digests, calibration, output CRC, and matching static boot/end RI and PI fields. It labels verified offline output `UNBOUND`; physical classification requires a later owner-run capture and readback evidence.

The later dry-run recipe follows the RAS runner’s proven host ordering. `scripts/run_rdram_probe_physical.py` acquires the shared `sc64_session` lock and preflight, identifies/selects the device, uploads the ROM, creates/fsyncs the private raw-capture marker, and only then starts the byte listener. After `DONE` and `AUX_IDLE`, it stops the listener, reads back the uploaded ROM, checks size and SHA-256, then verifies. `benchmarks/n64/rdram_ras_probe/README.md` describes the same marker-before-listener rule. This assignment does not invoke that physical flow.

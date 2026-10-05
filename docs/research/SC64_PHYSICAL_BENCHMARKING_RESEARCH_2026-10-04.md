# SummerCart64 on Physical Nintendo 64: PI Streaming, Concurrency, and Trustworthy Benchmarking for Tensor64

Date: 2026-10-04

This document is the repository copy of the Deep Research investigation requested for Tensor64 physical-console calibration. Chat-only citation markers have been removed; durable primary-source links are retained below.

## Evidence labels

- **MEASURED**: obtained on physical N64 hardware, or the source explicitly says reference data came from physical hardware.
- **DOCUMENTED**: explicit behavior in SC64/libdragon/libcart/SDK/FPGA source or hardware documentation.
- **INFERRED**: derived from documented mechanisms but not directly measured on the target SC64/N64 pair.
- **SPECULATIVE**: plausible effect that still needs controlled physical measurement.

## Executive findings

**[DOCUMENTED] Ordinary Tensor64 ROM-space reads on SummerCart64 are normally SDRAM -> PI -> N64 RDRAM, not SD-card -> N64.** With the SC64 bootloader disabled, N64 ROM addresses in the normal cartridge ROM window map onto SC64's on-board 64 MiB SDRAM. SD matters when the image is initially loaded or when software explicitly asks SC64 to do SD I/O; it is not the per-DMA source for normal ROM reads.

Primary source:
- SC64 memory map: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/01_memory_map.md

**[DOCUMENTED] SC64 is architecturally fast enough behind PI that long ordinary ROM reads are expected to be PI-limited rather than SDRAM-throughput-limited.** SC64 fronts its ROM SDRAM with a 4-entry x 16-bit read FIFO. Its SDRAM controller is 100 MHz, 16-bit, CAS latency 2, burst length 1, with active-row retention. Row identity uses address bits corresponding to 2 KiB byte spans, so sequential reads within a row are cheap while row changes require precharge/activate behavior.

Primary sources:
- PI FIFO: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/fw/rtl/n64/n64_pi_fifo.sv
- SDRAM controller: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/fw/rtl/memory/memory_sdram.sv

**[DOCUMENTED] SC64 is intentionally used with more aggressive PI timing than conventional retail/default timings.** SC64's own test software configures both PI domains to:

```
PGS = 0x0F
LAT = 0x05
PWD = 0x0C
RLS = 0x02
```

libcart independently uses the same effective SC64 DOM1 configuration.

Primary sources:
- SC64 test code: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/sw/bootloader/src/test.c
- libcart SC64 init: https://github.com/devwizard64/libcart/blob/main/src/sc/scinit.c

**[DOCUMENTED] A conventional/default timing set used by real-hardware PI regression testing is `LAT=0x40, PWD=0x12, PGS=0x07, RLS=0x03`.** Nintendo's introductory documentation describes ordinary Game Pak PI transfer as averaging roughly 5 MB/s. That is platform guidance, not an SC64-specific measurement.

Primary sources:
- Physical PI test: https://github.com/rasky/n64_pi_dma_test/blob/master/pi_dma_test.c
- Nintendo introductory manual: https://ultra64.ca/files/documentation/online-manuals/man/kantan/step1/2-6.html

**[INFERRED FROM ARES TIMING MODEL]** With standard timings, a very long favorable ROM DMA models to roughly 5.0 MiB/s. With SC64's `05/0C/0F/02` tuple, the same model predicts roughly 7.25 MiB/s. These are planning numbers only, not physical SC64 measurements.

Primary source:
- Ares PI DMA model: https://github.com/ares-emulator/ares/blob/master/ares/n64/pi/dma.cpp

**[RESEARCH LIMITATION] No trustworthy published physical-console benchmark was found that directly establishes sustained SC64 ROM -> RDRAM throughput in MiB/s under controlled timing and correctness checks.** The practical working hypothesis is therefore approximately 5 MiB/s at conservative settings and plausibly around 7 MiB/s using SC64's documented aggressive tuple, pending CRC-checked hardware validation.

**[MEASURED, PHYSICAL N64; CART NOT ASSERTED TO BE SC64]** `rasky/n64_pi_dma_test` is the strongest public methodology source found for low-level PI behavior. Its golden files were captured on physical hardware. It sweeps transfer sizes and RDRAM alignments, repeats physical runs, records min/max timing, inspects post-transfer PI address/length registers, captures resulting RDRAM contents, and performs a follow-up DMA that deliberately reuses the post-transfer source/destination state.

Primary sources:
- Repository: https://github.com/rasky/n64_pi_dma_test
- README: https://github.com/rasky/n64_pi_dma_test/blob/master/README.md
- Test source: https://github.com/rasky/n64_pi_dma_test/blob/master/pi_dma_test.c

The most important measurement-model conclusion is:

> **[DOCUMENTED + INFERRED] PI DMA is asynchronous with respect to CPU execution. CPU wait time is not PI transfer time.**

Nintendo documents DMA as allowing the CPU to continue executing after transfer start. libdragon exposes an asynchronous DMA start followed by an independent wait primitive. Therefore any throughput calculated as `bytes / CPU-blocked-time` becomes invalid as soon as CPU or RSP work overlaps the transfer.

Primary sources:
- Nintendo DMA overview: https://ultra64.ca/files/documentation/online-manuals/man/kantan/step1/1-7.html
- libdragon DMA implementation: https://github.com/DragonMinded/libdragon/blob/trunk/src/dma.c

---

## 1. SC64 data path and the real throughput limits

For normal Tensor64 weight streaming:

```text
                SummerCart64
      +-----------------------------+
      | 64 MiB cart SDRAM           |
      | 100 MHz x 16, CAS 2         |
      | active-row controller       |
      +-------------+---------------+
                    |
                    | 16-bit memory requests
              +-----v--------+
              | SC64 PI FPGA |
              | 4 x 16 FIFO  |
              | addr decode  |
              +------+-------+
                     |
                     | N64 cartridge AD[15:0],
                     | ALEH/ALEL, /RD, /WR
              +------v-------+
              | N64 PI DMA   |
              +------+-------+
                     |
              +------v----------+
              | RCP / RDRAM     |
              +--+-----+-----+--+
                 |     |     |
       CPU cache | SP  | RDP / VI / AI / SI
          misses | DMA |
                 v     v
                  N64 RDRAM
                     ^
                     |
                CPU KSEG0/KSEG1

           RSP executes from IMEM/DMEM
       and can compute while PI is active.
```

Nintendo's architecture documentation describes RDRAM as shared by the CPU, RSP, RDP, and RCP I/O interfaces, with simultaneous activity possible.

Useful references:
- Hardware overview: https://ultra64.ca/files/documentation/online-manuals/man/kantan/step1/2-4.html
- Hardware glossary: https://ultra64.ca/files/documentation/online-manuals/man/n64man/misc/glossaryHardware.html
- Programming manual, I/O/RDRAM discussion: https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro09/09-02.html

### Limit-by-limit summary

| Factor | Evidence | Tensor64 consequence |
|---|---|---|
| N64 PI strobe timing | **DOCUMENTED** | Main steady-state limiter candidate. Pulse width/release costs repeat per halfword; latency/page effects amortize with longer transfers. |
| SC64 cart SDRAM | **DOCUMENTED** | Normal ROM is served from 64 MiB SDRAM, not SD. 100 MHz x16, CAS 2, BL1, active-row retention. |
| SC64 PI FIFO | **DOCUMENTED** | Four 16-bit entries. A new low-address phase flushes/restarts prefetched state; discontinuous reads lose locality. |
| SD card | **DOCUMENTED** | Not in the ordinary ROM-read data path. Relevant to image loading and explicit SD operations. |
| SD/USB -> cart SDRAM while PI uses SDRAM | **DOCUMENTED** | SC64's arbiter suppresses SD-DMA/USB-DMA/config SDRAM requests while PI SDRAM access is active. Do not assume SD staging can overlap PI draining of the same SDRAM. |
| DMA setup | **DOCUMENTED** | Each raw transfer waits for PI idle and programs DRAM address, cart address, and length. Fixed cost matters for small slabs. |
| Address changes | **DOCUMENTED + INFERRED** | New address phases restart SC64 FIFO state and reduce active-row reuse. |
| Alignment | **DOCUMENTED / MEASURED** | Nintendo specifies normal alignment constraints; libdragon contains real-hardware workarounds for misalignment and odd-length cases. |
| Transfer length | **MEASURED / DOCUMENTED** | Short/odd transfers exhibit hardware quirks; size is not always a simple linear cost. |
| CPU cache | **DOCUMENTED** | PI bypasses R4300 D-cache. Incoming DMA can leave stale lines; outgoing DMA can miss dirty CPU writes without ownership management. |
| CPU/RSP/RDP/VI/AI traffic | **DOCUMENTED + INFERRED** | These may overlap, but they share RDRAM. Cache-resident CPU and IMEM/DMEM-heavy RSP work should interfere less than RDRAM-heavy work. |

Primary SC64 source for arbiter:
- https://github.com/Polprzewodnikowy/SummerCart64/blob/main/fw/rtl/memory/memory_arbiter.sv

Primary SC64 PI source:
- https://github.com/Polprzewodnikowy/SummerCart64/blob/main/fw/rtl/n64/n64_pi.sv

### Expected physical throughput

| Case | Status | Expected / known result |
|---|---|---|
| Nintendo ordinary Game Pak | **DOCUMENTED platform guidance** | About 5 MB/s average |
| Standard `40/12/07/03` in Ares model | **INFERRED, emulator model** | ~5.0 MiB/s for long favorable DMA |
| SC64 `05/0C/0F/02` in Ares model | **INFERRED, emulator model** | ~7.25 MiB/s asymptotic |
| SC64 physical hardware, long sequential ROM DMA | **UNKNOWN / must measure** | No rigorous published value found |

A physical result near 5 MiB/s at standard timings would be unsurprising. A CRC-clean result near 7 MiB/s using SC64's own timing tuple is architecturally plausible. Neither should be hard-coded until measured.

The terminology in Tensor64 should remain strict:

- **PI service bandwidth** = bytes actually transferred / PI issue-to-hardware-completion interval
- **decoder effective weight rate** = useful model bytes consumed / total decoder-step wall time
- **CPU blocked time** = time the CPU is actually stalled waiting for PI
- **overlap** = explicit interval intersections

Never label `bytes / CPU_wait_time` as PI bandwidth.

---

## 2. PI BSD timing parameters

Nintendo's EPI/PI documentation defines latency, page size, release duration, pulse width, domain, and base address as device properties. These parameters directly affect PI access timing and must match the attached device.

Primary source:
- EPI manager chapter: https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro27/27-01.html

### Timing profiles worth testing first

| Configuration | LAT | PWD | PGS | RLS | Evidence |
|---|---:|---:|---:|---:|---|
| Conventional/default used by physical PI test | `0x40` | `0x12` | `0x07` | `0x03` | **DOCUMENTED** |
| SummerCart64 | `0x05` | `0x0C` | `0x0F` | `0x02` | **DOCUMENTED** in SC64 and libcart |
| libcart EverDrive path | `0x04` | `0x0C` | `0x07` | `0x03` | **DOCUMENTED** in libcart |

EverDrive source:
- https://github.com/devwizard64/libcart/blob/main/src/edx/edxinit.c

libcart overview:
- https://github.com/devwizard64/libcart/blob/main/README.md

### Page-size effects and SC64 mapping boundaries

**[DOCUMENTED]** SC64 documentation notes that PI reissues the cartridge address when configured page boundaries are crossed. SC64 supports large page settings, but its current device decode derives the internal target from upper address bits at transaction start. Transactions crossing into a different SC64 device region can therefore behave unexpectedly.

For ordinary model data placed wholly inside the normal ROM/SDRAM window, this is much less dangerous than crossing into SC64 register or buffer mappings, but Tensor64 should still keep model arenas cleanly inside the standard ROM window.

### Aggressive settings and silent corruption risk

The SC64 `05/0C/0F/02` tuple is not merely folklore: it is used by SC64's own tests and independently by libcart. That makes it the obvious first accelerated profile.

However:

**[SPECULATIVE BUT SAFETY-RELEVANT]** A tuple that works on one SC64/N64 pair should not automatically be assumed universal across all N64 motherboard revisions, connector conditions, or SC64 hardware revisions. PI ROM reads have no built-in high-level CRC/retry scheme. An overly aggressive timing profile can plausibly produce silent wrong data rather than a friendly error condition.

Therefore every timing experiment should:
1. checksum transferred payloads,
2. run large stress counts,
3. record N64 board/revision,
4. record SC64 hardware/firmware identifiers,
5. include temperature or long-run stability where practical.

SC64 PI history is worth reviewing for timing-margin context:
- https://github.com/Polprzewodnikowy/SummerCart64/commits/main/fw/rtl/n64/n64_pi.sv

---

## 3. Fine-grained and randomized ROM access

**[MEASURED]** libdragon's DMA layer carries real-hardware-driven workarounds for small and awkward PI accesses. It handles troublesome unaligned/odd cases with PIO prologues/epilogues and has comments documenting unreliable tiny access patterns.

Source:
- https://github.com/DragonMinded/libdragon/blob/trunk/src/dma.c

This implies a practical rule:

**[INFERRED] Tensor64 should use DMA slabs even for sparse/MoE work, not sequences of tiny PIO byte or halfword reads.**

For planning only, Ares's PI model suggests the bus itself becomes relatively efficient by roughly 128-256 B for favorable accesses, but real software setup, SC64 FIFO restart, cache ownership, and RDRAM interference will move the application crossover.

Reasonable initial physical sweep:
- 32 B
- 64 B
- 128 B
- 256 B
- 512 B
- 1 KiB
- 2 KiB
- 4 KiB
- 16 KiB
- 64 KiB
- large sequential

A conservative initial production granularity for sparse work would be around 1 KiB or larger until hardware data demonstrates that 256 or 512 B pays off.

### Nearby discontinuities and overfetch

Every additional DMA incurs:
- register programming,
- a new PI address phase,
- SC64 FIFO restart,
- potentially a different SDRAM row.

Therefore Tensor64 should directly compare:
- two small DMAs separated by a gap
- one larger DMA that overfetches the gap

The crossover is where overfetching the gap costs less than paying for the second transaction.

### Important physical boundaries to include in tests

- **2 KiB SC64 SDRAM row boundaries**: active-row identity is based on address bits corresponding to 2 KiB spans.
- **0x800-byte N64 RDRAM boundaries**: libdragon's hardware-specific odd-length handling treats the next 0x800 boundary specially.
- **16-byte CPU D-cache line boundaries**
- **8-byte normal PI RDRAM alignment**
- source alignment and cart halfword alignment

---

## 4. PI/RSP/CPU concurrency

**[DOCUMENTED]** PI DMA, CPU execution, and RSP execution can overlap logically. DMA is explicitly designed to proceed without CPU intermediation. RSP executes from IMEM/DMEM and has a separate SP DMA facility to RDRAM.

Expected behavior:

| Pair | Conclusion |
|---|---|
| PI + CPU arithmetic/cache-hit work | **DOCUMENTED + INFERRED**: useful overlap, likely ideal |
| PI + CPU RDRAM-heavy work | **DOCUMENTED + INFERRED**: can overlap logically but may contend |
| PI + RSP compute mostly in IMEM/DMEM | **DOCUMENTED + INFERRED**: strong overlap candidate |
| PI + SP DMA | **DOCUMENTED + INFERRED**: can be active together but both use RDRAM |
| PI + RDP/VI/AI | **DOCUMENTED + INFERRED**: possible, all share main memory |
| PI + D-cache invalidate | **INFERRED**: mostly cache-tag/local work for clean lines |
| PI + D-cache writeback | **INFERRED**: emits RDRAM traffic and can contend |

For calibration, Tensor64 should have both:
- a **quiet hardware mode** minimizing unrelated activity
- a **production pipeline mode** with real VI/RSP/CPU behavior

---

## 5. Cache coherency rules relevant to PI and SP DMA

Nintendo's memory/cache documentation is explicit: the R4300 uses a writeback D-cache; DMA bypasses it.

Primary source:
- https://ultra64.ca/files/documentation/online-manuals/man-v5-1/pro-man/pro03/03-06.htm

libdragon cache alias helpers:
- https://github.com/DragonMinded/libdragon/blob/trunk/include/n64sys.h

### Producer/consumer ownership rules

| Transfer | Truly required operation |
|---|---|
| CPU -> DMA device | Write back dirty CPU source lines before DMA reads RDRAM |
| PI ROM -> RDRAM, CPU later reads through KSEG0 | Ensure destination cache lines cannot remain stale/dirty; invalidate appropriately before CPU consumption |
| RDRAM -> RSP DMEM | Write back CPU-dirty source data before SP DMA reads it |
| RSP DMEM -> RDRAM, then CPU KSEG0 reads | Invalidate CPU destination lines before consumption |
| DMA-loaded executable code | Handle I-cache coherency too |

### What not to cargo-cult

If PI fully overwrites aligned cache lines that belong exclusively to the DMA buffer, writing back the old contents first is unnecessary; those old bytes are intentionally being discarded.

If the DMA touches only part of a cache line that also contains unrelated dirty CPU data, blindly invalidating can destroy unrelated bytes. The clean answer is to avoid shared partial lines.

**Recommendation:** production Tensor64 streaming buffers should be 16-byte aligned and have sizes that are multiples of 16 bytes. That satisfies cache-line ownership granularity and exceeds ordinary PI destination alignment requirements.

### Cached vs uncached aliases

KSEG1 uncached access avoids filling D-cache, but old KSEG0 cache lines for the same physical memory do not become coherent automatically. Alias discipline still matters.

---

## 6. Timestamping on physical N64

**[DOCUMENTED] CP0 Count is the right CPU-side timebase.** libdragon reads CP0 Count directly. On a normal N64, libdragon defines CPU frequency as 93.75 MHz and timer tick frequency as half of that:

```
TICKS_PER_SECOND = 46.875 MHz
tick ~= 21.333 ns
32-bit wrap ~= 91.6 s
```

Use modular subtraction for short intervals.

Source:
- https://github.com/DragonMinded/libdragon/blob/trunk/include/n64sys.h

### PI issue timestamping

For ROM -> RDRAM, writing `PI_WR_LEN` launches the DMA.

Recommended sequence:

```c
t_issue_pre = COUNT;
PI_WR_LEN = len_minus_one;
t_issue_post = COUNT;
...
t_done_obs = COUNT;   // first observed PI DMA/IO busy clear
```

The true software-visible issue lies between the two issue timestamps.

Report a bracket:

```
T_PI_min = t_done_obs - t_issue_post
T_PI_max = t_done_obs - t_issue_pre

BW_PI_low  = bytes / T_PI_max
BW_PI_high = bytes / T_PI_min
```

The remaining completion bias is that polling notices completion after the true busy-clear transition.

PI status documentation:
- https://ultra64.ca/files/documentation/online-manuals/man/n64man/os/osPiGetStatus.html

### Polling versus interrupts

- **Polling** is best for isolated PI service calibration: minimal completion-observation latency, but consumes CPU and prevents useful overlap.
- **Interrupts** are better for production-pipeline behavior: CPU can do useful work, but the ISR timestamp includes interrupt delivery/masking/handler-entry latency.

Keep both and name them differently.

---

## 7. Correct asynchronous interval accounting

Tensor64 should store an interval/event trace, not a bag of additive timers.

Example:

```text
STEP:       [S0 ---------------------------------------------- S1]

PI A:             [P0 ---------------- P1]
CPU useful A:        [C0 -------- C1]
RSP:                    [R0 --------------------- R1]
RSP DMA:                    [D0 ----- D1]
CPU wait:                                      [W0 -- W1]
PI B:                                         [Q0 -------- Q1]
CPU epilogue:                                      [E0 - E1]
```

Useful definitions:

```
T_step      = S1 - S0

T_PI_j      = Pdone_j - Pissue_j
T_CPU_wait  = length(union(all CPU-wait intervals))
T_PI_active = length(union(all PI intervals))
T_RSP       = length(union(all RSP-execution intervals))
T_SP_DMA    = length(union(all SP-DMA intervals))

T_CPU_and_PI     = length(CPU-useful intersect PI-active)
T_RSP_and_PI     = length(RSP-active intersect PI-active)
T_CPU_RSP_PI     = length(CPU-useful intersect RSP-active intersect PI-active)
```

If additive accounting is desired, partition the timeline into mutually exclusive states:
- CPU only
- PI only
- RSP only
- CPU+PI
- CPU+RSP
- PI+RSP
- CPU+PI+RSP
- idle/wait as needed

Those partitions sum exactly to wall time.

### Metrics Tensor64 should report

```
PI service bandwidth
    = total DMA bytes / total PI issue->completion time

Single-DMA bandwidth
    = DMA bytes / that DMA's issue->completion time

Decoder effective weight rate
    = useful unique model bytes / decoder-step wall time

CPU blocked fraction
    = CPU wait union / decoder-step wall time

PI utilization
    = PI-active union / decoder-step wall time

PI overlap efficiency
    = useful CPU-or-RSP time intersecting PI / PI-active time
```

Never report `bytes / CPU_wait_time` as a transfer rate.

---

## 8. SC64-specific debugging and telemetry

SC64 provides unusually useful mechanisms.

### USB protocol

**[DOCUMENTED]** The host can communicate with SC64 over packetized USB. Commands include memory read/write, USB data-to-N64, AUX, SD operations, debug retrieval, and diagnostics.

Primary source:
- https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/03_usb_interface.md

### Host-visible memory

SC64 host tooling can access cart-side memory including the 64 MiB SDRAM and on-chip data buffer regions.

A good telemetry architecture is:
1. benchmark entirely on N64 with no live logging,
2. write compact results to a reserved SC64 cart-SDRAM region after each batch,
3. retrieve the batch from the host over USB afterward.

### Arbiter caveat

SC64's memory arbiter gives N64 PI SDRAM activity priority and suppresses SD-DMA, USB-DMA, and config-side SDRAM traffic while PI is active. This is good for deterministic PI access, but means host-side live memory scraping is not free.

### AUX mailbox

**[DOCUMENTED]** SC64 exposes a tiny bidirectional AUX mailbox suitable for:
- begin-run
- run-done
- seed/experiment ID
- crash code
- host barrier

It is not appropriate for per-DMA trace streaming because it lacks full flow-control semantics and any per-transfer PI traffic would perturb the workload.

### Logging perturbation

libdragon USB logging and IS-Viewer-style output can use PI/cart resources. Nintendo's low-level PI docs also warn against unsynchronized mixing of raw PI access with debugging/logging/profiling services that use PI.

Relevant source:
- libdragon debug implementation: https://github.com/DragonMinded/libdragon/blob/trunk/src/debug.c

Benchmark policy:
- no `printf`
- no USB logging
- no IS-Viewer writes
- no SD writes
- no host memory scraping
inside timed windows.

Buffer first; export after the run.

---

## 9. Cartridge-side timing counters in SC64 FPGA

**[DOCUMENTED]** Current SC64 RTL already tracks useful PI debug state including last address, direction, transaction count, and FIFO-related diagnostic flags.

Primary sources:
- PI RTL: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/fw/rtl/n64/n64_pi.sv
- MCU/top debug registers: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/fw/rtl/mcu/mcu_top.sv
- USB debug command: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/03_usb_interface.md

**[DOCUMENTED]** No exposed free-running PI timestamp counter was found in the current source reviewed.

**[INFERRED]** Adding one would be very high value and relatively contained. The FPGA already detects:
- ALEH/ALEL address events
- read/write strobes
- PI transaction activity
- FIFO empty/full conditions
- SDRAM request/ack events

A useful FPGA instrumentation block would add a 64-bit free-running counter in the existing 100 MHz clock domain and latch:

```
counter_at_ALEH
counter_at_ALEL
counter_at_first_RD
counter_at_last_RD
counter_at_transaction_end
halfwords_seen
fifo_underflow_count
minimum_fifo_occupancy
sdram_request_count
sdram_ack_count
```

At 100 MHz, counter granularity is 10 ns. The external PI pins are synchronized internally, so these would be FPGA-domain event times rather than analog pin-edge timestamps, but still extremely useful.

### Cross-calibrating N64 and FPGA clocks

A marker transaction can establish an affine mapping:

```text
CPU:
    c0 = CP0_Count
    write known SC64 marker register
    c1 = CP0_Count

FPGA:
    latch fpga_count when marker write is observed
```

Repeat before and after a benchmark to map CPU Count and FPGA time without requiring phase-lock.

This can separate:
- external cartridge-bus active time
- N64 PI/RDRAM tail time until `DMA_BUSY` clears

That is especially useful for calibrating emulator PI models.

---

## 10. Existing hardware tests Tensor64 should reuse

### rasky/n64_pi_dma_test

This is the highest-value methodology source found.

Repository:
- https://github.com/rasky/n64_pi_dma_test

What to reuse:
- destination alignment sweep
- transfer-size sweep
- repeated physical runs
- min/max CP0 timing
- post-DMA PI register capture
- resulting memory capture
- deliberate follow-up DMA using post-transfer address state
- physical golden data for emulator comparison

The source sweeps destination offsets over a 128-byte range in two-byte steps and sizes from 1 to 383 bytes. Physical-golden generation repeats cases multiple times.

### SC64 test suite

- https://github.com/Polprzewodnikowy/SummerCart64/blob/main/sw/bootloader/src/test.c

Useful for:
- validated aggressive PI timing tuple
- randomized read/write correctness stress
- SC64 hardware diagnostics

### libdragon DMA

- https://github.com/DragonMinded/libdragon/blob/trunk/src/dma.c

Useful for:
- known real-hardware PI alignment/length workarounds
- async DMA start/wait behavior
- understanding which convenience APIs hide PIO fixups

For raw characterization, Tensor64 should bypass convenience fixups and program PI directly where safe.

### Ares PI model

- https://github.com/ares-emulator/ares/blob/master/ares/n64/pi/dma.cpp

Useful as a prediction model only. Physical hardware remains authoritative.

---

## 11. Comparison with EverDrive-64 and 64drive

libcart supports:
- 64drive
- EverDrive-64 V1/V2/V2.5/V3/X5/X7
- ED64Plus/Super64
- SummerCart64

Source:
- https://github.com/devwizard64/libcart/blob/main/README.md

libcart's EverDrive path uses an aggressive timing profile distinct from SC64:
- https://github.com/devwizard64/libcart/blob/main/src/edx/edxinit.c

64drive manufacturer page:
- https://64drive.retroactive.be/features.php

Important distinction: advertised 20+ MB/s USB or 20+ MB/s SD performance on a flash cart does **not** imply 20+ MB/s N64 ROM -> RDRAM PI throughput.

**[INFERRED]** Tensor64 should eventually abstract cartridge performance characteristics rather than cartridge identity alone.

A useful profile shape:

```c
struct cart_perf_profile {
    uint8_t lat;
    uint8_t pwd;
    uint8_t pgs;
    uint8_t rls;

    uint32_t rom_base;
    uint32_t rom_size;

    uint32_t min_safe_dma_alignment;
    uint32_t preferred_slab_size;

    uint32_t seq_bytes_per_sec;
    uint32_t dma_fixed_cost_ticks;

    random_perf_point random_curve[];

    bool host_debug;
    bool writable_rom;
    bool sd_can_stage_to_cart_ram;
    bool cart_ram_stage_can_overlap_pi;
};
```

For SC64 today, the last flag should be considered false for SD/USB staging into the same SDRAM while PI SDRAM activity is asserted.

No rigorous same-harness physical comparison was found for SC64 vs EverDrive X7 vs 64drive, so absolute cart ranking should be treated as unknown until measured.

---

## 12. Concrete Tensor64 physical benchmark suite

Tensor64 should have two harness modes:

### CALIBRATION_QUIET

Goal: measure hardware capability.

Characteristics:
- no debug output inside runs
- no SD writes
- no USB trace streaming
- no audio/RDP workload
- minimal VI activity if practical
- polling-based PI completion
- direct raw PI programming

### PRODUCTION_PIPELINE

Goal: measure real decoder behavior.

Characteristics:
- real Tensor64 scheduler
- real VI configuration
- real interrupt strategy
- real RSP kernels
- real CPU epilogues
- real slab sequence
- real buffering and overlap

Do not substitute one for the other.

### Metadata to record for every physical result

```
console / board revision
Expansion Pak presence
SC64 hardware revision if available
SC64 firmware version
PI LAT/PWD/PGS/RLS
test ROM git hash
test ID
source address
destination address/alignment
requested byte count
actual DMA byte count
seed
CP0 Count frequency assumption
warmup count
sample count
checksum result
```

Where practical, record SC64 diagnostic temperature/voltage before and after long stress batches.

### Benchmark matrix

#### A. Large sequential ROM -> RDRAM DMA

- 1 MiB
- 4 MiB
- largest convenient contiguous region
- 16-byte-aligned source/destination
- standard timing profile
- SC64 aggressive timing profile

Timestamp:
- issue_pre
- issue_post
- first observed completion

Correctness:
- CRC/hash after completion

Metric:
- bytes / issue->completion only

#### B. Transfer-size sweep

Powers of two from 2 B through at least 1 MiB, plus values around known boundaries:

```
6, 14, 30, 62,
126, 127, 128, 129,
254, 255, 256, 257,
510, 511, 512, 513,
1022, 1023, 1024, 1025,
2046, 2047, 2048, 2049
```

Record:
- PI service interval
- CPU setup interval
- post-PI registers
- CRC

#### C. Alignment sweep

Use raw PI, not libdragon fixups.

- destination offsets 0..126 by 2
- selected source offsets where safe
- sizes around 16, 32, 64, 127, 128, 129, 256

Record:
- resulting buffer
- post-PI state
- service time
- checksum

#### D. Seeded randomized-address sweep

Slab sizes:
- 32 B
- 64 B
- 128 B
- 256 B
- 512 B
- 1 KiB
- 4 KiB
- 16 KiB

Address distributions:
- uniform across ROM
- same 2 KiB SDRAM row
- nearby window
- forced row hopping
- decoder-derived distribution

Use at least 10 fixed seeds and at least 1,000 addresses/seed for small slabs.

#### E. Nearby-discontinuous vs overfetch crossover

Two useful regions separated by gaps:
- 0
- 8
- 16
- 32
- 64
- 128
- 256
- 512 B
- 1 KiB
- 2 KiB

Compare:
- two separate DMAs
- one DMA that includes the gap

Metric:
- critical completion time until all requested bytes are ready

#### F. Decoder-like real slab sequence

Generate an actual Falcon-H1-Tiny-90M address/size trace from Tensor64.

Replay twice:
1. I/O only
2. I/O with real CPU/RSP compute

Record:
- per-DMA service
- total PI bytes
- useful model bytes
- step wall time
- address-distance histogram
- checksum

#### G. PI-only

Quiet system, one outstanding transfer at a time.

Purpose:
- physical baseline

#### H. PI + CPU overlap

Variant A:
- cache-resident arithmetic

Variant B:
- deliberately RDRAM-heavy CPU kernel

Hold PI traffic identical.

Measure:
- PI service
- CPU useful work
- interval intersection
- slowdown relative to PI-only

#### I. PI + RSP overlap

Variant A:
- RSP compute mostly inside IMEM/DMEM

Variant B:
- SP-DMA-heavy microcode

Measure:
- PI issue/done
- RSP launch/done
- every SP DMA issue/done

#### J. PI + RSP + CPU triple pipeline

Triple-buffer pattern:

```
PI fills N+1
RSP consumes N
CPU handles N-1 epilogue
```

Measure full interval trace and exclusive overlap partition.

This is the benchmark most predictive of decoder throughput.

#### K. Cache alias/coherency tests

Deliberately create:
- clean cached sentinel lines
- dirty cached sentinel lines
- KSEG0 reads
- KSEG1 reads
- full-line DMA overwrite
- partial-line DMA overwrite
- CPU -> SP DMA
- SP DMA -> CPU
- PI -> CPU
- optional DMA-loaded code / I-cache case

Goal:
- prove the minimum required ownership transitions

#### L. PI timing sweep

Start with exactly:
1. `40/12/07/03`
2. SC64 documented `05/0C/0F/02`

Then vary one parameter at a time around the SC64 tuple.

Requirements:
- thousands of CRC-verified runs per setting
- varied sizes
- varied source addresses
- varied alignments
- long stress run
- SC64 FIFO debug flags if available

Do not pick the fastest tuple from a single successful copy.

#### M. Telemetry perturbation

Repeat PI baseline with:
- no telemetry
- buffered post-run logging
- AUX per batch
- AUX per DMA
- USB debug logging per DMA
- SD logging

This quantifies how much the observability path changes the workload.

#### N. Optional SD-staging test

Explicitly test:
- SD -> cart SDRAM
- then cart SDRAM -> N64 RDRAM
- large phased transfer
- interleaved chunking

Purpose:
- verify practical impact of SC64's arbiter on future out-of-core designs

---

## 13. Repetition and statistics

Suggested initial repetitions:

| Test scale | Repetitions |
|---|---:|
| <= 4 KiB DMA | 2,000 samples / point after warmup |
| 8-64 KiB | 500 samples |
| > 64 KiB | 100 samples |
| Random-address tests | >= 10,000 total slabs per size across fixed seeds |
| Full decoder-like step | >= 100 complete steps after warmup |

Report:
- min
- median
- mean
- p90
- p95
- p99
- max
- MAD or standard deviation

Retain raw sample streams on the host.

The minimum is useful as a proxy for an uncontended floor. Median is the best steady-state summary. p99/max expose VI/RSP/interrupt/RDRAM or firmware jitter that averages hide.

Rotate configuration order rather than running every slow configuration first and every fast configuration last.

---

## 14. Suggested timestamp record format

```c
typedef struct {
    uint32_t step_id;
    uint32_t dma_id;

    uint32_t src_phys;
    uint32_t dst_phys;
    uint32_t bytes;

    uint32_t pi_issue_pre;
    uint32_t pi_issue_post;
    uint32_t pi_done_observed;

    uint32_t cpu_wait_begin;
    uint32_t cpu_wait_end;

    uint32_t cpu_work_begin;
    uint32_t cpu_work_end;

    uint32_t rsp_begin;
    uint32_t rsp_done_observed;

    uint32_t sp_dma_begin;
    uint32_t sp_dma_done_observed;

    uint32_t flags;
} tensor64_hw_event_t;
```

Per step:

```c
typedef struct {
    uint32_t step_begin;
    uint32_t step_end;

    uint32_t cache_prep_begin;
    uint32_t cache_prep_end;

    uint32_t cpu_epilogue_begin;
    uint32_t cpu_epilogue_end;

    uint32_t bytes_requested;
    uint32_t bytes_dma;
    uint32_t bytes_unique;
    uint32_t crc;
} tensor64_step_event_t;
```

For isolated DMA calibration, keep timestamps in registers until the event ends, then store the result. Avoid uncached trace writes during the PI interval because they create another RDRAM client.

For long back-to-back throughput tests where even per-DMA record stores would perturb the result, use batch-start/batch-end timestamps and run a separate instrumented mode for per-transfer distribution.

---

## 15. Derived metrics

```
pi_service_ticks_min
    = pi_done_observed - pi_issue_post

pi_service_ticks_max
    = pi_done_observed - pi_issue_pre

pi_service_bandwidth_low
    = bytes_dma / ticks_to_seconds(pi_service_ticks_max)

pi_service_bandwidth_high
    = bytes_dma / ticks_to_seconds(pi_service_ticks_min)

cpu_blocked_ticks
    = sum(length(union(CPU wait intervals)))

cpu_useful_ticks
    = sum(length(union(CPU useful intervals)))

cpu_useful_overlapped_with_pi
    = length(CPU useful intersect PI active)

rsp_ticks
    = length(union(RSP execution intervals))

sp_dma_ticks
    = length(union(SP DMA intervals))

step_ticks
    = step_end - step_begin

decoder_effective_weight_rate
    = bytes_unique / step_seconds

pi_utilization
    = length(union(PI active intervals)) / step_ticks

overfetch_ratio
    = bytes_dma / bytes_model_needed
```

The distinction between `bytes_requested`, `bytes_dma`, and `bytes_unique` becomes critical for sparse/overfetch strategies.

Example interpretation:

```text
step wall time     18.42 ms
useful model bytes 102,400 B
PI bus bytes       114,688 B
PI active union      9.31 ms
CPU blocked          1.18 ms
CPU useful & PI      6.72 ms
RSP & PI             7.95 ms
triple overlap       5.84 ms
overfetch            1.12x
```

It is perfectly consistent for PI to be active for 9 ms while the CPU blocks only 1 ms; the remaining PI time was hidden by useful work.

---

## 16. Prioritized Tensor64 changes and experiments

| Priority | Change / experiment | Information gain | Effort | Reason |
|---:|---|---|---|---|
| 1 | Replace any bytes/wait reporting with issue_pre, issue_post, completion, wait intervals, and step begin/end | Very high | Low | Fixes measurement model before optimization |
| 2 | Physical A/B long aligned DMA at `40/12/07/03` vs SC64 `05/0C/0F/02`, CRC every run | Very high | Low | Tests whether substantial PI bandwidth is currently left unused |
| 3 | Implement raw long-DMA, size, and alignment sweeps | Very high | Low-medium | Establishes physical service curve |
| 4 | Reuse `rasky/n64_pi_dma_test` post-state methodology | High | Low | Avoids rediscovering PI edge behavior |
| 5 | Make production stream buffers 16-byte aligned/multiple-of-16 and use explicit ownership transitions | High | Low | Removes coherency ambiguity and cache noise |
| 6 | Add deterministic random/nearby/slab benchmark using future MoE access patterns | Very high | Medium | Determines sparse-access crossover |
| 7 | Add interval union/intersection reporting for CPU, PI, RSP, SP DMA | Very high | Medium | Measures useful concurrency without double-counting |
| 8 | Replay real Falcon-H1-Tiny-90M slab trace, first I/O-only then with compute | Very high | Medium | Connects synthetic PI measurements to decoder critical path |
| 9 | Add SC64 FPGA free-running PI timing/FIFO telemetry | High | Medium-high | Separates cartridge bus time from N64 PI/RDRAM completion |
| 10 | Repeat aggressive timing across multiple N64 revisions / another SC64 | High reliability value | Hardware/logistics | Establishes portability margin |
| 11 | Quantify logging/USB/AUX/SD perturbation and keep high-volume telemetry outside timed windows | Medium-high | Low | Makes results reproducible |
| 12 | Run same harness on EverDrive-64 X7 / 64drive and create cart performance profiles | Medium now, high for portability | Low software / hardware-dependent | Enables runtime cart abstraction |

---

## 17. Immediate production policy recommendation

1. Stream model weights from ordinary SC64 ROM space, which is backed by cart SDRAM.
2. Use two or three 16-byte-aligned N64 RDRAM streaming buffers.
3. Transfer ownership cleanly between CPU and PI rather than blanket-flushing caches.
4. Issue raw asynchronous PI DMA.
5. While PI fills N+1, perform CPU/RSP work on older buffers.
6. Block only when a consumer reaches a buffer whose PI DMA has not completed.
7. Compare exactly two timing profiles first: conventional `40/12/07/03` and SC64's documented `05/0C/0F/02`.
8. Require zero checksum failures across long randomized stress before treating aggressive timing as production-safe.
9. For dense Falcon-H1-Tiny-90M, optimize overlap before chasing ultra-small slabs.
10. For future MoE/sparse work, let physical randomized-slab measurements determine minimum efficient transfer size.

The north-star measurement model should stay simple:

> **PI throughput = bytes transferred / PI issue-to-hardware-completion interval.**
> **Decoder performance = total decoder critical-path wall time.**
> **Overlap = interval intersections.**
> **CPU blocked time = CPU blocked time.**

---

## Primary-source index

### SummerCart64

- Repository: https://github.com/Polprzewodnikowy/SummerCart64
- Memory map: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/01_memory_map.md
- USB interface: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/03_usb_interface.md
- PI RTL: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/fw/rtl/n64/n64_pi.sv
- PI FIFO: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/fw/rtl/n64/n64_pi_fifo.sv
- SDRAM controller: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/fw/rtl/memory/memory_sdram.sv
- SDRAM arbiter: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/fw/rtl/memory/memory_arbiter.sv
- MCU/top debug registers: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/fw/rtl/mcu/mcu_top.sv
- SC64 test code: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/sw/bootloader/src/test.c
- PI source history: https://github.com/Polprzewodnikowy/SummerCart64/commits/main/fw/rtl/n64/n64_pi.sv

### libdragon / libcart

- libdragon DMA: https://github.com/DragonMinded/libdragon/blob/trunk/src/dma.c
- libdragon debug: https://github.com/DragonMinded/libdragon/blob/trunk/src/debug.c
- libdragon N64 system/cache/ticks: https://github.com/DragonMinded/libdragon/blob/trunk/include/n64sys.h
- libcart: https://github.com/devwizard64/libcart
- libcart SC64 init: https://github.com/devwizard64/libcart/blob/main/src/sc/scinit.c
- libcart EverDrive init: https://github.com/devwizard64/libcart/blob/main/src/edx/edxinit.c

### N64 physical PI tests

- rasky/n64_pi_dma_test: https://github.com/rasky/n64_pi_dma_test
- README: https://github.com/rasky/n64_pi_dma_test/blob/master/README.md
- Test source: https://github.com/rasky/n64_pi_dma_test/blob/master/pi_dma_test.c

### Nintendo / Ultra64 documentation

- Game Pak transfer overview: https://ultra64.ca/files/documentation/online-manuals/man/kantan/step1/2-6.html
- DMA overview: https://ultra64.ca/files/documentation/online-manuals/man/kantan/step1/1-7.html
- Hardware configuration: https://ultra64.ca/files/documentation/online-manuals/man/kantan/step1/2-4.html
- Cache/DMA architecture: https://ultra64.ca/files/documentation/online-manuals/man-v5-1/pro-man/pro03/03-06.htm
- Raw PI DMA: https://ultra64.ca/files/documentation/online-manuals/functions_reference_manual_2.0i/os/osPiRawStartDma.html
- PI status: https://ultra64.ca/files/documentation/online-manuals/man/n64man/os/osPiGetStatus.html
- EPI manager: https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro27/27-01.html
- Hardware glossary: https://ultra64.ca/files/documentation/online-manuals/man/n64man/misc/glossaryHardware.html
- RCP/RDRAM chapter: https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro09/09-02.html

### Emulator / other cartridge references

- Ares PI DMA model: https://github.com/ares-emulator/ares/blob/master/ares/n64/pi/dma.cpp
- 64drive hardware/features: https://64drive.retroactive.be/features.php

## Research limitations

- No rigorous published physical SC64 ROM -> RDRAM sustained-throughput figure was found.
- No rigorous same-harness public SC64 vs EverDrive X7 vs 64drive physical benchmark matrix was found.
- Ares-derived bandwidth values are emulator-model predictions, not hardware measurements.
- SC64 aggressive timing portability across every N64 motherboard revision remains to be validated physically.
- Cartridge-side PI counters would materially improve calibration but are not currently exposed as a free-running timestamp facility in the reviewed SC64 RTL.

# SC64 PI/SD observability design

T-37 / T64-T10A. **Source study and proposed instrumentation only.** No RTL was
changed, simulated, synthesized, or installed. No cartridge/device commands were
issued. The corpus was read only. All quantities below are proposals or paper
estimates unless explicitly labelled **source-derived**.

## Revision and citation convention

Corpus checkout: `f4eeadbfd629` in `/Volumes/NVM/n64-research`. The issue calls this
the main snapshot; it is the **corpus Git revision**, not the upstream SC64
revision. Corpus record `sc64-repo-a1e7996` in `n64-reference/SOURCES.json` and
`flashcarts/sc64/snapshots/source-a1e7996d2cbece686820a5c785029c68514f17b0.json`
identify upstream SummerCart64 **`a1e7996d2cbe`**. The tracked `source/fw` and
`source/sw` files had no diff against corpus HEAD during this study.

All SC64 file:line citations below refer to that upstream revision and are
relative to `/Volumes/NVM/n64-research/n64-reference/flashcarts/sc64/source/`.
The preserved member checksums are adjacent to the snapshot JSON. Upstream
reference: [SummerCart64 a1e7996](https://github.com/Polprzewodnikowy/SummerCart64/tree/a1e7996d2cbe).
No web lookup was used. A source revision does not identify the gateware on a
physical cart.

## Arbitration paths — source-derived

```text
N64 PI -> read/write FIFOs -> n64_mem_bus ----+
MCU SPI -> register engine -> cfg_mem_bus ---+-> independent SDRAM/flash/BRAM
USB FT1248 -> USB FIFO junction -> USB DMA --+   selectors -> controllers -> ack
SD DAT -> dedicated RX/TX FIFOs -> SD DMA ---+

PI cfg registers -> n64_reg_bus -> n64_cfg       (bypasses memory arbiter)
MCU register reads -> mcu_top register mux        (bypasses memory arbiter)
```

The wiring above is source-derived from `fw/rtl/top.sv:95–119,124–148,153–208,213–267`;
PI memory and register dispatch are `fw/rtl/n64/n64_pi.sv:450–483,486–507`.

| Path | Selection, ownership and contention, all source-derived |
| --- | --- |
| SDRAM | Address bit 26 clear. N64 > cfg > USB DMA > SD DMA. Non-N64 requests are masked by `pi_sdram_active`. Owner/address/data latch only when downstream request is low; request remains asserted until ack. **An already accepted lower-priority transaction is not preempted.** `fw/rtl/memory/memory_arbiter.sv:39–42,54–99`. |
| Flash | Address bits 26:24 = 100, same priority and retained ownership; non-N64 requests masked by `pi_flash_active`, independently of SDRAM gating. `fw/rtl/memory/memory_arbiter.sv:44–47,101–146`. |
| BRAM | Address bits 26:24 >= 101, same priority/ownership, **no PI-active mask**. Concurrent SD-to-BRAM and PI-to-SDRAM have separate destination selectors. Same-target BRAM requests contend. `fw/rtl/memory/memory_arbiter.sv:49–52,148–193`. |
| Return path | Each destination ack routes by its latched owner; read data mux uses the current requester address decode. Count acks with downstream request/owner qualification, never stale owner bits alone. `fw/rtl/memory/memory_arbiter.sv:195–228`. |
| PI activity windows | `pi_sdram_active`/`pi_flash_active` clear at reset/end; mapping sets them at high-address decode, before every individual memory request. Normal ROM SDRAM mapping is fixed; bootloader/shadow/extended ROM select flash. BRAM buffer at N64 `0x1FFE_0000` maps to internal `0x0500_0000`. `fw/rtl/n64/n64_pi.sv:151–165,233–286`. Gating therefore lasts through request gaps inside the selected PI burst. |
| PI buffering | Separate read/write FIFOs, each **four 16-bit entries**, not a large DMA FIFO. Reads prefetch until full; writes have priority over prefetch at this requester. Empty read demand sets `read_fifo_wait`; another empty demand while waiting sets a second diagnostic flag. Output updates after data arrives. There is no cartridge WAIT output in this interface: call this internal starvation, not console-acknowledged wait-state insertion. `fw/rtl/n64/n64_pi_fifo.sv:16–38`; `fw/rtl/n64/n64_pi.sv:1–16,318–355,385–415,450–483`. |
| SDRAM service | Controller adds activation, row-change precharge, refresh and read-return delay. Row identity is address[25:11]; DMA can also change row state before PI begins. These effects can outlast overlap with a DMA-owned request. `fw/rtl/memory/memory_sdram.sv:65–85,115–118,149–199,229–275`. |
| Flash service | Erase is prioritized at controller idle, outside the arbiter's requester priority; program/erase status polling can hold service unavailable. Sequential flash reads retain controller state and terminate/restart on changed address/direction or erase. PI priority cannot bypass these states. `fw/rtl/memory/memory_flash.sv:241–255,381–406,446–483`. |
| BRAM internals | Shared memory-bus buffer is 4096 × 16 bits (8 KiB); ack uses delayed request detection. EEPROM and DD also have direct N64-side ports; same-address writes require collision tests (source ordering is not a silicon collision guarantee). `fw/rtl/memory/memory_bram.sv:11–24,39–62,75–106,120–134`. |
| DMA request generation | SD and USB have separate `memory_dma` instances. A DMA can be busy with **no pending memory request** because it waits for FIFO data/space. It may keep request high across successive acked words; a request rising edge is not a reliable transaction count. Byte masks handle odd endpoints. `fw/rtl/top.sv:168–208`; `fw/rtl/memory/memory_dma.sv:75–103,106–170,216–255,300–368,379–386`. |
| Shared FIFO route | USB cfg/MCU access and USB DMA share the USB FIFOs through a junction that ORs read/write strobes and selects cfg TX data first; it supplies no independent-consumer reservation. Concurrent consumers can consume the same item; this is not a fair arbiter. **SD and USB do not share one FIFO.** `fw/rtl/fifo/fifo_junction.sv:8–19`; `fw/rtl/top.sv:72–75,178–208`. |
| SD buffering/backpressure | SD RX/TX each instantiate `fifo_8kb`; despite the name, generated IP specifies **1024 × 8 bits = 1 KiB each**, not 8 KiB. Wrapper count increments/decrements per byte. RX clock-stop is asserted between blocks above a 512-byte threshold and released after draining; full during RX sets data error. Do not derive an 8-KiB/327-us overflow bound from the module name. `fw/rtl/sd/sd_dat.sv:38–73,257–292`; `fw/rtl/vendor/lcmxo2/fifo_8kb.sv:19–43`; `fw/rtl/vendor/lcmxo2/generated/fifo_8kb_lattice_generated.v:3`. |
| SD command/clock/CRC | Command engine has its own busy state and uses the same generated SD edge enables as DAT. Clock-stop freezes the divider that produces both enables, so data backpressure can also stop command progression. Command and CRC engines have no memory-bus port; CRC arithmetic consumes local registers, not a shared DMA FIFO. `fw/rtl/sd/sd_clk.sv:13–45`; `fw/rtl/sd/sd_cmd.sv:1–10,42–50,64–88`; `fw/rtl/sd/sd_crc_7.sv:1–24`; `fw/rtl/sd/sd_crc_16.sv:1–29`; wiring `fw/rtl/sd/sd_top.sv:17–52`. |
| MCU bus | One SPI command/address/data parser serializes register and memory-buffer operations. MCU memory copies use cfg priority through a 512 × 16-bit staging buffer. Register reads themselves bypass the memory arbiter; firmware work and USB FIFO traffic still share the MCU/SPI path. `fw/rtl/mcu/mcu_top.sv:72–98,112–180,214–235,260–318`; `fw/rtl/mcu/mcu_spi.sv:16–33,54–86`. |

**Implication (inference from the cited selectors/controllers):** SD/USB may occupy
the target when a new PI read becomes pending. N64 priority forbids a new
lower-priority selection over an eligible pending N64 request; it does not prove
zero PI latency impact, zero FIFO starvation, or absence of residual row effects.
Separate-target traffic has no direct destination-arbiter conflict, but software,
FIFO and controller effects still need scoped tests.

## Proposed measurement contract

All counters and control are in FPGA `clk`. Source-derived wiring gives PI,
arbiter, DMA, SD DAT and MCU logic this same clock (`fw/rtl/top.sv:85–109,124–126,153–215`;
`fw/rtl/sd/sd_top.sv:17–50`). The timing target is 100 MHz
(`fw/project/lcmxo2/sc64.lpf:217`; `fw/rtl/memory/memory_sdram.sv:17–32`).
Raw PI and MCU pins are synchronized before decoded events
(`fw/rtl/n64/n64_pi.sv:19–50,103–108`; `fw/rtl/mcu/mcu_spi.sv:16–33`).
No new asynchronous counter domain or multi-bit CDC is proposed. SD clock edges
are enables in `clk`, not a counter clock. Convert cycles using the recorded
build frequency; 100 MHz gives 10 ns/cycle, a calculation, not measured timing.

Define the following sampled predicates, without changing functional control:

- `raw[r,t]`: request and address decode **before** the PI-active masks.
- `owned[r,t]`: downstream request high and latched owner = r. Includes the
  completing ack cycle. `accept[r,t]`: idle downstream selector chooses r on
  this edge; `done[r,t]`: owned and downstream ack. Retain latched write/mask
  metadata until `done`, including when upstream immediately issues another word.
- `pi_busy`: `pi_sdram_active || pi_flash_active ||
  (pi_mode == PI_MODE_VALID && read_port == PORT_MEM)`; this explicitly includes
  the selected BRAM read phase. It is an observation definition, not N64 CPU PI
  status. `sd_read_busy`: `sd_dma_scb.busy && sd_dma_scb.direction` (FIFO to memory).
- `pi_read_pending`: N64 memory request with write low. Track first assertion
  through its matching ack/reset. Do not time a register read with this timer.
- `in_flight_overlap`: latch whether `sd_read_busy` was ever true during a PI
  read's lifetime. Used to qualify latency statistics for question 2.

| Proposed bank | Width / instances | Event definition and purpose |
| --- | --- | --- |
| `owned_cycles[r,t]` | 32 × 12 | Increment on owned for 4 requesters × 3 targets. This is **grant occupancy**, not useful words/cycle. |
| `ungranted_cycles[r,t]` | 32 × 12 | Increment on raw && !owned. Includes masked, losing-priority, idle-selection and post-ack bubble cycles; exclude owned service time. |
| `transactions[r,t]` | 32 × 12 | Increment once on done. Includes reads/writes; no rising-edge assumption. |
| `sd_read_bytes[t]`, `sd_read_bytes_pi[t]` | 32 × 6 | On completed SD write-to-memory transaction add popcount(latched wmask), 0–2 bytes. Second bank also requires pi_busy. Target split separates SDRAM from BRAM. |
| `pi_behind_dma[t,USB/SD]` | 32 × 6 | PI read pending for t, and t owned by that DMA. Includes its completing cycle. Detect residual service overlap without mislabelling it as a new grant. |
| `elapsed`, `pi_busy_cycles`, `sd_read_busy_cycles`, `overlap_cycles` | 32 × 4 | Clock, pi_busy, sd_read_busy, and their intersection, respectively. Supply denominators. |
| `sd_gated_sdram`, `sd_gated_flash` | 32 × 2 | Raw SD request to target && corresponding PI-active flag && !owned[SD,t]. Counts suppression even during PI request gaps. |
| `pi_read_age`, `pi_read_latency_max`, `pi_read_latency_hist[8]` | 16 + 16 + 32 × 8 | Request-to-ack cycles. On first sampled pending edge age=1; on completion report inclusive age, so same-edge completion=1. Max/hist update only for in_flight_overlap reads. Bins: 1–2, 3–4, 5–8, 9–16, 17–32, 33–64, 65–128, >=129. |
| `read_wait_cycles`, `read_empty_demands`, `read_repeat_demands`, `read_wait_age/max` | 32 × 3 + 16 × 2 | Sample existing read_fifo_wait && sd_read_busy; count empty read_op demands and repeated demands while waiting, also qualified by sd_read_busy. Age/max track contiguous qualified wait runs. Source taps: `fw/rtl/n64/n64_pi.sv:329–346`. |
| `write_wait_cycles`, `write_full_demands`, `write_repeat_demands`, `write_wait_age/max` | 32 × 3 + 16 × 2 | Same scheme for write_fifo_wait/full, with sd_read_busy qualification; distinguish PI write-side blockage from PI read starvation. Taps: `fw/rtl/n64/n64_pi.sv:396–413`. |
| `pi_sdram_refresh`, `pi_sdram_activate`, `pi_sdram_precharge` | 32 × 3 | PI SDRAM read pending and downstream owner=N64 and controller in S_REFRESH, S_ACTIVATING or S_PRECHARGE. Explain portions of service latency; do not claim exact causal DMA attribution. States: `fw/rtl/memory/memory_sdram.sv:120–129,229–275`. |
| `sd_rx_full_cycles`, `sd_rx_overflow_events`, `sd_clock_stop_cycles`, `sd_error_edges` | 32 × 4 | Full samples; exact RX-full error condition at `sd_dat.sv:273–279`; clock_stop samples; rising dat_error. Count while capture enabled, independent of PI. Separate full/overflow from CRC errors. |
| `sd_read_starts`, `sd_read_completes` | 32 × 2 | Start pulse with read direction; busy falling edge after read start, with no observed stop/error. Stopped/error operations set an incomplete flag instead of completion; retain direction until idle. Busy/end logic: `fw/rtl/memory/memory_dma.sv:16–23,379–386`. |

**Wrap policy (proposal).** All 32-bit accumulation counters wrap modulo 2^32;
one sticky overflow bit per accumulator records a carry, including +2 byte
increments. Any overflow invalidates an exact single-window result. At the
100-MHz target a continuously enabled cycle counter wraps after about 42.95 s;
use capture windows <=10 s and freeze before reading. Histogram bins also wrap
with sticky flags. Every 16-bit running age saturates at 65535, with sticky
clipping and a censored maximum; maxima saturate, never wrap. The last histogram
bin includes clipped values. At the target clock the age ceiling is 655.35 us;
increase widths in a later build if the intended workload needs longer exact
durations. Metadata sequence is 16-bit modulo; consumers compare equality across
a read rather than infer an unbounded sequence count.

Demand counts and latched FIFO flags cannot establish how long the N64 sampled
invalid/stale data. Existing output timing is independent of read_fifo_wait
(`fw/rtl/n64/n64_pi.sv:119–124,329–346`); future simulation must check read data
against the actual strobes, not report wait cycles as safe external stalls.

### Answers obtained from these counters

| Tensor64 question | Proposed answer and interpretation |
| --- | --- |
| Does SD/USB ever delay PI reads? | Nonzero pi_behind_dma identifies same-target pending-read overlap with an already owned DMA transaction. Pair with request latency and empty-demand counts. It is direct contention evidence, **not** a measured end-to-end delay increment. Compare matched DMA-off/on traces including initial row/refresh state to test causality and effects hidden by prefetch. |
| PI wait/stall duration during engram SD read? | Overlap-tagged request latency max/hist plus qualified FIFO-wait cycles/max/repeated demands. Report clipped maxima as lower bounds. A wait run begins/ends with the sampled predicate, so a run crossing the SD-busy boundary is intentionally truncated to overlap. |
| Effective SD DMA bandwidth while PI busy? | Per-target sd_read_bytes_pi × f_clk / pi_busy_cycles gives delivered memory bytes/s over all PI-busy time. Divide instead by overlap_cycles for bandwidth only while both engines are busy. Report both denominators and N/A for zero. Total sd_read_bytes / sd_read_busy_cycles gives the broader DMA-active rate. Split SDRAM/BRAM; include error/incomplete flags. |

These are memory-delivery rates and DMA windows. Command setup, MCU dispatch,
card token wait before DMA starts, filesystem latency and whole-engram latency
need an external request marker in a later implementation; no such measurement
is claimed here. For CRC/error runs, delivered bytes are not verified-good bytes.

## Proposed exposure paths and recommendation

Source-derived compatibility constraints:

- N64 `0x1FFF_0000` already selects cfg registers. Current decoder restricts
  offsets to the first 32 bytes and enumerates status/command/data/identifier/key/
  IRQ/AUX; it must not be treated as an empty register page.
  `fw/rtl/n64/n64_pi.sv:282–285`; `fw/rtl/n64/n64_cfg.sv:12–27,56–87,143–151,179–231`.
- MCU register addresses are 8-bit, with fixed sequential enum values and an
  existing debug-pair read side effect: DEBUG_0 latches DEBUG_1's backing data.
  `fw/rtl/mcu/mcu_top.sv:87–92,117–118,324–365,653–665`.
- Existing USB `?` response is exactly eight bytes; the deployer enforces that
  length. Appending telemetry to it breaks the client. `sw/controller/src/usb.c:560–566`;
  `sw/deployer/src/sc64/mod.rs:350–352`; `sw/deployer/src/sc64/types.rs:1247–1257`.
- Independent libcart baseline `preview-39d0d6096130` uses fixed SC64 base offsets
  for status/command/data/identifier/key. Locator relative to corpus
  `n64-reference/`: `frameworks/libdragon/source/preview-39d0d6096130/src/libcart/cart.c:1567–1586`.
  This separate software revision is not the SC64 upstream revision.

| Option (proposal) | Cost and risk |
| --- | --- |
| N64 cfg extension | Reserve a newly decoded subwindow, tentatively `0x1FFF_0020–003F`, with magic/version/control/index/data. This is unused **in this pinned decoder**, not a universal allocation. Preserve all existing offsets/unlock/IRQ semantics; old reads outside decoded space currently return zero. Indexed data allows the bank to grow without a huge mux of PI-address bits. Needs cfg decoder and guest utility; no MCU/host firmware change for guest-only retrieval. Polling creates PI traffic and interrupts the workload's PI sequence; arm/freeze at guest boundaries, read after capture. |
| MCU register extension + USB | Add explicit unused register addresses, tentatively 0x40–0x43 for ID/control/index/data; never insert enum members that renumber current registers. MCU reads use register mux, not cfg memory copies. Needs MCU firmware and a versioned USB command/client path to retrieve them; inspect the entire command namespace before assigning an opcode. Keep existing `?` unchanged. MCU/USB fetches during capture perturb the exact activity under study, so read after freeze. |
| Both | One shared bank and control arbiter, two adapters. Adds decode/mux and contention between readers; each owns its index register, while capture commands serialize centrally. Better correlation, larger compatibility and verification surface. |

**Recommendation (proposal):** start with N64 cfg exposure and a guest-controlled
freeze at workload boundaries. It provides the three requested answers without
requiring MCU/deployer protocol changes. Add MCU exposure to the *same frozen
bank* if later tests need USB retrieval independent of the N64. Neither path is
an existing telemetry API, and no register/opcode has been allocated by this note.

Proposed common semantics:

- ID/version/counter-count/frequency/profile are read-only. READ_DATA reads a
  selected stable 32-bit counter, with no pop, clear or auto-increment effects;
  N64 obtains high/low halfwords from the same frozen bank. MCU wire byte order
  remains its existing 32-bit little-byte-first format
  (`fw/rtl/mcu/mcu_top.sv:164–169,219–225`); guest word layout is specified separately.
- ARM_CLEAR clears counters/flags/timers and enables capture on one clk edge.
  FREEZE disables updates on one edge, retains counters, sets valid and advances
  sequence: this is the initial **snapshot** implementation. No live shadow bank.
  Freeze excludes events sampled on that edge; the first enabled edge after arm
  starts the interval. Reset > freeze > arm_clear > normal update. Reject/flag
  conflicting commands. Clearing while enabled starts a new epoch; pending PI
  transactions and wait runs crossing it are censored, not assigned false ages.
- Reader checks valid/sequence before and after the full bank. Concurrent arm or
  clear invalidates the read. Freeze with active PI/SD marks partial operation;
  arithmetic may still describe the interval, but latency/completion claims must
  exclude censored operations. Use an explicit clear command, never read-to-clear.
- Unimplemented extension returns ID=0; utilities stop there. Do not probe old
  command/key offsets as feature detection. Keep legacy libcart/deployer behavior
  covered by simulation vectors; extension compatibility is proposed, untested.

## Paper resource estimate — not synthesis or fit evidence

Target identity is source-derived: **LCMXO2-7000HC-6TG144C**, in
`fw/project/lcmxo2/sc64.ldf:2`. Counter storage below is exact proposal arithmetic;
FF/LUT mapping and routing remain estimates. No claim of spare device capacity.

| Proposed group | Live state bits |
| --- | ---: |
| 36 requester/target accumulators | 1152 |
| Six SD byte accumulators | 192 |
| Six PI-behind-DMA accumulators | 192 |
| Four time + two gating accumulators | 192 |
| PI latency age/max + eight histogram bins | 288 |
| Read + write FIFO wait groups | 256 |
| Three SDRAM service-state counters | 96 |
| Four SD FIFO/error counters | 128 |
| Two SD operation counters | 64 |
| **Total** | **2560** |

Full bank estimate: **2.7–2.9k FF**, including ~120–300 bits for overflow flags,
control, command arbitration, edge history, ages-valid, sequence/index and
metadata latches; **2.8–4.8k LUT4**, conservatively budgeting carry incrementers,
enables, max comparators, histogram decode, byte additions and read mux;
**0 new EBR**. Read-only constants need not use FF. These are incremental costs,
not whole-design utilization, and can be too large beside existing logic.
Saturating ages/maxima and wide carry fanout need particular timing review at the
100-MHz constraint (`fw/project/lcmxo2/sc64.lpf:217`). No baseline utilization
report was established by this study, so a fit or Fmax conclusion is unavailable.

Recommended first implementation profile: compile one target at a time (start
SDRAM) for the requester, byte and behind-DMA banks. This removes 1024 live bits,
giving **1536 counter bits**, roughly **1.7–1.9k FF / 1.8–3.2k LUT4 / 0 EBR**.
Record profile ID and compare separate experiments for flash/BRAM; never combine
their counters as one simultaneous observation. Keep the full logical schema so
unimplemented fields are marked absent rather than silently zero. A continuous
live snapshot would add 2560 shadow FF for the full profile, plus capture muxing;
defer it. An EBR serializer could lower snapshot storage cost but requires freeze
or a consistent copying protocol and has not been designed here. Preserve all
existing PI/SD/USB FIFOs and BRAM; they are functional storage, not spare EBR.

## What simulation can and cannot prove

Proposed tests; **none executed in this task**:

- Assert only one owner per target; a latched owner is retained through ack.
  Sweep PI request arrival immediately before/at/after DMA acceptance and ack,
  including a DMA keeping request high across words. Confirm priority and residual
  service overlap against `memory_arbiter.sv:60–97,107–144,154–191`.
- Compare ungated raw requests, owned cycles, ungranted cycles and completions
  against a scoreboard. Hold PI-active across request gaps; test SDRAM/flash
  suppression and concurrent SD-BRAM/PI-SDRAM service. Never infer fairness under
  indefinitely asserted higher-priority activity.
- Exercise row hit/miss/refresh, flash read restart and modeled busy states,
  all PI FIFO empty/full transitions, repeated demands, FIFO flush/end/reset and
  simultaneous read/write. Check delivered PI data on strobes as well as counts.
- Exercise SD RX at the actual 1024-byte FIFO limit, between-block clock-stop,
  overflow and CRC faults separately. Check odd-byte DMA masks against delivered
  byte totals. Model USB cfg/DMA concurrent FIFO strobes and detect double-consumer
  misuse. Existing generated FIFO behavior must be modeled rather than assumed
  from a mock or its name (`fifo_8kb_lattice_generated.v:3`; `fifo_junction.sv:8–19`).
- Drive a known 1/2/3/4/5/128/129-cycle latency sequence, overlap starting/ending
  mid-request, age clipping, accumulator wrap/+2 carry, freeze on completion,
  clear mid-request, partial waits and simultaneous exposure commands. Histogram
  sum must equal uncensored overlap-tagged completed reads modulo overflow.
- Replay legacy cfg/key/IRQ/AUX and exact USB-debug-pair transactions. Check
  unknown offsets, independent reader indexes, 16-bit word coherence, sequence
  changes and read-side-effect freedom in the new extension.

Simulation can establish event accounting, protocol behavior and arbitration
properties **for the tested model or formal assumptions**. Exhaustive properties
require bounded/environment assumptions stated explicitly; waveform examples do
not prove universal latency bounds. Realistic SDRAM/flash/SD models can test
predicted timing and byte correctness, but cannot establish real card response
distribution, physical PI sampling margin, CDC metastability, routed timing,
board signal integrity, deployed-image identity, physical bandwidth or token-rate
benefit. RTL simulation also cannot establish FF/LUT/EBR fit or timing closure;
that needs synthesis/place-and-route. Hardware validation or any deployment
remains separate work requiring the task's original authorization boundaries.

## Closeout / next implementation cursor

Deliverable is this design only. Verification performed: source trace and line
locator audit, source working-copy diff check, counter-bit arithmetic and authored
Markdown whitespace check. No measured or simulated timing result is claimed.
The next seat should implement the single-target SDRAM profile in an authorized
source workspace, then build the scoreboard tests above; retain the upstream/
corpus distinction and 1-KiB FIFO correction. Physical flashing is outside this
task. This note makes no commitment to implement or deploy the proposal.

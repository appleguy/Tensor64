# RDRAM research: (A) the 9th bit, (B) getting the best performance out of RDRAM

**Date:** 2026-10-19/20 (written 00:0x PDT) · **Lane:** H/C · **Worker:** Claude Sonnet 5.5, medium · **Task:** `2026-10-19_sonnet_task_rdram_9th_bit_and_tuning_v1.md` (from `t64-codesign`)
**Status:** host-only research. No console, cart, USB, serial or SD touched; no `scripts/run_*` / `sc64_*` run; no ROM built.

**Source limits (read first).** Web access (`WebFetch`) was denied in this session (no approval surface), so n64brew wiki pages, Rambus/NEC datasheets and parallel-rdp/cen64 sources were **not** read. Everything below comes from the local corpus `/Volumes/NVM/n64-research` (ares `a776c509bdec`, libdragon `trunk-e356bf3f56f7`, the private IPL3 disassembly, NEC/LG/Toshiba notes), the Tensor64 repo, and the private physical captures under `/Volumes/NVM/Tensor64-Private/working/physical-sc64/`. Statements recalled from memory about the RDP (parallel-rdp / angrylion) are marked **RECALLED-UNVERIFIED**. Labels: MEASURED-PHYS (path), EMULATOR, SOURCE (firmware/boot code), DATASHEET, ANALYTIC, PREDICTION (frozen before any run).

Owner words: (A) "there are 9 bits per address in the RDRAM and there does exist a way to extract the extra bit, I believe. It's slow, but how slow exactly? Could it still be useful?" (B) "Do we think we know how to get the best performance out of RDRAM? Physical geometry of the memories and access patterns, how the expansion pak behaves, tuning timing (possibly even differently for onboard vs expansion pak!)"

---

## Part A: the 9th bit

### A1. Who can read and write it, and the bit layout

| Fact | Label | Locator |
|---|---|---|
| RDRAM chips are 9 bits wide (2M x 9 per 18-Mbit device); the 9th bit is for the RCP, not the CPU | DATASHEET | NEC uPD488170 "1M-WORD x 9-BIT x 2-BANK", `n64-reference/manuals/nec/NEC_1995_APPLICATION_SPECIFIC_MEMORY_SOURCE_NOTES.md:21`; LG GM73V1892AH16L / Toshiba TC59R1809 "2,097,152 x 9", `n64-reference/measurements/rdram_part_identification/BITBUILT_EXPANSION_PAK_RAM_PART_NUMBERS_NOTES.md` (vendor-scan table); secondary: Copetti `secondary-sources/copetti/nintendo-64-architecture-2026-08-19.Rmd.md:77,166` ("9th bit ... metadata for z-buffering and antialiasing, only understood by the Memory Interface") |
| The chip's DEVICE_TYPE register has a `ninth_bit` field (bit 2); libdragon's RDRAM init **rejects** any chip that does not report row_bits=9, bank_bits=1, col_bits=0xB, ninth_bit=1 | SOURCE | `frameworks/libdragon/source/trunk-e356bf3f56f7/boot/rdram.c` `rdram_reg_r_devicetype()` and the geometry check in `rdram_init()` |
| The only software-reachable window onto the hidden bits is **MI "EBUS test mode"**: MI_MODE write bit 10 = set, bit 9 = clear, read-back bit 8. Name and bits are in Nintendo's own RCP header (`MI_SET_EBUS 0x0400`, `MI_CLR_EBUS 0x0200`, `MI_MODE_EBUS 0x0100`) | SOURCE | `boot/ipl3-pif-cic/private/extracted/N64-IPL-6976.../include/PR/rcp.h:403-424` (private tree: cite locator only, nothing copied) |
| In EBUS mode, **uncached** CPU accesses to RDRAM (physical < 0x03F00000) read/write the hidden bits instead of the data; **cached** RDRAM accesses (cache-line bursts, which includes instruction fetch on an I-cache miss) make the console hang ("sysad frozen") | EMULATOR (ares; behaviour was written by someone with hardware knowledge but ares does not cite a physical test) | `emulators/ares/source/ares-a776c509bdec/ares/n64/mi/bus.hpp:1-20,78-135`; `mi/io.cpp` MI_MODE write |
| Hidden storage is **1 bit per data byte** (2 per halfword, 4 per word, 8 per doubleword); total 8 MiB / 8 = **1 MiB** (Pak installed) | EMULATOR | `rdram/hidden.hpp` (`data[address>>1]`, 2 bits used per halfword) and `rdram.hpp:74-80` |
| EBUS read: uncached word read returns the 4 hidden bits in bits 3:0 (bit 3 = byte at +0 ... bit 0 = byte at +3); half read returns 2 bits, byte read 1 bit, 64-bit read returns 8 bits (4+4 per word) | EMULATOR | `rdram.hpp:74-80`, `hidden.hpp nibble()` |
| EBUS write of value V: **data memory is also written with V** (`Memory::Writable::write<Size>(address,value)`), and the hidden bits are scattered from V[3:0] (word), V[1:0] (half at addr&2), V[0] (byte at addr&3==3, else 0) | EMULATOR | `rdram.hpp:103-121`, `hidden.hpp ebusScatter()` |
| **Every normal write also rewrites the hidden bits** from the data: half store sets both bytes' hidden bits to bit 0 of the halfword; word store: bytes 0-1 take bit 16, bytes 2-3 take bit 0 (each x3 pattern); byte store: odd address takes the byte's LSB, even address clears. Applies to CPU, RSP/SP DMA, PI DMA, cache write-back bursts | EMULATOR | `rdram.hpp:84-101,138-149`, `hidden.hpp update()/updateBurst()` |
| SP DMA, PI DMA, cache refills, VI and the RSP have **no read path** to hidden bits in the model (reads return only data) | EMULATOR | `rdram.hpp:41-58,151-193` |
| The RDP is the intended hardware writer (coverage / Z dz bits): RECALLED-UNVERIFIED that in 16-bit color images 2 hidden bits per pixel extend a 5551 pixel to a 3-bit coverage, and the 14-bit Z + 4-bit dz Z-buffer keeps 2 dz bits in the hidden bits; in fill mode the hidden bits come from the fill-colour LSB. ares does not wire its RDP (parallel-rdp) to `HiddenRAM` at all (no other reference to `hidden` under `ares/n64`) | RECALLED / EMULATOR | `grep hidden ares/n64` -> only `rdram/` |

No libdragon or Tensor64 code uses EBUS mode (`rg ebus` over libdragon trunk, the whole corpus except ares, and the Tensor64 repo: no hits outside the RCP header). **No physical measurement of any hidden-bit behaviour exists.** The Tensor64 private captures contain no RDRAM-device register dump either (`rdram_probe` ROMs have never been run on the console; the RI values below come from the U05 calibration capture's META line).

### A2. Is the CPU-reachable hidden bit actually extra storage? (the key finding)

Take the ares model literally and count information per aligned 32-bit word:

- A **normal** write of data word D sets the four hidden bits to a function of D (bits 16 and 0). They carry no information beyond D.
- An **EBUS word** write of V stores data := V and hidden nibble := V[3:0]. The hidden nibble is a copy of the low nibble of data byte 3. Net independent information: still 32 bits per word.
- Mixed sequences do not help: any later write to byte k rewrites hidden bit k (to 0 for even addresses, to the LSB for odd), so the last write to each byte fixes both its data and its hidden bit together.

**Under this model the CPU can read the hidden bits (slowly) but cannot make them independent storage: capacity gain = 0.** The remaining independent writer is the RDP, whose coverage/dz data are an output of rasterisation (a per-pixel coverage of 0..7 needs sub-pixel edge geometry), so arbitrary-payload writes through the RDP would be roughly one tiny primitive per few pixels: not a viable bulk path (RECALLED-UNVERIFIED; no RDP trace read). Whether real silicon decouples data from hidden bits on EBUS writes (e.g. EBUS write touches only the 9th lane) is exactly the unknown that ares cannot answer. That is probe A-P1 in A4.

### A3. Throughput, assuming silicon *does* decouple (best case) and the cost if it does not

Rates are ANALYTIC from the one measured RDRAM cost we have, scaled for the access type; none is MEASURED-PHYS for EBUS.

- Anchor: cold cached read, one word per 16-byte line = **34.7 MB/s -> 461 ns per 16-B line (about 43 VR4300 cycles)**, p10-p90 stable 34.6-34.9 MB/s for 8-64 KiB working sets (MEASURED-PHYS, `docs/research_notes/2026-10-19_probe_rom2_physical_results_v1.md` CPU-cache table; raw `/Volumes/NVM/Tensor64-Private/working/physical-sc64/probe-rom2-v4-20261019/telemetry.txt`). An uncached single-word RDRAM read has no burst amortisation, so assume 15-30 Count ticks (0.32-0.64 us); median 20 ticks = 0.43 us.
- Read, `lw`: 4 hidden bits (0.5 B) per access -> ~1.2 MB/s [0.8, 1.6]. Read, `ld` (64-bit, 8 hidden bits per access, if uncached `ld` works on the bus): ~2.2 MB/s [1.2, 3.5]. Write: assume the same order, 1.0 MB/s [0.5, 2.5] (store buffer behaviour unknown).
- Everything above is **CPU-only and serializes with the RSP's SP DMA** (uncached CPU stream vs SP DMA overlapped <=5% in U08, MEASURED-PHYS, `docs/CODESIGN_EXECUTION_CURSOR.md:57`), so every millisecond spent reading hidden bits is added to the token.
- Setup costs/hazards: interrupts masked, code in a pre-warmed I-cache line set, stack/data in registers or D-cache-resident lines, EBUS cleared before the first possible cache miss. Any exception while EBUS is on fetches the handler through the I-cache and hangs; the crash-recovery handler would not run.
- Full-plane read of 1 MiB: 0.48-0.88 s (read via `ld`/`lw`), longer than the whole 432 ms SOL5 token.

### A4. Usefulness for Tensor64 and ranking (assuming decoupling works; otherwise all are 0)

SOL5 token = ~432 ms, RSP GEMV ~215 ms (`2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md`); budget 667-1000 ms. Hidden bits can only be consumed by the CPU, and the RSP kernels cannot read them, so each use includes a CPU unpack and a copy into RDRAM/DMEM. PI alternative: SC64 SDRAM -> RDRAM at **14.763 MB/s** (PWD=5, MEASURED-PHYS, `2026-10-14_trained_G3_PI_PWD5_physical_v1.md`), overlapped ~99% with RSP/CPU (U08, same cursor line) so effectively free in time, at the price of a destination buffer in RDRAM.

| Rank | Use | Bytes read/token | ms/token at 2.2 MB/s (1.2 MB/s) | Beats PI? |
|---|---|---|---|---|
| 1 | Engram / embedding-row residual bits (a few rows, 0.5-2 KB) | 0.5-2 KB | 0.2-0.9 (0.4-1.7) | Only if the rows are random-access and cannot be prefetched; PI still wins on bandwidth |
| 2 | KV cache bits (append-only: write one token's extra bits per layer, read the whole window) | window dependent: 16-64 KB at 2-4k context | 7-30 (13-55) | No: serialises with the RSP, costs 2-7% of the token, PI could carry the same bytes for free |
| 3 | Head low bits (vocab head is a full pass) | 100s of KB | >100 | No |
| 4 | 1-bit sign / residual plane for the GEMV weights | up to 1 MiB | 480-880 | No: slower than the whole token |

Break-even against PI: 1 MiB over PI is 71 ms and overlapped; 1 MiB through EBUS is 480-880 ms and serial, i.e. **6-12x slower and not overlappable**. The 1 MiB only helps as *capacity* (RDRAM is the binding limit, safety 7,597,480 B of 8 MiB, per owner context "slightly violate memory"): at best +12.5% resident bits for data read at under ~2 KB per token. Nothing in the current architecture set is that shaped except Engram/embedding residual rows.

### A5. Probe plan (not built; needs the owner's go because of the wedge risk)

**A-P1: EBUS functional probe.** Single small ROM, `t64_crash_recovery_install()` first, run under `sc64_session`. Warm a ~512 B code block in the I-cache twice with EBUS off; then with interrupts masked: `MI_MODE <- 0x400`; run only uncached accesses on a 4 KiB test region (outside code/stack/telemetry); `MI_MODE <- 0x200`; verify with the readback bit 8. Cases, each with 5 repetitions, ticks via CP0 Count:
1. EBUS `lw` after a normal `sw 0x00000001` / `0x00010000` / `0xFFFFFFFF` / `0` to the same word.
2. EBUS `sw` of nibbles 0x0-0xF, then EBUS read, then normal (EBUS-off) `lw` of the data word.
3. EBUS `sw` nibble then normal byte stores to each byte, then EBUS read (does a data write disturb the hidden bit?).
4. EBUS `ld`/`sd` 64-bit variants; EBUS byte/half variants.
5. Timing: 1,024 EBUS reads (`lw`, `ld`), 1,024 EBUS writes, per-access Count ticks.

Frozen predictions: (a) EBUS `lw` returns value in bits 3:0 only, upper bits zero: **70%**. (b) after normal `sw 0x1` the nibble reads 0b0011 and after `sw 0x00010000` it reads 0b1100 (ares): **55%**. (c) EBUS write-then-read returns the written nibble: **85%**. (d) EBUS write also overwrites the data word (ares): **60%**; if instead data survives, the hidden bits are independent and Part A becomes live. (e) a normal data store afterwards changes the nibble (ares): **75%**. (f) uncached read cost 20 [12, 35] ticks, so `lw` hidden-read 1.2 [0.7, 2.0] MB/s and `ld` 2.2 [1.2, 3.8] MB/s. (g) hang: no hang with the above discipline, 90%.
Decision rule: if (d) is false **and** (e) is false (hidden bits are independent of data in silicon), proceed to A-P2 (bulk read/write throughput with DMA'd data present and a cache-write-back interaction test). Otherwise close Part A.

### A6. Answer to the owner (A)

- **How slow:** reading hidden bits is ~1-2 MB/s of hidden payload (4-8 bits per ~0.43 us uncached access, ANALYTIC), CPU-only and serialized with the RSP; the full 1 MiB plane would take ~0.5-0.9 s, versus 71 ms (overlapped) over PI.
- **Could it be useful:** the extraction path exists (MI EBUS test mode, Nintendo's own header), but in the only model we have (ares) the hidden bits merely mirror data bits after any write, so the capacity gain is **zero**; the independent writer is the RDP's coverage logic, which is not a bulk payload channel. If silicon proves decoupled, it is worth only for under ~2 KB/token of random-access rows (Engram residuals), at ~0.2-2 ms/token.
- **Next:** one wedge-risk functional probe (A-P1) settles it; do not design a model around the 9th bit before then.

### A7. Ranked next steps (Part A)
1. A-P1 EBUS functional probe, after the owner approves the wedge risk (needs an owner-reachable reset).
2. Pull the n64brew "RDRAM / MIPS Interface" pages and parallel-rdp hidden-bit code (web denied here) to pin the RDP write rules, then re-rate the RDP channel.
3. Only if A-P1 shows decoupling: A-P2 bulk throughput probe and an Engram-residual layout study.

---

## Part B: getting the best performance out of RDRAM

### B1. Physical geometry

| Fact | Label | Locator |
|---|---|---|
| Machine RDRAM = four 2 MiB devices on one Rambus channel when the Expansion Pak is present (two on the motherboard = 4 MiB, two "4 MiB Pak" devices = another 4 MiB). RI_REFRESH multibank field = 0xF on this console | MEASURED-PHYS | `ri_refresh=0x007e3634` in `.../20261007-205711--0700-u05-calib-58ee165-20261007-205640/telemetry.txt` (also 0x007f3634 in another capture, `scripts/test_sc64_live_policy.py:111`); decode: bit 18 optimize=1, bit 17 enable=1, bits 22:19 multibank=0xF, dirty delay 0x36=54, clean 0x34=52 (field layout from IPL3 `RI_REFRESH()` macro, `ipl3.s:56-62`) |
| Each device: 2 MiB, **2 banks x 512 rows x 2048 columns (row/page = 2 KiB)** = bank_bits 1, row_bits 9, col_bits 0xB, ninth_bit 1; libdragon refuses anything else, noting "4 MiB chips are two 2 MiB chips in one package" and that commercial units have no 1 MiB parts | SOURCE | `libdragon .../boot/rdram.c` geometry check and comments in `rdram_init()` |
| Page size agrees with the data sheets: NEC "dual 2-Kbyte sense amplifiers", transfers may not cross 2-Kbyte boundaries; Toshiba "2 independent banks of 1 MB", "2,048x8x1 sense-amp cache"; LG "single 2-Kbyte sense-amplifier cache" (**disagreement: 2 open pages per device (one per bank) vs 1**) | DATASHEET (family, not N64-specific) | NEC notes `:21`; BitBuilt/Toshiba/LG table; skill hard boundary on NEC row statements |
| Address map: device n owns the contiguous 2 MiB `[2n MiB, 2n+2 MiB)`; devices at IDs 0,2,4,6 (= address >> 21) | SOURCE / EMULATOR | IPL3 `ipl3.s:~295-345` (device-ID step 2 MiB), libdragon `chip_id += 2`, ares `RDRAM::Writable::translate()` |
| Which address bit selects bank within a device, and whether ADDR_SELECT swaps it, is **not recorded anywhere we have**; neither IPL3 nor libdragon writes ADDR_SELECT or MIN_INTERVAL | SOURCE (absence) | `rg ADDR_SELECT` over `ipl3.s` and `rdram.c`: only register definitions |
| Odd detail: libdragon touches memory every **512 KiB** of each chip "to settle timing circuits" (4 touches per 2 MiB device), which hints at a 512 KiB internal granularity we cannot yet name | SOURCE | `rdram.c` bank loop comment |
| Peak: 250 MHz channel clock, 500 MT/s x 8 data bits = ~500 MB/s; latency figures page-hit/miss/device-switch/refresh: **no local datasheet value** (Rambus guides are index-only in the corpus) | ANALYTIC / gap | `manuals/rambus/README.md` is an index |
| Refresh: IPL3 and libdragon both write RI_REFRESH enable + optimize with clean/dirty delays 52/54; libdragon says the refresh is issued about once per HSYNC. At ~63.5 us per line, one refresh of a bank costing ~0.1 us would be ~0.15% of bus time | SOURCE + ANALYTIC (cost is a guess) | `ipl3.s:456-462`, `rdram.c` end of `rdram_init()` |

Measured RDRAM-side anchors we do have (all MEASURED-PHYS, `probe-rom2-v4-20261019`, summarised in `2026-10-19_probe_rom2_physical_results_v1.md`): SP DMA call cost fits 126.8 + 0.113 ticks/B (R^2 0.998), 4 KiB in ~590 ticks (but this is the API-call window, see below), PI PWD=5 changes SP DMA by <1% there; CPU cold sequential line fills 34.7 MB/s; PI+SP DMA concurrent slowdown 1.0001 / 1.0427 (U08). No row/bank/device-dependent number exists. The SP-DMA "325 MB/s" is above the ~500 MB/s channel-minus-overhead realistic sustained rate for a single 1-byte-wide stream, so treat it as an issue-to-return window (the call likely returns before the transfer drains) rather than a bus rate.

### B2. Timing knobs, defaults and what can be read back

| Knob | Scope | Default seen | Read back | Tuning notes |
|---|---|---|---|---|
| RI_MODE | global | 0x0E (op mode 2, clk TX+RX) | yes | boot-critical; do not sweep |
| RI_CONFIG / RI_CURRENT_LOAD | global (RAC) | 0x40 (auto cal) | yes | electrical, boot-critical |
| RI_SELECT | global | 0x14 | yes | RX/TX timing nibbles; IPL3 and libdragon both leave 0x14; naming disputed |
| RI_REFRESH | global | 0x007E3634 | yes | clean/dirty delay 52/54; expected benefit <=0.15% (ANALYTIC) |
| RI_LATENCY | global | **0x0F measured** (ares and `rdram_tuning` docs say 0 post-IPL3; **IPL3 never writes it**, `rg RI_LATENCY ipl3.s` empty) | yes | "[3:0] DMA latency/overlap" (`rcp.h:808`); never swept; nearest thing to a bus-arbitration dial |
| RDRAM DELAY (AckWin/Read/Ack/Write cycles) | per device, but written by **broadcast** | IPL3: AckWin 5, Read 7, Ack 3, Write 1 (`ipl3.s:188`); libdragon (1,3,7,5) in its own field order | yes (layout quirky) | tied to channel flight time; lowering Read below the electrical minimum corrupts reads |
| RDRAM MODE (current control, auto-current) | **per device** | calibrated by IPL3 per device | yes (inverted bits) | per-device by construction: the Pak devices sit behind the cartridge-slot-style connector, so margin may differ |
| RDRAM RAS_INTERVAL | **per device** | IPL3: NEC non-"ES" parts get precharge 16 / sense 28 / restore 10 / 4 (raw), everything else 8/12/18/4; libdragon: NEC (1,7,10,4), others by low-latency bit (2,6,9,4) (bit-reversed representation of the same numbers) | yes | **IPL3 already chooses RAS timing per chip by manufacturer**, so onboard (likely NEC) and Pak (possibly Hyundai/LG/Toshiba, see BitBuilt) can already run different row timing on the same console; `ipl3.s:322-336`, `rdram.c` `ras_interval` switch |
| RDRAM REF_INTERVAL, MIN_INTERVAL, ADDR_SELECT | per device | untouched by IPL3/libdragon (power-on defaults) | yes | ADDR_SELECT "swaps address subfields to maximise hit rate"; changing it re-maps memory (destructive) |

Failure modes (SOURCE/EMULATOR): wrong current -> read corruption (the calibration loop literally finds the corrupting threshold, `rdram.c` `rdram_calibrate_current`); wrong DELAY/SELECT -> bus-level corruption or hang; reset persistence: a soft reset may keep the chips initialised, so a bad value can survive a warm reset (ares #350 note). Existing guard rails: `benchmarks/n64/rdram_tuning.[ch]` (writes compiled out, RI fields only), `benchmarks/n64/rdram_probe/` ROMs `t64_rdram_readonly.z64` (zero timing writes, destructive pattern test only inside a `malloc_uncached` scratch) and `t64_rdram_latency_sweep.z64` (RI_LATENCY +1..+3, Z+Start hold, restore per step), plan in `docs/N64_RDRAM_RI_TUNING_PLAN_2026-10-04.md`. **Neither ROM has ever run on the physical console** (no capture in the private tree).

### B3. Access patterns: what our kernels do and what layout could gain

What the promoted kernel does (SOURCE, `benchmarks/n64/kernels/rsp_scaled_i4.S` ~480-530): weights are pre-tiled so each weight DMA is **one contiguous 1,024 B burst** (`t0 = 1023`, pitch 0) into a ping-pong DMEM buffer; the stream through a layer is sequential in RDRAM; scales come as one small 2-D DMA per tile group; activations are re-read from RDRAM only in uncached mode. Weight demand at the measured rate = 60.3 MB/s (0.5 B/MAC x 120.662 MMAC/s), i.e. ~12% of a ~500 MB/s ANALYTIC channel peak; ~13 MB of weights per token (60.3 MB/s x 215 ms).

Analytic consequences (ANALYTIC; magnitudes small by construction):
1. **Page behaviour of the weight stream is already near-ideal**: a 1 KiB burst is half a 2 KiB page, the next burst continues in the same page. Rows opened per token ~13 MB / 2 KiB = 6,500 page opens. At an assumed 100-150 ns page-miss penalty not hidden by pipelining, that is at most 0.65-1.0 ms of a 215 ms GEMV (<0.5%). Re-tiling to 2 KiB-page-aligned slabs would save about half of that. **Not worth a kernel change.**
2. **Contention is the only visible lever.** With PI landing a streamed slab (14.76 MB/s) concurrent with the weight stream, two writers/readers share the open pages; the *measured* total penalty on SP DMA is x1.0427 (U08). Upper bound recoverable by perfect separation: 4.27% x the SP-DMA-exposed part of the GEMV, i.e. <=9 ms/token (<=2% of 432 ms) and likely 2-5 ms. Mechanism to try: put the PI destination slab on a *different device* (different 2 MiB range, hence different banks) from the weight stream currently being read; with 4 devices x 2 banks there are 8 open pages to spread requesters over.
3. **CPU line fills are latency-bound** (461 ns per 16 B line, 34.7 MB/s measured), so CPU-side work (activation convert ~7 MB/s, affine epilogue 12.2 MB/s, both MEASURED-PHYS) is limited by the load-use pattern, not by page misses; layout (keep hot activations, KV tail and scratch in the same page/bank so a row stays open) could cut line-fill time by the unknown page-hit/miss gap. If page-miss costs 120 ns of the 461 ns, perfectly page-local CPU access would give ~1.35x on CPU-bound phases; CPU phases are roughly 432-215 = ~215 ms of the token, of which only the memory-bound share counts: **ANALYTIC upper bound ~10-30 ms/token**, but only if CPU accesses are currently page-hostile, which P2 below measures.
4. Placement by device for the Expansion Pak: all four devices share one channel, so "onboard vs Pak" matters only through per-device timing/electrical margins (B2). Nothing in the model suggests different bandwidth by address; P2 tests it.
5. Refresh and RI_LATENCY: refresh <=0.15% (not worth it); RI_LATENCY effect unknown (sweep tests it; guess: ±3% only under contention).

### B4. Ranked probe plan (smallest first; frozen predictions)

**B-P1: read-only register inventory** (existing ROM `benchmarks/n64/rdram_probe/t64_rdram_readonly.z64`; zero timing writes). Answers, per device: DEVICE_TYPE (geometry, ninth_bit), manufacturer (onboard vs Pak), DELAY, MODE/current, RAS_INTERVAL, REF_INTERVAL, MIN_INTERVAL, **ADDR_SELECT**, and RI_* dump. Predictions: 4 devices found; each reports 2 banks / 512 rows / 2048 cols / ninth_bit=1 (95%); RI_MODE 0x0E, CONFIG 0x40, SELECT 0x14, REFRESH 0x007x3634 with multibank 0xF (90%, matches U05); RAS_INTERVAL per device is exactly one of the two IPL3 words {0x101C0A04 (NEC), 0x080C1204 (other)} (80%); onboard devices have the same manufacturer as each other (90%), onboard and Pak differ in manufacturer or RAS word (50%); ADDR_SELECT identical across devices (75%); RI_LATENCY reads 0x0F (90%, confirms U05).

**B-P2: device/bank/page latency probe** (new small ROM, no register writes). CPU cold reads (one word per 16-B line, working set > 8 KiB D-cache, invalidate between passes), Count ticks per line, 5 reps, per device (0-3 separately: 0-2 MiB, 2-4, 4-6, 6-8 MiB):
(i) sequential; (ii) stride sweep 16 B..4 KiB (expect a knee at 2 KiB = page size); (iii) two interleaved sequential streams 1 MiB apart (same device, different bank candidate) vs 512 KiB apart vs 2 MiB apart (different device); (iv) ping-pong between two lines in the same bank/different row (worst-case page thrash). Predictions: sequential 34.7 MB/s per device within ±5% of device 0 (75%); onboard vs Pak within ±5% (75%); stride knee at 2 KiB (85%); 2 KiB-stride (page miss every line) = 0.78x [0.55, 0.95] of sequential; two streams in *different banks* of one device = 1.00x [0.90, 1.05] if each bank has its own sense amp, 0.75x if shared (resolves the datasheet disagreement; 65% for per-bank amps); streams on different devices = 1.00x [0.90, 1.05] (80%). Also run SP DMA 1 KiB with the destination RDRAM range moved across devices: ±3% (80%).

**B-P3: A-P1** above (EBUS) if the owner wants it; it also reports whether EBUS writes disturb data.

**B-P4: RI_LATENCY sweep** (existing `t64_rdram_latency_sweep.z64`, writes, Z+Start gate, restores each step) extended from +1..+3 to 0..F as the boot value is 0x0F (so "+1" direction from 0x0F wraps; run the downward direction: 0xE..0x0). Metrics: SP DMA 1 KiB/4 KiB rate alone and under PI PWD=5, CPU cold read rate, integrity patterns, RI error regs. Prediction: no effect on isolated SP DMA (<2%, 70%); PI-vs-SP interference changes by ±3%; a low value (smaller overlap) lowers throughput under contention (60%); 0 errors for 0xE..0xA (80%).

**B-P5: layout A/B on the real GEMV** (after P2): PI destination slab on a device different from the weight stream vs the same device; predict a gain of 1-2% of GEMV (2-4 ms/token) [0, 4%].

**Deferred:** RAS_INTERVAL / MODE / DELAY writes per device (tier-C risk in the tuning plan). Not justified: the analytic gain from row timing is <0.5% on our sequential streams, and each write needs a recovery path that does not run from the RDRAM under test.

### B5. Answer to the owner (B)

- **Do we know how to get the best performance out of RDRAM?** Not yet measured, but the analysis says there is little to gain on the current RSP-bound token: the weight stream is already page-friendly 1 KiB sequential bursts using ~12% of the channel, so geometry/timing tuning is worth at most ~1-2% of GEMV (2-9 ms of 432 ms); the real limiters are RSP issue and SP-DMA issue/wait overhead (see `2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md`). The bigger unknown is CPU-side phases (line fills 461 ns per 16 B), where page locality could be worth up to 10-30 ms/token if the CPU accesses are page-hostile.
- **Geometry and Pak:** four 2 MiB devices (two onboard, two on the Pak), each 2 banks x 512 rows x 2 KiB pages (libdragon's check), contiguous 2 MiB per device; whether a bank has its own open page, which address bit selects the bank, and whether the Pak differs are **unmeasured**. IPL3 already sets RAS timing per device by manufacturer, so onboard vs Pak can already differ; tighter-than-IPL3 values risk corruption and have never been tried on this console.
- **Next:** run the existing read-only register ROM (B-P1), then the stride/device probe (B-P2); only then decide on RI_LATENCY (B-P4) and layout (B-P5).

### B6. Ranked next steps (Part B)
1. B-P1 read-only inventory (existing ROM, no writes) - one console session.
2. B-P2 device/bank/page latency probe (new ROM, no writes).
3. A-P1 EBUS probe (wedge risk; owner decision).
4. B-P4 RI_LATENCY sweep, then B-P5 PI-slab placement A/B.
5. Pull web sources denied here (n64brew RDRAM/RI/MI, NEC/Rambus timing tables, parallel-rdp hidden-bit code) to replace the ANALYTIC latency guesses with DATASHEET numbers.

## Evidence ledger summary
MEASURED-PHYS: RI register values (U05), CPU cold-read 34.7 MB/s, SP DMA call-cost fit, PI/SP/CPU contention multipliers, PI 14.763 MB/s. SOURCE: libdragon `rdram.c`, IPL3 `ipl3.s`/`rcp.h`, kernel `rsp_scaled_i4.S`. EMULATOR: all hidden-bit behaviour (ares). DATASHEET: NEC/LG/Toshiba family notes (not N64-specific). ANALYTIC: every latency, penalty and ms/token estimate above. RECALLED-UNVERIFIED: RDP hidden-bit write rules.

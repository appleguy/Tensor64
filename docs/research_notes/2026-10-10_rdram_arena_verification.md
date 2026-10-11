# Tensor64 Q1: RDRAM arena and ROM-on-demand verification

**Date:** 2026-10-11 (research-note filename follows 2026-10-10 owner convention)
**Lane:** H (Hardware Execution), M (Memory Architecture)
**Branch:** `main`
**Scope:** `benchmarks/n64/t64_q1_decoder.c`, `t64_arena.{h,c}`, Q1 Makefile target, host layout regression.

## Outcome and limits

- **Build:** PASS with the requested Q1/telemetry make variables, after explicitly supplying the installed Mac Pro N64 toolchain environment.
- **Host packed-asset compatibility:** PASS for 70 layer-matrix slices, eight tied-LM-head slabs, sampled embedding tiles and ROM tokenizer.
- **Q1 dynamic allocation count:** **zero** explicit `malloc`, `memalign`, or `malloc_uncached` calls. Entire Q1-owned workspace is deterministically carved.
- **Hardware:** SC64A9NQ69 recognized, v2.20.2; ROM upload/staging PASSED, **new decoder execution NOT VERIFIED**. AUX halt/reboot did not acknowledge, and the later SRAM capture was demonstrably stale (previous firmware). The new ROM has not been shown to execute on the console.
- **Limitation:** bank-1 reservation is an explicit physical arena *with runtime heap-break collision checks*, not a modification of libdragon's heap limit. It is safe while the libdragon heap remains strictly below 0x80400000. A future code path that grows the libc heap beyond that boundary could still write into the reserved bank before the next guard check. Prefer linker/heap-bound enforcement before allowing arbitrary third-party heap-heavy features in this ROM.
- **Throughput warning:** freeing the resident embedding and both resident layers requires reading the *tied* LM head from ROM. The legacy pack consequently streams at least 16,409,600 bytes per generation step, before tokenizer traffic. At the measured 11.98 MB/s PI ceiling this is **1.37 s/token or ≤0.73 tok/s** even with perfect compute overlap, below the 1–2 tok/s architectural target. To improve throughput requires smaller/factorized head or effective resident hot-cache reuse, not only a larger DMA slab.

## Baseline source and heap audit

Baseline Q1 map (before this change): `benchmarks/n64/build/t64_q1.map`, `_end = 0x80032F08`, 8,388,608 B total RDRAM on Expansion Pak. Decoder previously allocated:

| Allocation | Old code | Approximate size / consequence |
|---|---|---|
| Header | `malloc_uncached(128)` | 128 B, freed |
| Norms | `memalign(16, norms_len)` | 43,008 B |
| Pinned embedding + 2 resident layers | `memalign(16, res_len)` | **4,992,000 B** |
| Two streamed-matrix buffers | `memalign(16, Q1_MAX_MAT_BYTES)` twice | 732,160 B total |
| KV K/V + scale arrays | four `memalign` calls | 348,160 B |
| Activations / dots scratch | eight `memalign` calls | ~85 KiB |
| Tokenizer | one temporary `memalign` + three `malloc` | 94,310-byte staging plus vocabulary index/pool |

**`bench.c` audit:** Contains independent `malloc`, `memalign` and `malloc_uncached` allocations in the other benchmark modalities. Important families are GEMV buffers (historical lines ~710, 1003, 1170), memory/PI/RSP contention experiments (~1499, 1596, 1765, 2169), RSP cost primitives (~2218, 2272, 2355, 2457, 2510, 2540), standalone PI asset (~2947), and generic vector-slot branches (~3260, 3317, 3384). Those are **not allocated by the Q1 decoder branch** and have deliberately **not** been changed, to avoid perturbing calibration lanes. `bench.c` still calls `console_init()` before dispatch, so display heap usage persists, independent of Q1's zero-heap arena.

## New deterministic physical map

| Address / domain | Allocation | Bytes |
|---|---|---:|
| `0x80000000` … `0x800B3147` | new full ELF image, including all statically linked Q1 workspace | 733,512 consumed after base |
| Device 0 static | `s_local_arena`, 16-byte aligned | 524,288 reserved |
| Device 0 static slices | live Q1 workspace in local arena | **506,624 used**, 17,664 unassigned |
| `0x80400000` | Streaming slab 0, entire packed 1.4 MB layer | **1,431,040** |
| `0x8055D600` | Streaming slab 1 | **1,431,040** |
| End of slab 1 | `0x806BAC00` | no overlap with stack reserve |
| `0x806BAC00` … `0x807BFFFF` | Device 1 remaining expert-cache capacity | **1,070,080** |
| `0x807C0000` … `0x807FFFFF` | top-of-RDRAM safety/stack guard | 262,144 |

**Address verification note:** The slab-1 offset and slab-end addresses above are derived from 1,431,040-byte slabs; check against the `T64BENCH,RDRAM_ARENA` runtime log as final authority.

At the new `_end` address, **3,460,792 bytes** remain between the static ELF end and Device 1. Together with the 1,070,080-byte Device 1 remainder, that is **4,530,872 bytes (4.321 MiB)** of potential heap/hot-cache room **after** reserving both streaming slabs. Charging a conservative 307,200 bytes for the two existing display framebuffers leaves **4,223,672 bytes (4.028 MiB)**; additional libdragon heap metadata, RSP queue allocations and other runtime heap consumers must still be deducted. The separately reserved slab capacity is **2,862,080 bytes (2.730 MiB)**, so streaming buffers + cache-eligible memory comfortably exceed 4 MiB even with these caveats.

## ROM data layout and correctness details

1. Legacy `T64Q1PAK` section layout preserved. The pack's two *formerly resident* layers are at `res_offset + 2,129,920 + layer * 1,431,040`; layers 2..9 use `stream_offset + (layer-2)*1,431,040`. Header `stream_len` includes 20,480 bytes of trailing 64-KiB alignment padding. Compare against the **real** payload length, not exact equality with `stream_len`.
2. Embedding codes are **not one contiguous 256-byte token vector**: the old code indexed 128 **16-bit** words from each 8-token/64-channel tile, equivalent to 256 bytes per tile. The new code DMA-reads **eight 256-byte tiles (2,048 physical ROM bytes per token)** through a single 256-byte staging buffer, picks the selected lane, and applies the original pinned metadata quantization scales.
3. Tied LM head is computed from ROM in eight 1,024-row slabs. Each slab contains eight contiguous 32-KiB groups copied out of their distinct ROM group offsets into alternate Device 1 slabs. Only 32 KiB of packed embedding scale metadata remains pinned. RSP/PI operation overlaps while the CPU reduces the prior slab's dot products.
4. The `T64TOK1` header is **56 bytes** (`>8sIIII32s`), **not 64**. Token records are six-byte big-endian offset/length pairs. The direct decoder fetches the record with a 32-byte aligned DMA scratch read and the token text in exact 16-byte DMA chunks, with bounds checked against `pool_len`. This also corrects the historical off-by-eight token pool start.
5. All DMA scratch/slab destinations use 16-byte aligned boundaries; cached destination lines are writeback-invalidated before DMA, with post-read invalidation as needed. Cache/matrix layout is unchanged, except for ROM staging.

## Reproduction

```sh
cd '/Volumes/NVM/AI Coding Projects/Tensor64'
./scripts/check_upstream_main_only.sh
export N64_INST=/Users/tech/.local/share/n64-toolchain
export PATH="$N64_INST/bin:$PATH"
make -C benchmarks/n64 MODEL_HARDWARE_TELEMETRY=1 MODEL_T64_Q1_DECODER=1 ROM_TARGET=t64_q1
python3 benchmarks/n64/test_t64_q1_arena_layout.py
```

**Build outcome:** `text=136280 data=35140 bss=561452 total=732872`.
**Map:** `__bss_end = 0x800B3148`; arena backing starts at `0x800328F0`, is contained entirely in Device 0.
**ROM:** `benchmarks/n64/t64_q1.z64`, **17,891,328 bytes**.
**Packed model:** `benchmarks/n64/build/fsroot/model_weights.bin`, **16,599,312 bytes**.
**Regression output:** `PASS,pack_bytes=16599312,test_token_ids=136,rom_matrices=70,lm_slabs=8,local_slice_bytes=506624,elf_end=0x800b3148,remaining_after_console=4223672,device1_slabs=2862080,device1_cache_available=1070080`. All 8,192 tokenizer records are checked; embedding tile selection uses 136 diverse token IDs.

## Physical hardware result

**Initial staging:** `scripts/sc64_physical_harness.py upload --reboot --no-ares-smoke --upload-timeout 90 benchmarks/n64/t64_q1.z64` returned **exit 0** and `SC64_STAGE=ready boot=ROM (direct) save=SRAM 256k`. It also printed `Warning: no response for [Halt] AUX message` and `Warning: no response for [Reboot] AUX message`. The later capture from `2026-10-10T22:08:20-07:00` was `validated-complete` but **was not produced by this new ROM**: it reported `resident_bytes=4992000` and `streamed_bytes_per_tok=11448320` (the old decoder) instead of the new values `resident_bytes=32768` and `streamed_bytes_per_tok=16407552`. It omitted the new `T64BENCH,RDRAM_ARENA` record entirely. The harness explicitly marked ROM↔telemetry association `user-supplied-unverified`, `verified=false`. The capture at `/Users/tech/Tensor64-physical-captures/q1-arena-20261011/` therefore proves **only that an earlier decoder run produced complete telemetry**; it is not an acceptance result for the arena implementation. A confirmed physical console reset/power cycle, followed by a new ROM build-ID-attributed telemetry run, remains necessary to establish new-code execution and actual absence of allocation failures.


## Ares execution smoke and measured runtime headroom

Ares v148 on the Mac Pro independently booted the **new** ROM at `/tmp/ares_runs/q1-rdram-arena-smoke-20261011/q1-rdram-arena-smoke-20261011.log`. An 18-second smoke capture reached:

```
STATUS,t64_q1_decoder,starting
T64BENCH,RDRAM_ARENA,local_used=506624,local_capacity=524288,device1_used=2862080,device1_capacity=3932160,slab0=0x80400000,slab1=0x8055d600,heap_break=0x8016e000
STATUS,t64_q1_engine_init,passed
STATUS,prompt_prefill,prompt=story,tokens=13
STATUS,generation,max_tokens=64
T64BENCH,TOKEN,step=0,id=533,...,piece= She
```

The emulator completed **12 generated tokens** before the smoke process was deliberately terminated (it was not a full 64-token completion test). All **12/12** token IDs exactly matched the earlier physical decoder's captured generation sequence. The ROM tokenizer returned text for these tokens, including ` She`, ` loved`, ` to`, ` play`, ` outside`, ` in`, ` the`, ` sun`, `sh`, `ine`, `.`, ` One`. No arena allocation failures or CPU exceptions were present in this smoke log.

At the **Ares-observed** post-initialization heap break `0x8016E000`, available cache/heap address space below Device 1 is **2,695,168 B** and the unused Device 1 arena provides **1,070,080 B**, for **3,765,248 B (3.591 MiB) unused after reserving streaming slabs**. Together with **2,862,080 B** of persistent streaming slabs, **6,627,328 B (6.320 MiB)** of RDRAM is allocated or available for streaming buffers plus further resident expert caches. The earlier 4.028 MiB estimate **was a pre-other-runtime-overheads accounting, not an observed free-cache size**. A separate target of 4 MiB *resident-cache-only* space remains **unmet by 429,056 B** in this Ares run and would require reducing existing libdragon allocations/display or other memory costs. Those additional architectural changes were not silently made to other benchmark lanes.

**Hardware acceptance remains open**: the physical SC64 upload succeeded, but no attributable fresh console execution was recorded because AUX reset acknowledged neither halt nor reboot. Do not reuse the stale validated-complete telemetry as an acceptance or performance measurement for the new ROM.

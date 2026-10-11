# Ultra: SD benchmark hardening and 256-hot-token hybrid budget

**2026-10-11 | Increment 2B + analytical Increment 4 | mainline**

## Results

- Reused the existing `benchmarks/n64/sd_engram_probe.c` instead of
  introducing another SC64 driver.
- Introduced fail-closed **schema 22**. No SD raw LBA is accessed with
  the default `SD_PROBE_VERIFIED_LAST_LBA=0`, because libcart exposes
  cartridge SDRAM size, *not SD capacity*.
- Enforced SummerCart64 cartridge type and a successful warmup read.
- Disallowed cart-SDRAM staging and PI-overlap experiments unless explicitly
  configured for a sacrificial scratch-ROM address range. These tests can
  overwrite a loaded ROM's address space; disabling them does not measure
  their throughput or protect them when deliberately reenabled.
- Implemented nearest-rank p50/p90/p95/p99 from **1000 attempted samples**
  per profile. Failed commands are UINT32_MAX sentinels, **excluded from
  percentiles** and prevent whole-suite PASS. The paired Top-2 test rejects
  either constituent read failure.
- Preserved raw command error logs where already available, but capped
  sampled diagnostic rows to ten/profile to avoid overflowing the 32 KiB
  telemetry SRAM. Full 1000-row traces and confidence intervals remain
  follow-up work; a ten-row diagnostic trace is **not** the full sample set.
- Host unit tests cover quantiles, 1000-sample ordering, no successes,
  incomplete schema-22 captures, corrupt p95 and missing profiles.
- Extended `extract_hardware_telemetry.py` to accept schema 22 while
  preserving historical schema-21 parsing. Schema 22 requires six
  successful profiles and ordered quantiles. The parser's PASS validates
  *self-consistency*, not physical hardware or known-byte integrity.
- The source still uses synchronous libcart sector-read functions;
  **asynchronous prefetch, card capacity discovery, byte-integrity
  fixtures and SD physical latency are not yet implemented or established**.

## Bench profiles

Default read-only tests on separately approved test media:

1. Four random LBA profiles to RDRAM: 512, 1024, 2048, 4096 bytes.
2. Sequential 512-byte reads to RDRAM.
3. Two random back-to-back 512-byte reads to RDRAM (Top-2 proxy).

Optional isolated scratch-ROM tests: SD-to-cart-SDRAM 512 and 1024 bytes,
PI register sweep and PI/SD contention. **Never enable staging or PI
stress on a production model ROM or shared benchmark console.** Confirm
staging offset `0x02000000` is unoccupied in that specific test ROM.

Reproduction (compile does **not** execute on N64):

```sh
cd '/Volumes/NVM/AI Coding Projects/Tensor64'
./scripts/check_upstream_main_only.sh
cc -std=c11 -Wall -Wextra -Werror benchmarks/n64/test_sd_probe_stats.c -o /tmp/t64_sd_stats_test
/tmp/t64_sd_stats_test
python3 -m unittest discover -s benchmarks/n64 -p test_sd_probe_capture_schema22.py
N64_INST=/Users/tech/.local/share/n64-toolchain make -C benchmarks/n64 \
  BUILD_DIR=build_sd_probe_safe ROM_TARGET=sd_probe_safe \
  MODEL_HARDWARE_TELEMETRY=1 MODEL_SD_ENGRAM_PROBE=1 sd_probe_safe.z64
```

The default ROM deliberately reports `sd_test_media_unverified` instead
of sampling unknown card sectors. No flash, filesystem, card, N64, training
queue or tape was modified for this result.

## T64-CS 256-token hot allocation ledger

Canonical script:
`experiments/t64_quality/hybrid_rdram_ledger_256.py`

Retained machine-readable evidence:
`docs/research_notes/2026-10-11_hybrid_256_itemized_frontier.json`

| Analytical candidate | Allocated or reserved | Remaining from 8 MiB | Physical PI-only ceiling |
|---|---:|---:|---:|
| 3-loop baseline, 2-KV-head, Top-2 | 6.539 MiB | 1.461 MiB | 1.296 tok/s |
| Shared 2-KV-head, Top-2 | 6.039 MiB | 1.961 MiB | 1.296 tok/s |
| Shared MQA, Top-2 | 5.788 MiB | 2.212 MiB | 1.296 tok/s |
| Shared 2-KV-head, Top-1 | 5.472 MiB | 2.528 MiB | 2.109 tok/s |

The ledger includes resident INT4 weight estimates, INT8 hot KV, current
Top-K expert double buffers, Q1-derived static/runtime/display/activation/
tokenizer proxies, **64 KiB RDRAM DMA** and **64 KiB fallback SD**
staging hypotheses, and **512 KiB explicitly unallocated safety headroom**.
These buffers are *separately charged* pending proven lifetime aliasing.
No warm/cold external KV is counted as resident RDRAM.

All above throughput numbers use **existing primitive-level physical PI
frontier (~11.98 MB/s)** divided by **estimated T64-CS model streaming
bytes/token**. They are analytical *upper ceilings* and not observed
whole-model tok/s. The earlier footprint model also contains an idealized
13.99 MB/s PI variable; do **not** confuse it with achieved sustained
physical speed. At 9,246,720 bytes/token, Top-2 cannot attain 1.5 tok/s
at the stated physical PI frontier even with perfect non-PI overlap.

Q1 linker map `benchmarks/n64/build/t64_q1.map` is included strictly
as a **different-binary comparator**. The currently present Q1 map
reports **603,112 bytes** of static footprint, versus the stale
**206,848-byte** analytic static-ELF proxy; naively substituting that
difference would reduce shared-Top-2 modeled margin by ~0.378 MiB,
but Q1 statics include Q1-specific arena ownership, so doing so is
**not a validated hybrid correction**. No native T64-CS hybrid map or
hardware high-water measurement is yet available. The current T64-CS
`max_seq_len=512` also needs validation before any 1024–4096-token
attention path is actually deployable.

## Next sequence

1. Add an SD sample digest or chunked trace capture, guarded fixture
   data-integrity checking, verified card capacity, and separate p95/p99
   repeated-run confidence intervals.
2. Physically measure the read-only profile on approved scratch media
   with attributable ROM hash and no competing SD/PI operations.
3. Implement hybrid N64 runtime high-water/arena instrumentation, hard
   heap break, stack canaries, buffer ownership and alias-lifetime proof.
4. Build an Engram lookup replay driven by real n-gram distributions and
   a small cache, measure misses and compute real p99 stall budgets.
5. Match quality of shared KV/Top-1/Top-2 before accepting the tempting
   Top-1 model's PI savings. Preserve existing Mac/WRX80 training queues.

**Limitations:** No physical SD run, no hybrid implementation or new
training run, no full-context hardware attention, no measured energy.

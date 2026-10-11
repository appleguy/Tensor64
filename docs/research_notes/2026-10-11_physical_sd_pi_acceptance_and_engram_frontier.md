# Tensor64 Ultra: hardware-verified microSD latency and PI-large bottleneck

**October 11, 2026 | Physical Nintendo 64 + Expansion Pak + SummerCart64 v2.20.2**

## Decision, quality bounds and reproducibility

**ACCEPTED:** Owner-confirmed console Wi-Fi outlet power cycle established a
genuine CPU reset; a previously staged SD benchmark then produced
**CRC-validated, ROM-build-ID-matching, schema-23 telemetry**, exactly
six complete, read-only, 1000-attempt microSD test profiles, zero
reported failed sector reads, on-media MBR partition geometry, and a
byte-for-byte repeated 4 KiB read.

**ACCEPTED:** After the SD benchmark, the guest reported
`T64BENCH,SC64_AUX_INIT,ready=1`. We cooperatively hot-relaunched an
attributable PI-large calibration ROM with **no AUX warning**, and
obtained a distinct fresh, matching ROM/guest build ID, full schema-17
completion, **24/24 verified PI transfers**, zero reported guard or
checksum failures, and no SC64 PI FIFO flags.

Both independent captures are on the owner's Mac Pro outside the
Git checkout:

- `/Users/tech/Tensor64-physical-captures/i7-sd-20261011-162710-0700/`
- `/Users/tech/Tensor64-physical-captures/i7-pi-attributed-20261011/`

Original `telemetry.sav`, `capture.json`, raw extracted
`telemetry.txt`, SC64 state, ELF association and SHA256s remain
in those separate evidence directories. No raw/private data corpus
or SRAM bytes were committed. Reproducible **derived** JSON is in the
research notes:

- `2026-10-11_sc64_sd_hardware_engram_projection.json`
- `2026-10-11_sc64_pi_large_physical_attributed.json`

Source scripts:

- `experiments/t64_quality/sd_hardware_engram_projection.py`
- `experiments/t64_quality/pi_large_physical_attribution.py`

## Genuine physical SD: six benchmark profiles, 1000 attempts each

Accepted SD ROM:

- guest build ID: `t64rom1:85d0ebbce689b7753a03c8bb`
- ROM SHA256:
  `5dad00fd4b0a9d986df9a2982f2ff58187d388b3fb8809b91535450d9155a588`
- SC64 serial: `SC64A9NQ69`
- 8 MiB RDRAM confirmed
- accepted capture timestamp: 2026-10-11T16:28:21-07:00
- on-media MBR geometry: first LBA 2048, last LBA 250347519,
  sector count 250345472; **not an independently checked SD CSD**
- successful sector reads: **6,000/6,000 timed profile attempts**.
  The two-sector Top-2 profile contains two physical sector commands
  per attempt, not one.

The N64's nominal 46,875,000 CP0 ticks/sec was used to convert
timing results to microseconds. Earlier owner-calibrated count rate
was 46,875,216.6578 ticks/sec, approximately 4.6 ppm higher, too
small to change the displayed three-significant-digit values.

| Actual physical SD workload | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|
| Random RDRAM 512 B | 0.797 | 0.792 | 0.836 | 0.838 |
| Random RDRAM 1 KiB | 0.937 | 0.927 | 1.055 | 1.158 |
| Random RDRAM 2 KiB | 1.101 | 1.079 | 1.232 | 1.388 |
| Random RDRAM 4 KiB | 1.517 | 1.491 | 1.689 | 1.791 |
| Sequential 512 B | 0.713 | 0.712 | 0.724 | 0.725 |
| Two random 512 B (Top-2 simulation) | 1.598 | 1.596 | 1.652 | 1.676 |

Top-2 here means **two back-to-back card sector accesses**,
not a trained Engram layer, neural decode or full SD cache workload.
The end-to-end path includes libcart card commands and transfers to
N64 RDRAM. No card writes, firmware update, card staging into cart
SDRAM, non-default PI timing stress, or forceful filesystem unlock
occurred.

The physical random 512 B mean was `37368 / 46875000` seconds.
The physical two-read mean was `74909 / 46875000` seconds.

## Host replay × physical SD: conditional demand latency

The previous incremental host replay used T64-CS tokenizer-verified,
read-only train and validation uint16 token streams and a sparse
synthetic **dummy-payload** exact-key store. No learned Engram values
or answer-quality improvements are established. Multiply its expected
physical cold-sector fetch count by the *measured* mean random-sector
read cost, 0.79718 ms, as an **illustrative serial demand-access
scenario**, not a native full-token benchmark.

| Validation stream | 256-sector LRU alone | 128 KiB Bloom + 256-sector LRU | One-read/token bigram-first |
|---|---:|---:|---:|
| FineWeb | 1.449 ms/token | 0.300 ms/token | 0.257 ms/token |
| TinyStories | 1.404 ms/token | 0.633 ms/token | 0.451 ms/token |
| Instruction | 1.291 ms/token | 0.363 ms/token | 0.290 ms/token |

On the current tested distribution, demand SD latency is a small
fraction of the 667–1000 ms/token target. However:
- CPU Bloom hashing, LRU maintenance, cache misses, PI/RSP overlap
  and real SD/DRAM arbitration are NOT included.
- The p99 of per-token read count and the p99 of physical card access
  **cannot be multiplied to derive p99 generated-token latency**
  without joint event traces or further validated assumptions.
- The one-read cap drops 11–20% of the otherwise retrievable exact-key
  matches under the prior host replay. No user-visible quality test.
- A learned hashed Engram embedding must not silently use the
  sparse exact-key Bloom filter; its absence semantics differ.

## Physical segmented PI-large transfer and the neural weight bottleneck

Accepted PI-large ROM:

- guest build ID: `t64rom1:e5f8a7298296d079239e3bdb`
- ROM SHA256:
  `33f6ad780f2cbbc68fcc2f7a9548e441fb89c6ce2bc090020f88fb9730e9823b`
- capture timestamp: 2026-10-11T16:31:18-07:00
- schema-17 `cost_primitive_scope=pi_large`
- work boundary:
  `pi_chunk_sequence_issue_to_observed_completion`
- destination: `pi_dma_to_rdram`
- 6 valid samples per size, with both destination modulo-16
  alignments 0 and 8; **24/24 exact signature matches** and 24/24
  `guard_ok=1`.

| PI payload | Median transfer time | Observed decimal transfer rate |
|---|---:|---:|
| 16 KiB | 3.123 ms | 5.247 MB/s |
| 64 KiB | 12.482 ms | 5.250 MB/s |
| 216 KiB | 42.070 ms | 5.257 MB/s |
| 256 KiB | 49.857 ms | 5.258 MB/s |

A previous October 11 PI capture also showed ~5.25 MB/s but
had `rom_telemetry_association.verified=false`: **do not
retroactively count it as an independent attributable replication**.
This newly captured ROM is independently attributed by matching
embedded build IDs. The older **~11.98 MB/s measured optimized
PI primitive frontier** is a different transfer configuration,
not contradicted by the segmented PI-large primitive.
The difference is approximately **2.28×**. Reconcile exact
DMA implementation/chunk boundaries before declaring a new default
hardware ceiling.

### Conditional Top-2 streaming implication

The preexisting T64-CS shared-two-KV-head, Top-2 traffic estimator
predicts **9,246,720 bytes/token** of PI traffic.
If and only if the decoder were forced to use the newly measured
**5.258 MB/s segmented primitive for all those bytes**, its
streaming-only bound would be about **1.76 s/token** or
**0.569 tok/s**, even before CPU/RSP. That is a *hypothetical
implementation-path sensitivity calculation*, **not measured Ultra
inference**.

At the prior faster 11.98 MB/s physical primitive frontier,
the same traffic would need ~772 ms/token, with a best-case
PI-only ceiling ~1.296 tok/s. Even 11.98 MB/s cannot meet
1.5 tok/s while all 9.247 MB/token remain nonresident.
The required PI throughput is 9.247 MB/s for 1.0 tok/s
or 13.870 MB/s for 1.5 tok/s, *before compute*.

Thus the optimization order is:

1. Preserve a physically validated fast DMA path and diagnose
   the ~5.26 versus ~11.98 MB/s separation with matched bytes,
   source alignment, PI timings, destination and verification.
2. Reduce necessary transferred bytes/token through resident
   layer-aware experts, Top-1-vs-Top-2 **quality-gated** training,
   lower-bit or weight tying/fusion, and aggressive pipelined
   CPU/RSP overlap.
3. Integrate a tiny real Engram/SD lookup pilot with bounded RDRAM,
   cheap filtering and **true joint** SD+PI+CPU/RSP measurement.
4. Collect trained MoE router IDs. Existing completed local
   checkpoints checked October 11 were dense and recurrent-only,
   not trained MoE; synthetic routing remains a stress test.
5. Validate end-to-end generated-token p50/p95/p99, correctness,
   qualitative conversational competence, persona and robust
   cold/warm restarts. Never infer token/s from isolated transfer rates.

## Provenance and runtime state

- Physical owner-confirmed N64 power-cycle preceded SD experiment.
- The current console guest is the **attributable pi_large
  calibration ROM**, id `t64rom1:e5f8a7298296d079239e3bdb`,
  which reached terminal DONE and supports cooperative AUX relaunch.
- No LTO-9/tape, active training, raw/private dataset, SD file,
  or concurrent persona/OCR worker file was modified.
- Host-only tests assert stale-source rejection, exact build IDs,
  1000 sample/card-profile success, every PI guard/signature row,
  required guest completion and deterministic projection arithmetic.

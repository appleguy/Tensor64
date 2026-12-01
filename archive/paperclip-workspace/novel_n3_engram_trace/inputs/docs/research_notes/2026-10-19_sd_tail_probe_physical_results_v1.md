# SD tail probe v2: physical results vs frozen predictions (2026-10-19)

**Evidence class:** MEASURED-PHYS (NTSC N64 + Expansion Pak + SC64 `SC64A9NQ69`, read-only SD, under `sc64_session`).
**Run:** 18:34-18:39 PDT, `benchmarks/n64/results/physical-sc64/sd-tail-2026-10-19_183429/run_01/` (private evidence tree;
`capture.json` = parsed + verified telemetry, `guest_usb.log` = raw). Runner `scripts/run_sd_tail_probe_physical.py --timeout 420
--wait-lock 300 --repeats 1`; status `complete_pass`, 0 read errors, console AUX-verified after (`sc64_console_reset.py` 18:40).
**ROM:** `eff62ee188d7bf6fcb37c33f52d812a85d9f5011b6b4129c9ffaf5f34ecebc1f` = source 4bb7efa (task v2) rebuilt at c6fea06 to add the
assertf crash-recovery wrap; the receipt's c752ce60 build was never run. Probe code is otherwise unchanged.
**Setup:** `cart_card_rd_dram` 512 B reads into a static aligned RDRAM buffer, random LBAs in [8192, 524288), PI timing
lat=5 pwd=5 pgs=15 rls=1 for all cases, PI source = cart SDRAM [0x13E00000, 0x13F00000) (timing only, no CRC), 64 KiB chunks,
7,100,000 B per token, CP0 Count at 46.875 MHz.

## Results (ms)

| Case | Metric | n | p50 | p95 | p99 | p99.9 | max |
|---|---|---|---|---|---|---|---|
| RND_512B_100K | read | 100,000 | 0.889 | 0.933 | 0.943 | 1.186 | 1.327 |
| TOKEN_8RND | read | 100,000 | 0.886 | 0.927 | 0.945 | 1.181 | 1.329 |
| TOKEN_8RND | token (8 reads) | 12,500 | 6.930 | 7.176 | 7.299 | 7.556 | 7.782 |
| +PI before | sd_read | 800 | 0.890 | 0.999 | 1.038 | 1.179 | 1.179 |
| +PI before | sd (8 reads) | 100 | 7.113 | 7.366 | 7.460 | 7.536 | 7.536 |
| +PI before | pi (7.1 MB) | 100 | 480.921 | 480.921 | 480.921 | 480.921 | 480.921 |
| +PI before | total | 100 | 488.025 | 488.287 | 488.374 | 488.440 | 488.440 |
| +PI mid-chunk | sd (8 reads) | 100 | 7.092 | 7.425 | 7.494 | 7.606 | 7.606 |
| +PI mid-chunk | pi (7.1 MB) | 100 | 480.914 | 480.914 | 480.914 | 480.914 | 480.914 |
| +PI mid-chunk | total | 100 | 488.025 | 488.374 | 488.462 | 488.509 | 488.509 |

(PI percentiles are histogram-binned, so p50 = max within one bin.)

## Scored against the frozen predictions (`2026-10-19_sd_tail_probe_predictions_v1.md`)

| Prediction (80% interval) | Measured | Verdict |
|---|---|---|
| RND p50 793 us [785, 805] | 889 us | OUTSIDE (+12%) |
| RND p99.9 0.95 ms [0.85, 5.0] | 1.186 ms | inside |
| RND max 8 ms [1.0, 60] | 1.327 ms | inside |
| TOKEN_8RND p50 6.4 ms [6.2, 6.7] | 6.930 ms | OUTSIDE (follows the single-read shift) |
| TOKEN_8RND p99.9 7.5 ms [6.8, 20] | 7.556 ms | inside |
| +PI: SD part p50 within 5% of TOKEN_8RND | +2.6% before, +2.3% mid | inside |
| +PI: PI part p50 within 3% of 7.1 MB at the measured 64 KiB rate | 480.9 ms vs 484.0 ms at the measured pwd=5 rate 13.99 MiB/s (= 14.67 MB/s) | inside (-0.6%) |
| mid-stream total p50 within 2% of before total | 0.0% | inside |
| Fable rule: accept per-token SD if 8 x p99.9(single read) < 30 ms | 8 x 1.284 = 10.3 ms (with PI), 9.5 ms (alone) | ACCEPT |
| T64-codesign points: RND p50 793 us, p99.9 1.1 ms, max 12 ms; token p50 6.4, p99.9 8.5, max 50 ms; PI 50.7 s per 100 tokens | 889 us, 1.19, 1.33; 6.93, 7.56, 7.78; 48.09 s | p50s low by 11-12%; tails pessimistic; my PI point used 14 "MB/s" where the baseline is 14 MiB/s (unit error, -5.1%) |

Score: 6 of the 8 task predictions inside; both misses are the same +12% p50 shift. The Fable rule (a reviewer threshold, not a prediction) accepts.

## Findings

1. **SD tails are tight.** 201,600 random reads with 0 failures, max 1.33 ms, and none of the tens-of-ms stalls (garbage collection) that the
   Fable review allowed for. On this card, read-only, over a 256 MiB LBA span, per-token SD lookup cost is bounded at <= 7.8 ms
   (8 reads), i.e. 1.2% of a 667 ms token. **C1 (Engram rows on SD) passes its hardware tail gate.** One card, one run, so a second
   card or a written card can still behave differently.
2. **SD and PI serialize exactly and add linearly**: total - pi - sd = 0.0 ms at p50. Splitting a chunk to issue reads mid-stream
   costs nothing extra. Schedule SD reads as about 7.1 ms of PI-bus time per token; they cannot overlap the weight stream.
3. **PI at pwd=5 with 64 KiB chunks sustains 14.76 MB/s (14.08 MiB/s)** across 100 tokens x 7.1 MB, matching the isolated 256 KiB
   rate (13.99 MiB/s). 64 KiB chunks pay no measurable setup penalty at this rate.
4. **Single-read p50 is 889 us, not the 793 us baseline** (2026-10-17_sd_measured_v1.md, also PWD=5, 1,000 trials). Cause not
   isolated. Candidates: the wider random LBA span here (card mapping-table misses) or the cached static buffer vs the earlier one.
   For planning, use **0.89 ms/read and 7.1 ms per 8-read token**.
5. **The C1 SD -> cart-SDRAM driver path is broken on hardware.** `sc64_sd_engram_prefetch`, `wait_ready` and `dma_to_rdram` all
   returned 0, but the 0x13F00000 staging bytes were stale (`expected 0000000000000000`, `actual 3BE317C0DD000EEA` at offset 0).
   The write silently did not land. This is consistent with the SC64 ROM write-protect at boot (HIL skill: `cart_card_rd_cart`
   -> FPGA error 0x4000); the driver does not surface that error. Until it is fixed, C1 must read SD straight to RDRAM
   (`cart_card_rd_dram`, the path measured here).
EOF
echo written
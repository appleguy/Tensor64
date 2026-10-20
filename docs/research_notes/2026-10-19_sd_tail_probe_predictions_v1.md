# SD tail probe frozen predictions v1

**Frozen:** 2026-10-19, before implementation/build; not a measurement.

## Task-provided frozen predictions

- RND_512B_100K: p50 793 us [785, 805]; p99.9 0.95 ms [0.85, 5.0]; max 8 ms [1.0, 60].
- TOKEN_8RND: per-token p50 6.4 ms [6.2, 6.7]; p99.9 7.5 ms [6.8, 20].
- TOKEN_8RND_PLUS_PI: SD part distribution within 5% of TOKEN_8RND at p50 (serialization, no interference) ; PI part p50 within 3% of 7.1 MB at the measured streaming rate for 64 KiB chunks; mid-stream variant total = before-variant total within 2% at p50.
- Fable's acceptance rule to evaluate: accept per-token SD if 8 x p99.9(single read) < 30 ms.

## T64-codesign frozen prediction

- T64-codesign (2026-10-19, before implementation/build): RND_512B_100K p50 793 us, p99.9 1.1 ms, max 12 ms; TOKEN_8RND per-token p50 6.4 ms, p99.9 8.5 ms, max 50 ms; for 100 tokens in each PI variant, p50 PI time is about 50.7 s per variant at the prior 14 MB/s 64 KiB streaming baseline, the SD part p50 remains within 5% of 6.4 ms, and the mid-stream total p50 remains within 2% of the before-PI total.

The PI variant count is 100 tokens each: 710,000,000 bytes per variant and approximately 101.4 s combined PI time at the prior baseline. Together with the two 100,000-read SD cases' approximately 158.6 s from the prior p50, this predicts a run below six minutes while keeping a 100-token tail distribution for each PI variant.

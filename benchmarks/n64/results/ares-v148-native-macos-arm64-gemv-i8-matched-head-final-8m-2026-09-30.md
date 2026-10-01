# Matched INT8 GEMV — Ares native macOS/arm64

- Raw log: `benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.log`
- Log SHA-256: `5ff507dd2529655880c1a71ce8d2692ee18e052e7009704790bf355992e073a3`
- ROM SHA-256: `d2ecf44b2568063a983d7f17fc58a6428de130702afcdd7e11f3e0d67f25585f`
- ROM record: `libdragon=e356bf3,gcc=16.2.0,emulog=1,ticks_per_sec=46875000,rdram_bytes=8388608,expansion_pak=1`
- Complete marker: present; Ares cache/memory warnings: 0
- Correctness: 30 shape/pattern records; 0 total mismatches across CPU, RSP, and cached-alias paths against the independent int64 oracle.

Every timing is a guest CP0 Count difference from Ares v148. It is emulator evidence, not N64 silicon calibration.

## Five-sample medians

The RSP command interval includes RSPQ dispatch, weight and activation DMAs, tiled compute, output DMA, and synchronization. The invocation interval also includes activation cache invalidation and int8→int16 preparation. Widening the full weight matrix to int16 is setup work outside both intervals.

| Shape (rows × K) | MACs | CPU INT8 uncached (ticks/ms) | CPU INT8 cached alias (ticks/ms) | RSP command + sync (ticks/ms) | RSP invocation (ticks/ms) | CPU/RSP invocation |
|---|---:|---:|---:|---:|---:|---:|
| projection_64 (64 × 64) | 4,096 | 31,075 (0.663) | 35,014 (0.747) | 11,707 (0.250) | 12,005 (0.256) | 2.59× |
| qkv_128 (384 × 128) | 49,152 | 370,976 (7.914) | 416,954 (8.895) | 95,819 (2.044) | 96,292 (2.054) | 3.85× |
| ffn_expand_128 (512 × 128) | 65,536 | 494,726 (10.554) | 554,617 (11.832) | 126,999 (2.709) | 127,473 (2.719) | 3.88× |
| ffn_contract_128 (128 × 512) | 65,536 | 492,685 (10.511) | 553,277 (11.803) | 105,481 (2.250) | 107,010 (2.283) | 4.60× |
| projection_256 (256 × 256) | 65,536 | 493,132 (10.520) | 552,114 (11.778) | 112,616 (2.402) | 113,442 (2.420) | 4.35× |
| lm_head_8k_256 (8,192 × 256) | 2,097,152 | 15,773,781 (336.507) | 17,618,923 (375.870) | 3,568,971 (76.138) | 3,569,797 (76.156) | 4.42× |

Across these shapes, the INT8 uncached CPU path is 2.59×–4.60× the RSP invocation interval. This only compares these implementation paths under Ares; it is not a physical speedup claim.

## Other CPU paths

| Shape | INT16 scalar uncached | INT16 scalar cached alias | INT16 unroll-4 uncached | INT16 unroll-4 cached alias |
|---|---:|---:|---:|---:|
| projection_64 | 31,118 | 44,161 | 47,513 | 29,630 |
| qkv_128 | 370,478 | 481,566 | 563,646 | 439,873 |
| ffn_expand_128 | 493,934 | 641,434 | 751,420 | 589,806 |
| ffn_contract_128 | 492,407 | 651,946 | 747,388 | 594,617 |
| projection_256 | 493,003 | 643,222 | 748,691 | 592,817 |
| lm_head_8k_256 | 15,769,644 | 20,570,539 | 23,947,737 | 18,777,329 |

The 8K INT8 head uses 32 commands of 256 rows, matching the INT4 head schedule in this capture.

## Scope and limits

- Guest memory reported by libdragon: `8388608` bytes; Expansion Pak detected: `1`. The 8K vocabulary head requires the 8 MiB configuration. The ROM checks the Expansion Pak and skips that shape on 4 MiB systems.
- The implementation stores signed INT8 fixtures, widens the full weight matrix to int16 for the RSP, then processes 2 KiB weight tiles. Large output shapes may use multiple RSPQ commands. This does not benchmark packed INT4 and does not model the final weight format.
- Cached-alias CPU buffers are invalidated at uncached/cached ownership changes. Their timing is an Ares cache-path observation, not a recommendation about physical N64 cache policy.
- There is no trained model, complete layer, tokenizer, attention/convolution schedule, PI streaming overlap, or physical N64+SummerCart64 run in this result. Do not infer tokens/s or architecture quality from GEMV alone.
- Ares recorded no cache-coherency or memory-expansion warnings in this capture.

## Reproduce the report

```sh
python3 benchmarks/n64/summarize_gemv.py \
  benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.log \
  --rom benchmarks/n64/results/tensor64-bench-gemv-matched-head-final-8m-2026-09-30.z64 \
  --output <report-path>.md
```

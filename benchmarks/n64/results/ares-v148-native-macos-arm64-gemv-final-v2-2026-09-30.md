# Matched INT8 GEMV — Ares native macOS/arm64

- Raw log: `benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.log`
- Log SHA-256: `484a155c0c878aa1c0cd3eae2de6658ce9b2dd55a22b3e46fe63729eba33e953`
- ROM SHA-256: `9977f140aeda4d51d2a005b47fed8270b885dfdb445f447e6f840b8a8e81b2f4`
- ROM record: `libdragon=e356bf3,gcc=16.2.0,emulog=1,ticks_per_sec=46875000,rdram_bytes=8388608,expansion_pak=1`
- Complete marker: present; Ares cache/memory warnings: 0
- Correctness: 30 shape/pattern records; 0 total mismatches across CPU, RSP, and cached-alias paths against the independent int64 oracle.

Every timing is a guest CP0 Count difference from Ares v148. It is emulator evidence, not N64 silicon calibration.

## Five-sample medians

The RSP command interval includes RSPQ dispatch, weight and activation DMAs, tiled compute, output DMA, and synchronization. The invocation interval also includes activation cache invalidation and int8→int16 preparation. Widening the full weight matrix to int16 is setup work outside both intervals.

| Shape (rows × K) | MACs | CPU INT8 uncached (ticks/ms) | CPU INT8 cached alias (ticks/ms) | RSP command + sync (ticks/ms) | RSP invocation (ticks/ms) | CPU/RSP invocation |
|---|---:|---:|---:|---:|---:|---:|
| projection_64 (64 × 64) | 4,096 | 31,098 (0.663) | 34,674 (0.740) | 11,354 (0.242) | 11,626 (0.248) | 2.67× |
| qkv_128 (384 × 128) | 49,152 | 371,139 (7.918) | 416,954 (8.895) | 95,457 (2.036) | 95,905 (2.046) | 3.87× |
| ffn_expand_128 (512 × 128) | 65,536 | 494,795 (10.556) | 554,530 (11.830) | 126,718 (2.703) | 127,166 (2.713) | 3.89× |
| ffn_contract_128 (128 × 512) | 65,536 | 492,692 (10.511) | 553,234 (11.802) | 105,220 (2.245) | 106,772 (2.278) | 4.61× |
| projection_256 (256 × 256) | 65,536 | 493,359 (10.525) | 552,114 (11.778) | 112,380 (2.397) | 113,228 (2.416) | 4.36× |
| lm_head_8k_256 (8,192 × 256) | 2,097,152 | 15,775,284 (336.539) | 17,618,218 (375.855) | 3,541,829 (75.559) | 3,542,633 (75.576) | 4.45× |

Across these shapes, the INT8 uncached CPU path is 2.67×–4.61× the RSP invocation interval. This only compares these implementation paths under Ares; it is not a physical speedup claim.

## Other CPU paths

| Shape | INT16 scalar uncached | INT16 scalar cached alias | INT16 unroll-4 uncached | INT16 unroll-4 cached alias |
|---|---:|---:|---:|---:|
| projection_64 | 31,045 | 44,247 | 47,416 | 29,629 |
| qkv_128 | 370,406 | 481,539 | 563,614 | 440,571 |
| ffn_expand_128 | 493,862 | 641,407 | 751,394 | 589,851 |
| ffn_contract_128 | 492,395 | 651,943 | 747,295 | 594,662 |
| projection_256 | 492,971 | 643,219 | 748,706 | 592,862 |
| lm_head_8k_256 | 15,770,772 | 20,568,984 | 23,949,447 | 18,778,408 |

## Scope and limits

- Guest memory reported by libdragon: `8388608` bytes; Expansion Pak detected: `1`. The 8K vocabulary head requires the 8 MiB configuration. The ROM checks the Expansion Pak and skips that shape on 4 MiB systems.
- The implementation stores signed INT8 fixtures, widens the full weight matrix to int16 for the RSP, then processes 2 KiB weight tiles in one RSPQ command. This does not benchmark packed INT4 and does not model the final weight format.
- Cached-alias CPU buffers are invalidated at uncached/cached ownership changes. Their timing is an Ares cache-path observation, not a recommendation about physical N64 cache policy.
- There is no trained model, complete layer, tokenizer, attention/convolution schedule, PI streaming overlap, or physical N64+SummerCart64 run in this result. Do not infer tokens/s or architecture quality from GEMV alone.
- Ares recorded no cache-coherency or memory-expansion warnings in this capture.

## Reproduce the report

```sh
python3 benchmarks/n64/summarize_gemv.py \
  benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.log \
  --rom benchmarks/n64/tensor64_bench.z64 \
  --output benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.md
```

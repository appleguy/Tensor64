# Ares native macOS/arm64 benchmark summary

- Raw log: `benchmarks/n64/results/ares-v148-native-macos-arm64-2026-09-30.log`
- SHA-256: `29685fd5b0a0e33fc9e69dc2d381df39e44512f5d31bddabc349345f64b428a8`
- Start record: `libdragon=e356bf3,gcc=16.2.0,emulog=1,ticks_per_sec=46875000`
- Complete marker: present

## CPU INT8 dot

Each sample performs exactly 65,536 distinct signed INT8 MACs; smaller N values use disjoint data slices.

| N | Repeats | Samples | Median guest ticks | Guest-counter ms | MAC/s |
|---:|---:|---:|---:|---:|---:|
| 256 | 256 | 5 | 3,120,584 | 66.572 | 984,431 |
| 1024 | 64 | 5 | 3,119,077 | 66.540 | 984,907 |
| 4096 | 16 | 5 | 3,118,593 | 66.530 | 985,060 |
| 16384 | 4 | 5 | 3,118,515 | 66.528 | 985,084 |
| 65536 | 1 | 5 | 3,118,496 | 66.528 | 985,090 |

## RSP transform proxy

The timed RSP interval covers compute after inputs are loaded; CPU timing covers its FP32 transform loop.

| Workload | MACs/sample | Samples | Median guest ticks | Guest-counter ms |
|---|---:|---:|---:|---:|
| CPU_F32_MATVEC | 32,768 | 5 | 423,620 | 9.037 |
| RSP_Q16_MATVEC | 32,768 | 5 | 71,454 | 1.524 |

Transform correctness records: `[['RSP_Q16_MATVEC', '1', '0']]`; sanity: `[['1']]`.

## RSPQ DMA to/from DMEM

These intervals include RSPQ dispatch and `rspq_wait()` synchronization; they are not isolated raw DMA latency.

| Direction | Bytes | Samples | Median guest ticks | Guest-counter ms |
|---|---:|---:|---:|---:|
| RSP_DMA_TO_DMEM | 32 | 5 | 1,527 | 0.033 |
| RSP_DMA_TO_DMEM | 128 | 5 | 1,485 | 0.032 |
| RSP_DMA_TO_DMEM | 512 | 5 | 1,506 | 0.032 |
| RSP_DMA_TO_RDRAM | 32 | 5 | 1,463 | 0.031 |
| RSP_DMA_TO_RDRAM | 128 | 5 | 1,484 | 0.032 |
| RSP_DMA_TO_RDRAM | 512 | 5 | 1,506 | 0.032 |

## PI ROM-to-RDRAM reads

| Bytes | Samples | Median guest ticks | Guest-counter ms | MB/s decimal | MiB/s |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 5 | 36,981 | 0.789 | 5.192 | 4.951 |
| 16,384 | 5 | 146,402 | 3.123 | 5.246 | 5.003 |
| 65,536 | 5 | 584,085 | 12.460 | 5.260 | 5.016 |
| 163,840 | 5 | 1,459,460 | 31.135 | 5.262 | 5.018 |
| 262,144 | 5 | 2,334,849 | 49.810 | 5.263 | 5.019 |
| 1,048,576 | 1 | 9,337,881 | 199.208 | 5.264 | 5.020 |

**Interpretation:** guest counters in Ares v148 on native macOS/arm64; not physical N64 timing. PI and RSPQ results do not include concurrent CPU/RSP/PI contention. No tokens/s prediction follows from these primitive measurements.

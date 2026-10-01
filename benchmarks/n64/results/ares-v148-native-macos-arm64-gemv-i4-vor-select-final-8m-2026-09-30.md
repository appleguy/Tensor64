# Packed INT4 GEMV decoder candidate — Ares native macOS/arm64

**Historical capture; superseded for the 8K head comparison.** This log runs the INT4 head as 32 commands of 256 rows but the INT8 head as one command. The head ratio is not comparable. Use the [corrected matched-head report](ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.md) for current comparisons. The five smaller shape comparisons below remain same-run controls.

- Raw log: `benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-vor-select-final-8m-2026-09-30.log`
- Log SHA-256: `ca4b3ec100c3a765aa9035f05d8e53c87c4f53225409ef8aecd78c4c7e7df2f3`
- ROM SHA-256: `4b2b8ab4afe270e7da02191dc95f5fc8855c8edc6fab531326694433007562dc`
- ROM record: `libdragon=e356bf3,gcc=16.2.0,emulog=1,ticks_per_sec=46875000,rdram_bytes=8388608,expansion_pak=1`
- Complete marker: present; Ares cache/memory warnings: 0
- INT4 correctness: 30 shape/pattern records; 0 total CPU/RSP mismatches against the independent int64 oracle.
- Memory: `8388608` bytes; Expansion Pak detected: `1`.

Every timing is guest CP0 Count time in Ares v148, not physical N64 calibration. The signed format is two's-complement INT4 (−8…7), lower input column in the low nibble; activations are signed INT8 widened to INT16; accumulation is int32 with no saturation.

## Five-sample medians

The CPU packed path includes scalar nibble extraction during GEMV. The RSP loads each four-byte/eight-weight group with scalar GPR extraction and eight `mtc2` lane writes, then sign-extends the raw nibble lanes with `VOR`, `VLT`, and `VMRG` before the 16-bit vector multiply. Its invocation includes activation invalidation/preparation, packed-weight and activation DMA, output DMA, command dispatch, and synchronization. Per-row scales are not applied yet.

| Shape (rows × K) | MACs | CPU packed INT4 (ticks/ms) | RSP packed INT4 invocation (ticks/ms) | Same-run widened-INT8 RSP invocation | INT4/INT8 RSP ticks |
|---|---:|---:|---:|---:|---:|
| projection_64 (64 × 64) | 4,096 | 55,674 (1.188) | 25,021 (0.534) | 11,794 (0.252) | 2.12× |
| qkv_128 (384 × 128) | 49,152 | 665,534 (14.198) | 260,891 (5.566) | 96,020 (2.048) | 2.72× |
| ffn_expand_128 (512 × 128) | 65,536 | 886,951 (18.922) | 347,361 (7.410) | 127,233 (2.714) | 2.73× |
| ffn_contract_128 (128 × 512) | 65,536 | 885,847 (18.898) | 324,856 (6.930) | 106,795 (2.278) | 3.04× |
| projection_256 (256 × 256) | 65,536 | 886,358 (18.909) | 331,985 (7.082) | 113,202 (2.415) | 2.93× |
| lm_head_8k_256 (8,192 × 256) | 2,097,152 | 28,347,560 (604.748) | 10,591,764 (225.958) | 3,542,645 (75.576) | not comparable |

For the five smaller shapes with an INT8 same-run measurement and matching command schedule, the packed INT4 RSP path is 2.12×–3.04× slower in Ares despite transferring half as many weight bytes. The head values are shown for provenance but must not be ratioed because their command schedules differ. A separate 4 MiB capture of this decoder had about 1.4–1.8% lower medians on shared shapes than the initial scalar decoder capture; this small cross-run change is not a paired measurement. No further decoder tuning is planned before scale and block measurements.

The 8K×256 INT4 head contains 1,048,576 packed weight bytes and takes 10,591,764 guest ticks (225.958 ms). It is split into 32 commands of 256 rows because one full-head command exceeded Ares/libdragon's RSP wait bound. The INT8 head in this historical capture uses one command, so the 3,542,645-tick result is not a like-for-like comparison. Every segmented INT4 output sample passed the int64 oracle.

## Memory scope and limits

- This Ares run reports 8388608 bytes RDRAM and Expansion Pak `1`. The packed 8K head occupies 1 MiB; the measurement establishes that this benchmark allocation fits this emulator configuration, not full-model residency or physical hardware performance.
- Packed tiles are 512 bytes for the same logical row tiles that were 2 KiB after INT8→INT16 expansion. The current RSP `.data` image is 3,712/4,096 bytes, including its 2 KiB weight scratch, 1 KiB activation, and 64-byte output area; it leaves 384 bytes.
- This is an unscaled GEMV primitive: no row/group scales, SwiGLU, quantized activation between projections, or complete FFN block. It does not settle quantization error or model quality.
- Ares recorded no cache-coherency or memory-expansion warnings in this run. Do not interpret guest-counter ratios as silicon performance.

The original ROM binary for this historical capture was not retained as a separate file. Its recorded SHA-256 remains above; use the corrected matched-head capture and its preserved ROM image for reproducible comparisons.

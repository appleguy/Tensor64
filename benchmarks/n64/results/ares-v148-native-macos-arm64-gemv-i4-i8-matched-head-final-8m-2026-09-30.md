# Packed INT4 GEMV decoder candidate — Ares native macOS/arm64

- Raw log: `benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.log`
- Log SHA-256: `5ff507dd2529655880c1a71ce8d2692ee18e052e7009704790bf355992e073a3`
- ROM SHA-256: `d2ecf44b2568063a983d7f17fc58a6428de130702afcdd7e11f3e0d67f25585f`
- ROM record: `libdragon=e356bf3,gcc=16.2.0,emulog=1,ticks_per_sec=46875000,rdram_bytes=8388608,expansion_pak=1`
- Complete marker: present; Ares cache/memory warnings: 0
- INT4 correctness: 30 shape/pattern records; 0 total CPU/RSP mismatches against the independent int64 oracle.
- Memory: `8388608` bytes; Expansion Pak detected: `1`.

Every timing is guest CP0 Count time in Ares v148, not physical N64 calibration. The signed format is two's-complement INT4 (−8…7), lower input column in the low nibble; activations are signed INT8 widened to INT16; accumulation is int32 with no saturation.

## Five-sample medians

The CPU packed path includes scalar nibble extraction during GEMV. The RSP loads each four-byte/eight-weight group with scalar GPR extraction and eight `mtc2` lane writes, then sign-extends the raw nibble lanes with `VOR`, `VLT`, and `VMRG` before the 16-bit vector multiply. Its invocation includes activation invalidation/preparation, packed-weight and activation DMA, output DMA, command dispatch, and synchronization. Per-row scales are not applied yet.

| Shape (rows × K) | MACs | CPU packed INT4 (ticks/ms) | RSP packed INT4 invocation (ticks/ms) | Same-run widened-INT8 RSP invocation | INT4/INT8 RSP ticks |
|---|---:|---:|---:|---:|---:|
| projection_64 (64 × 64) | 4,096 | 55,699 (1.188) | 24,997 (0.533) | 12,005 (0.256) | 2.08× |
| qkv_128 (384 × 128) | 49,152 | 665,653 (14.201) | 260,887 (5.566) | 96,292 (2.054) | 2.71× |
| ffn_expand_128 (512 × 128) | 65,536 | 887,610 (18.936) | 347,316 (7.409) | 127,473 (2.719) | 2.72× |
| ffn_contract_128 (128 × 512) | 65,536 | 885,917 (18.900) | 324,834 (6.930) | 107,010 (2.283) | 3.04× |
| projection_256 (256 × 256) | 65,536 | 886,364 (18.909) | 331,996 (7.083) | 113,442 (2.420) | 2.93× |
| lm_head_8k_256 (8,192 × 256) | 2,097,152 | 28,353,187 (604.868) | 10,591,890 (225.960) | 3,569,797 (76.156) | 2.97× |

For comparable shapes with an INT8 same-run measurement, the packed INT4 RSP path is 2.08×–3.04× slower in Ares despite transferring half as many weight bytes. A separate 4 MiB capture of this decoder had about 1.4–1.8% lower medians on shared shapes than the initial scalar decoder capture; this small cross-run change is not a paired measurement. No further decoder tuning is planned before scale and block measurements.

The 8K×256 INT4 head contains 1,048,576 packed weight bytes and takes 10,591,890 guest ticks (225.960 ms). Both head paths use 32 commands of 256 rows; the segmented output samples passed the int64 oracle.

## Memory scope and limits

- This Ares run reports 8388608 bytes RDRAM and Expansion Pak `1`. The packed 8K head occupies 1 MiB; the measurement establishes that this benchmark allocation fits this emulator configuration, not full-model residency or physical hardware performance.
- Packed tiles are 512 bytes for the same logical row tiles that were 2 KiB after INT8→INT16 expansion. The current RSP `.data` image is 3,712/4,096 bytes, including its 2 KiB weight scratch, 1 KiB activation, and 64-byte output area; it leaves 384 bytes.
- This is an unscaled GEMV primitive: no row/group scales, SwiGLU, quantized activation between projections, or complete FFN block. It does not settle quantization error or model quality.
- Ares recorded no cache-coherency or memory-expansion warnings in this run. Do not interpret guest-counter ratios as silicon performance.

## Reproduce the report

```sh
python3 benchmarks/n64/summarize_gemv_i4.py benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.log \
  --rom benchmarks/n64/results/tensor64-bench-gemv-matched-head-final-8m-2026-09-30.z64 \
  --output <report-path>.md
```

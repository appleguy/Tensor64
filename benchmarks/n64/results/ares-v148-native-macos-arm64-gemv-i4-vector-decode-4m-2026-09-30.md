# Packed INT4 GEMV prototype — Ares native macOS/arm64

- Raw log: `benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-vector-decode-4m-2026-09-30.log`
- Log SHA-256: `3e5fc36db2c3589161fc6436048137ffa12d81e2d2b7de044ca5b98560834d39`
- ROM SHA-256: `4c10a573c99d5dde801a00514a56efe610d39602c8ad3ccd59b9092d02f9c922`
- ROM record: `libdragon=e356bf3,gcc=16.2.0,emulog=1,ticks_per_sec=46875000,rdram_bytes=4194304,expansion_pak=0`
- Complete marker: present; Ares cache/memory warnings: 0
- INT4 correctness: 30 shape/pattern records; 47680 total CPU/RSP mismatches against the independent int64 oracle.
- Memory: `4194304` bytes; Expansion Pak detected: `0`.

Every timing is guest CP0 Count time in Ares v148, not physical N64 calibration. The signed format is two's-complement INT4 (−8…7), lower input column in the low nibble; activations are signed INT8 widened to INT16; accumulation is int32 with no saturation.

## Five-sample medians

The CPU packed path includes scalar nibble extraction during GEMV. The RSP unpacks each four-byte/eight-weight group through scalar GPR extraction and eight `mtc2` lane writes, then uses the 16-bit vector multiplier. Its invocation includes activation invalidation/preparation, packed-weight and activation DMA, output DMA, command dispatch, and synchronization. Per-row scales are not applied yet.

| Shape (rows × K) | MACs | CPU packed INT4 (ticks/ms) | RSP packed INT4 invocation (ticks/ms) | Same-run widened-INT8 RSP invocation | INT4/INT8 RSP ticks |
|---|---:|---:|---:|---:|---:|
| projection_64 (64 × 64) | 4,096 | 55,674 (1.188) | 24,614 (0.525) | 11,816 (0.252) | 2.08× |
| qkv_128 (384 × 128) | 49,152 | 665,532 (14.198) | 255,730 (5.456) | 96,000 (2.048) | 2.66× |
| ffn_expand_128 (512 × 128) | 65,536 | 886,812 (18.919) | 340,438 (7.263) | 127,191 (2.713) | 2.68× |
| ffn_contract_128 (128 × 512) | 65,536 | 885,806 (18.897) | 318,536 (6.795) | 106,726 (2.277) | 2.98× |
| projection_256 (256 × 256) | 65,536 | 886,232 (18.906) | 325,464 (6.943) | 113,181 (2.415) | 2.88× |
| lm_head_8k_256 (8,192 × 256) | 2,097,152 | 28,347,560 (604.748) | 10,382,235 (221.488) | skipped on 4 MiB | — |

For shapes with an INT8 same-run measurement, the packed INT4 RSP path is 2.08×–2.98× slower in Ares despite transferring half as many weight bytes. The scalar unpack/field-placement instructions dominate this prototype; its performance is not a lower bound for a vectorized unpacker.
The 8K×256 INT4 head contains 1,048,576 packed weight bytes and takes 10,382,235 guest ticks (221.488 ms) in this 4 MiB run. It is split into 32 commands of 256 rows because one full-head command exceeded Ares/libdragon's 200 ms RSP wait bound. Every segmented output sample passed the int64 oracle.

## 4 MiB scope and limits

- This Ares run reports exactly 4 MiB RDRAM and no Expansion Pak. The 8K INT8 head is intentionally skipped, while the packed INT4 8K head completes. This demonstrates that the current benchmark's packed head working set fits the emulator's 4 MiB map; it does not establish full-model memory fit or physical hardware performance.
- Packed tiles are 512 bytes for the same logical row tiles that were 2 KiB after INT8→INT16 expansion. The current RSP `.data` image remains 3,680/4,096 bytes, including its 2 KiB weight scratch, 1 KiB activation, and 64-byte output area; it leaves 416 bytes for any layout changes.
- This is an unscaled GEMV primitive: no row/group scales, SwiGLU, quantized activation between projections, or complete FFN block. It does not settle quantization error or model quality.
- Ares recorded no cache-coherency or memory-expansion warnings in this run. Do not interpret guest-counter ratios as silicon performance.

## Reproduce the report

```sh
python3 benchmarks/n64/summarize_gemv_i4.py benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-vector-decode-4m-2026-09-30.log \
  --rom benchmarks/n64/tensor64_bench.z64 \
  --output benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-4m-2026-09-30.md
```

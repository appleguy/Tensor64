# Packed INT4 GEMV decoder candidate — Ares native macOS/arm64

- Raw log: `benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-2026-09-30.log`
- Log SHA-256: `cae9414d7ec89553f08d12b213052eb189c3fed15421b3c49f7d935ba5b5d581`
- ROM SHA-256: `47f6f2f470ca96084c2c1e13c557e2000a50fcb5dac15b297a3b2bee3d948b87`
- ROM record: `libdragon=e356bf3,gcc=16.2.0,emulog=1,ticks_per_sec=46875000,rdram_bytes=8388608,expansion_pak=1`
- Complete marker: present; Ares cache/memory warnings: 0
- INT4 correctness: 30 shape/pattern records; 0 total CPU/RSP mismatches against the independent int64 oracle.
- Memory: `8388608` bytes; Expansion Pak detected: `1`.

Every timing is guest CP0 Count time in Ares v148, not physical N64 calibration. The signed format is two's-complement INT4 (−8…7), lower input column in the low nibble; activations are signed INT8 widened to INT16; accumulation is int32 with no saturation.

## Five-sample medians

The CPU packed path includes scalar nibble extraction during GEMV. The RSP loads each four-byte/eight-weight group with scalar GPR extraction and eight `mtc2` lane writes, then sign-extends the raw nibble lanes with `VOR`, `VLT`, and `VMRG` before the 16-bit vector multiply. Its invocation includes activation invalidation/preparation, packed-weight and activation DMA, output DMA, command dispatch, and synchronization. Per-row scales are not applied yet.

| Shape (rows × K) | MACs | CPU packed INT4 (ticks/ms) | RSP packed INT4 invocation (ticks/ms) | Same-run widened-INT8 RSP invocation | INT4/INT8 RSP ticks |
|---|---:|---:|---:|---:|---:|
| projection_64 (64 × 64) | 4,096 | 55,698 (1.188) | 25,379 (0.541) | 12,059 (0.257) | 2.10× |
| qkv_128 (384 × 128) | 49,152 | 665,660 (14.201) | 261,042 (5.569) | 96,371 (2.056) | 2.71× |
| ffn_expand_128 (512 × 128) | 65,536 | 887,312 (18.929) | 347,515 (7.414) | 127,572 (2.722) | 2.72× |
| ffn_contract_128 (128 × 512) | 65,536 | 885,684 (18.895) | 325,005 (6.933) | 107,106 (2.285) | 3.03× |
| projection_256 (256 × 256) | 65,536 | 886,669 (18.916) | 332,151 (7.086) | 113,541 (2.422) | 2.93× |
| lm_head_8k_256 (8,192 × 256) | 2,097,152 | 28,349,705 (604.794) | 10,591,834 (225.959) | 3,569,982 (76.160) | 2.97× |

For shapes with an INT8 same-run measurement, the packed INT4 RSP path is 2.10×–3.03× slower in Ares despite transferring half as many weight bytes. A separate 4 MiB capture of this decoder had about 1.4–1.8% lower medians on shared shapes than the initial scalar decoder capture; this small cross-run change is not a paired measurement. No further decoder tuning is planned before scale and block measurements.

The 8K×256 INT4 head contains 1,048,576 packed weight bytes and takes 10,591,834 guest ticks (225.959 ms). It is split into 32 commands of 256 rows because one full-head command exceeded Ares/libdragon's RSP wait bound. The same-run INT8 head uses the same segmentation. Every segmented output sample passed the int64 oracle.

## Memory scope and limits

- This Ares run reports 8388608 bytes RDRAM and Expansion Pak `1`. The packed 8K head occupies 1 MiB; the measurement establishes that this benchmark allocation fits this emulator configuration, not full-model residency or physical hardware performance.
- Packed tiles are 512 bytes for the same logical row tiles that were 2 KiB after INT8→INT16 expansion. The current RSP `.data` image is 3,712/4,096 bytes, including its 2 KiB weight scratch, 1 KiB activation, and 64-byte output area; it leaves 384 bytes.
- This is an unscaled GEMV primitive: no row/group scales, SwiGLU, quantized activation between projections, or complete FFN block. It does not settle quantization error or model quality.
- Ares recorded no cache-coherency or memory-expansion warnings in this run. Do not interpret guest-counter ratios as silicon performance.

## Reproduce the report

```sh
python3 benchmarks/n64/summarize_gemv_i4.py benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-2026-09-30.log \
  --rom benchmarks/n64/tensor64_bench.z64 \
  --output <report-path>.md
```

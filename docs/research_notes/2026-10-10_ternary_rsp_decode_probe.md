# Native ternary RSP decode: five trits vs two bits

**Date:** 2026-10-10
**Lane:** H hardware execution, following BitNet research
**Status:** Isolated RSP overlay built and **Ares functional evidence accepted**; physical N64 **not yet measured**.
**Background:** [BitNet ternary research](2026-10-10_bitnet_ternary_simd.md)

## Why a separate benchmark?

The existing codesign packed-format probes convert base3 and 2-bit formats to INT4 before calling RSP GEMV. They therefore do not measure the relative cost of decoding packed ternary codes on the RSP. This new overlay decodes its own packed weights and computes an exact integer output using eight signed16 RSP lanes as output rows.

It deliberately does *not* change existing production GEMV kernels, simulator coefficients, quality training, or the existing calibration schemas.

Both modes use the same 8-row by 40-column matrix and INT8 activations in [-127,127]. Five-trit weights use 64 bytes, two-bit weights use 80 bytes. Values are ternary {-1,0,+1} with packed digit **w+1**: 0 denotes -1, 1 denotes 0, 2 denotes +1. This differs from the historical codesign_probe.c ternary encoding; do not interchange bitstreams. Two-bit digit 3 remains unused. Base3 has a static 243-entry × 16-bit LUT (486 B).

Packed bytes are group-major: each group stores one byte per output row. For every input column, a scalar RSP decoder writes eight signed 16-bit weights into a DMEM lane vector. The VU performs VLT/VMRG/VGE/VMRG/VADD/VSUB without vector multiplication. Long GEMV must tile partial sums because signed16 VADD/VSUB saturate. K=40 in this probe bounds each raw dot to 5,080.

Preload performs weight and activation SP DMA **from RDRAM**, compute executes the same K=40 GEMV 128 times entirely from resident DMEM, and store performs output DMA. Five independent samples for each mode are recorded; an empty RSP command is also timed. The CPU observes submission-to-drain with CP0 Count: it does **not** measure intrinsic RSP instruction cycles. This test does **not** stream from cartridge PI, nor does it include end-to-end token latency.

## Reproduction

From the repository root:

~~~sh
python3 -m unittest codesign.tests.test_ternary_rsp_probe -v
cd benchmarks/n64
N64_INST="$HOME/.local/share/n64-toolchain" \
PATH="$HOME/.local/share/n64-toolchain/bin:$PATH" \
make -j4 BUILD_DIR=build_ternary_probe \
  MODEL_HARDWARE_TELEMETRY=1 MODEL_TERNARY_RSP_PROBE=1 \
  ROM_TARGET=ternary_rsp_probe ternary_rsp_probe.z64
~~~

Optional Ares functional check, distinct from real hardware measurements:

~~~sh
./tools/run_ares_mac.sh "$PWD/ternary_rsp_probe.z64" \
    ternary_rsp_smoke 120 --wait-sram-done
python3 extract_hardware_telemetry.py \
    /tmp/ares_runs/ternary_rsp_smoke/ternary_rsp_smoke.ram \
    -o /tmp/ternary_rsp_smoke.txt
~~~

Extractor schema 20 is fail-closed: it requires 10 unique rows (five samples per mode), packed-byte and shape consistency, positive timing fields, two passing oracle sets with checksum **573**, CRC-valid SRAM and terminal success status. The command ABI must use a **12-byte preload declaration** because three 32-bit arguments are sent. Declaring 16 bytes caused the first Ares run to wedge the RSPQ parser; correction verified in subsequent smoke.

## Ares-only result

Accepted Ares capture: **t64_ternary_rsp_smoke_fix1_20261010**, T64HW02 DONE, schema 20, CRC32 **9eddb1b2**, payload **2,468 bytes**, sequence **1**, all numerical mismatches **zero**.

| Format | Packed weight bytes | Compute ticks for 128 repetitions, samples 0..4 | Median ticks |
| --- | ---: | --- | ---: |
| Five-trit base3 | 64 | 708466, 708544, 708433, 708496, 708450 | **708466** |
| Two-bit | 80 | 555990, 556019, 555995, 556011, 555998 | **555998** |

The *emulator-only* compute ratio is about **1.274**, with 5-trit decoding 27.4% slower than 2-bit despite using 20% fewer bytes. These numbers are **not physical N64 timings**, must not be mixed with physical calibration, and are **not evidence that optimized base3 necessarily loses**. The baseline redundantly performs eight scalar LUT lookups per column and scalar lane staging. It illustrates the importance of total unpack instruction cost.

At the measured physical PI rate of approximately 11.98 MB/s, 16 fewer bytes theoretically save about 1.34 microseconds of serial cartridge transfer per 320-weight tile. This is only a bandwidth roofline, not a measured latency or prediction when pipelining and DMA are involved.

## Provenance, storage, and queued physical work

The raw emulator ROM, SRAM, extraction, and logs are preserved off-Git in the Tensor64 private store.
Private evidence directory: /Volumes/NVM/Tensor64-Private/working/codesign-results/ternary-rsp/ares-20261010-fix1 . The manifest.json in that directory records full SHA-256 values for each preserved binary/text artifact. Only source, tests, documentation, and aggregate evidence belong in GitHub. Emulator measurements do not become physical measurements even when the guest uses CP0 Count.

Before a physical run, read docs/CODESIGN_EXECUTION_CURSOR.md. Current serialized console priority is U11 freeze, U12 held-out captures, U13 residual analysis. **Do not preempt these or upload an unapproved ROM.** When the console is free, use the standard verified SC64 deploy and 32 KiB SRAM capture workflow, pin ROM/source hashes, forbid AUX/SRAM activity in timed windows, and collect at least three full physical captures. Require full output agreement for both formats; separately report preload, compute and end-to-end PI + SP-DMA + RSP behavior.

Next kernel improvements: eliminate the redundant 5-trit LUT lookup for each of five columns by caching five 2-bit decoded digits per row, compare pre-expanded vector buffers, change register layouts to reduce scalar staging, and extend K=128/256 with verified wider accumulation. Keep 2-bit packed baseline and numerical oracle in every comparison.

**Changed files:** benchmarks/n64/rsp/rsp_ternary_decode_probe.S, benchmarks/n64/rsp/ternary_base3_table.inc, benchmarks/n64/ternary_rsp_probe.c, benchmarks/n64/ternary_rsp_probe.h, benchmarks/n64/Makefile, benchmarks/n64/bench.c, benchmarks/n64/extract_hardware_telemetry.py, codesign/tests/test_ternary_rsp_probe.py.

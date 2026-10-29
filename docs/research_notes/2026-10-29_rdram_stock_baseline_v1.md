# Read-only stock RDRAM multi-path baseline — 2026-10-29

## Run identity and evidence class

- **Evidence:** `MEASURED-PHYS`, strict offline verification passed.
- **Console/cart:** SC64 serial `SC64A9NQ69`, SCv2; 8 MiB RDRAM with the installed Expansion Pak. The four selectors mapped to physical slices 0/2/4/6 MiB and decoded IDs 0/2/4/4.
- **Capture:** 2026-10-29 02:36:36.877–02:36:59.142 UTC; locked session 22.265 s. VI was already off and remained off. No timing registers were written.
- **ROM:** `t64_rdram_stock_probe_v2`, SHA-256 `b1c20ab791c5e3e53c7ebd4cf50c4cb62b0466dde650084cf910b16d80503993`, 540,672 bytes. Build source commit `1e9557cc2`, build ID `1e9557cc2-9952210c5db0`; the uploaded ROM readback hash matched.
- **Controls:** boot PI DOM1 tuple `64/18/7/3`; boot RI_REFRESH `0x007e3634`; boot readable RI_RERROR `0x7`. RDRAM/RI timing and DOM1 readbacks matched at end. `REF_ROW` is treated as a moving refresh cursor, and RI_WERROR as uninterpreted write-only readback.
- **Protocol:** 33 deterministic cases, seven repetitions each; randomized case order. CPU read/write, cache fill, PI and SP DMA cases checked deterministic CRCs. The run ended `DONE,status=passed`; strict verifier returned `MEASURED-PHYS`, 33 cases, capture CRC32 `46448376`.

Private artifacts (not for Git):

- Build: `/Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v6/`
- Capture: `/Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/captures/v6/`
- ROM readback SHA-256: `b1c20ab791c5e3e53c7ebd4cf50c4cb62b0466dde650084cf910b16d80503993`
- Raw USB SHA-256: `f7e6411a86ae3c6b072f157e151dec0b163409e24e0db9c9d4f0018328e4c4cf`
- Timestamped USB display log SHA-256: `9b07f11a8f6b3478f16ff18a8202bb86a72579631f4587c7db1cce6540cbf724`
- Runner metadata SHA-256: `39af06cb04c84e96223346be32df6074392a27a597a182c0d95c999089e2bb1d`
- Strict summary SHA-256: `698d3c07d8ead258fdfc75b60ad50c9096759a0d6a61ec02bfc57ca88830bc07`

The private build log records 39 focused host tests passing before dispatch. The physical runner acquired the SC64 lock, verified AUX responsiveness, uploaded/read back the ROM, captured the raw stream, and parked the idle ROM on teardown. The lock was released. These checks establish this capture's provenance; they do not make it a population-wide result. No second independent reviewer has reviewed this report yet.

## Results

The table reports the median over seven raw Count windows for each selector. `nominal MB/s` is derived using the ROM's 46.875 MHz Count assumption and is **uncalibrated**; raw Count ticks are the primary result. The four selectors were extremely close in these cases, but the experiment only sampled one console/cart setup.

| Case | Bytes/window; operations | Median Count ticks | Nominal MB/s (uncalibrated) |
|---|---:|---:|---:|
| Cached 16-byte line fills | 65,536; 4,096 lines | 80,865–80,882 | 37.981–37.989 |
| Uncached sequential 32-bit reads | 65,536; 16,384 loads | 298,581–298,609 | 10.288–10.289 |
| Uncached sequential 32-bit writes | 65,536; 16,384 stores | 137,138–137,142 | 22.400–22.401 |
| PI to RDRAM | 262,144; one DMA | 2,332,968–2,332,987 | 5.267 |
| SP RDRAM to DMEM | 262,144; 256 × 1,024-byte DMAs | 42,299–42,322 | 290.345–290.503 |
| SP DMEM to RDRAM | 262,144; 256 × 1,024-byte DMAs | 38,111–38,191 | 321.751–322.427 |
| Alternating uncached loads, same row | 2,048 two-address iterations | 40,426–40,439 | — |
| Alternating uncached loads, row conflict | 2,048 two-address iterations | 48,157–48,159 | — |

For SP, the per-transfer medians were 165.2 Count ticks (RDRAM→DMEM) and 148.9 ticks (DMEM→RDRAM). The directions are not interchangeable; the outbound direction now has a physical result on this probe. For the alternating CPU tests, the row-conflict case cost about 7,719 Count ticks more over the full window, or 3.77 Count ticks per two-address iteration. This is a difference for the specific paired-address kernel, not a universal per-access row penalty.

## Interpretation and limits

- This is the first strict-pass capture of the corrected stock probe after the earlier v3 attempt was rejected. It replaces no older capture and does not upgrade the v3 diagnostic data.
- The PI measurement is for boot tuple `64/18/7/3`, one 256 KiB transfer, and one landing region per selector. It should not be directly compared with the historical 14.76 MB/s PI result at tuple `5/5/15/1` as though only the RDRAM device changed.
- The selector spread is below 0.22% for these whole-window results. This supports no placement preference in this VI-off domain; it does not measure bank-conflict placement under concurrent requests.
- The CPU row-pair measurements differ from the historical geometry ROM's pair medians. The kernels, repetition geometry, and measurement windows differ. Treat this as an unresolved cross-benchmark discrepancy, not a changed hardware characteristic. A matched side-by-side row-locality kernel is warranted.
- No candidate RAS value was applied, so this run does not explain or overturn the no-gain RAS timing captures.
- There is no external Count-clock calibration in this record. Do not claim calibrated seconds, universal bandwidth, or token/s impact.

## Next physical measurements

1. Build a distinct size/alignment curve for CPU cached and uncached accesses, PI→RDRAM, and both SP DMA directions. Cover small through large transfers and offsets around 16-byte cache lines, 0x800 DMA boundaries, 2 KiB rows, 1 MiB banks, and 2 MiB selectors. Keep operation, size, offset, and selector factors separable.
2. Add a matched row-hit/row-conflict kernel using the historical geometry ROM's pair definition and this stock probe's loop/control path. This will test whether the observed row-pair discrepancy is instrumentation, access ordering, or a measurement-domain difference.
3. Measure PI/RDRAM and SP/RDRAM overlap across same-bank, opposite-bank, and cross-selector buffers, retaining VI-off and a separate VI-on control only where useful. Report completion wait, not only total throughput.
4. Use those findings to test whether tighter RAS changes row-conflict behavior while leaving sequential and DMA-dominated paths unchanged. Keep each timing arm separate, preserve boot timing on recovery memory, and restore/read back stock before teardown.

These are next experiments, not conclusions. Continue through useful discriminating measurements without an arbitrary run-count cap; stop an affected arm on corruption, timeout, unexplained readable-register changes, failed restoration, or missing integrity evidence.

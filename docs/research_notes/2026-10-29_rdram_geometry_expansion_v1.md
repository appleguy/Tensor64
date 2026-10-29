# Physical RDRAM geometry and contention expansion, 2026-10-28

## Result

**MEASURED-PHYS, strict pass.** A 152-case geometry and contention probe completed on the physical N64 and passed capture binding and the strict verifier. It measured uncached row transitions and sequential accesses, cached fills, SP DMA, PI/SP overlap, selector and bank placement, and related alignment/stride cases. This is one machine/setup result, not a general N64 timing specification.

## Provenance and integrity

- Console: SC64 serial `SC64A9NQ69`, SCv2, 8 MiB Expansion Pak.
- ROM: `t64_rdram_geometry_probe_v1`; 540,672 bytes; SHA-256 `d4466ae11709c3b17731a210e41e988171606614c91ccaac145f29dd9b99fd49`.
- Candidate source commit: `dec8fb9786b987372a86f74de3488cb6cfffae85`; capture runner: `scripts/run_rdram_probe_physical.py`, SHA-256 `e4019c22d8842df0c7c9a6681d8c4f6b885fe6a5610522778d17552f5f4a9030`.
- Capture session: `7c6beaf0-57c4-4df1-acc0-f65ee998513f`; 152 cases, seven repetitions each, terminal `T64RDGEO,DONE,status=passed,cases=152,crc32=b0258705`.
- Strict report: `passed=true`; capture binding passed. Raw USB capture SHA-256 `129735424e71046665db6707adabf46d6e08f5671fb3502ddb09157fddc4292f`; guest payload SHA-256 `3d7c840f6be99fd97733d006ac6d90f66071dc256e67383a2e5a79954c84e47d`; strict JSON SHA-256 `407b65cc6d1fa0ec8da8b2b096621569d9912b29daccc2aef8a991ce6db77257`.
- Run metadata says VI was off (`vi_control=0`, not moving) and boot PI DOM1 was `64/18/7/3`. No timing-register writes were part of this probe. ROM upload readback matched the candidate digest.
- Private raw artifacts: `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/captures/20261029-owner-expansion-geometry-v3/`; private ROM/build: `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/build_20261029_owner_expansion/`.

The runner's metadata labels teardown “AUX reboot on sc64_session exit.” The lock wrapper attempts the pinned park-ROM path and falls back to AUX reboot, but this capture does not retain independent proof of which teardown branch completed. Treat stock-idle restoration as **unverified for this receipt**; verify the console's stock/park state under the supported locked workflow before another measurement session. This does not affect the captured benchmark's ROM readback or strict result.

## Selected measurements

Primary values below are raw CP0 Count ticks, median across seven repetitions. Nanoseconds and throughput are derived using the reported nominal 46.875 MHz Count rate and benchmark operation counts; they are not an independent Count calibration. The verifier's p10–p90 range across these seven repetitions describes this small sample and is not a robust tail estimate.

| Probe | Median ticks | Derived result | Interpretation |
|---|---:|---:|---|
| Uncached row-pair, 8-byte same-row spacing (`unc_pair_s8_d0`) | 35,454 | 369.31 ns/access | Open-row reference under this pair kernel. |
| Uncached row-pair, 2 KiB conflict (`unc_pair_s2K_d0`) | 43,189 | 449.89 ns/access | About 80.6 ns/access above the same-row pair; consistent with a row transition cost. |
| Uncached row-pair, 1 MiB bank crossing (`unc_pair_s1M_d0`) | 35,462 | 369.40 ns/access | Similar to same-row reference; supports independent open-bank behavior for this tested mapping. |
| Uncached sequential doubleword load, 16 KiB (`unc_seq_d0`) | 40,113 | 417.84 ns/access; nominal 19.15 MB/s | Sequential path includes loop/benchmark overhead and differs from the stock probe's kernel. |
| Uncached sequential word load, 8 KiB (`unc_seq_w0`) | 38,561 | 401.71 ns/access; nominal 9.96 MB/s | Same setup and caveat. |
| Uncached sequential word store, 8 KiB (`unc_sw_0`) | 17,419 | 181.45 ns/access; nominal 22.04 MB/s | Store-kernel result with its matched overhead arm. |
| Cached fill, 64 KiB (`cached_fill_64k_0`) | 79,380 | nominal 38.70 MB/s | Cache-fill benchmark result, nominal conversion only. |
| SP DMA, 1 KiB block (`spdma_1k_d0`) | 2,522 | nominal 304.5 MB/s | Seven-rep median; one of the measured SP DMA directions. |
| SP-only contention reference (`contend_sp1_pix`) | 80,416 | Paired comparison anchor. |
| PI-only, selector 1 (`contend_spx_pi1`) | PI 830,852 | nominal 14.790 MB/s; zero SP iterations | PI-only control; all seven DMA CRC checks passed. |
| SP+PI, same selector (`contend_sp1_pi1`) | 85,094 | +5.8% SP ticks vs reference | PI remained busy at SP completion in the recorded reps. |
| SP+PI, opposite selector (`contend_sp1_pi2`) | 83,653 | +4.0% SP ticks vs reference | About 1.8 percentage points less slowdown than same-selector placement. |

Across the explicit row-pair cases, the 2 KiB conflict cost was approximately 80 ns/access above the open-row cases, while the tested 1 MiB bank-crossing pair remained near the open-row value. This matches the intended row/bank mechanism for these addresses. The 1 MiB placement result should not be generalized beyond this probe's selector mapping and access pattern.

The geometry sequential cases are 8 KiB word loads/stores and a 16 KiB doubleword load (`n=2048`); they are not 64 KiB transfers. For the SP/PI overlap comparison, same-selector PI increased SP completion ticks by about 5.8%; opposite-selector placement increased them by about 4.0%. PI was still active at SP completion in all repetitions, so this is overlap under continued contention rather than a fully drained PI transfer. PI-only controls (`contend_spx_pi1/pi2/pi3`) have `n=0` for the SP stream but still issue a 256 KiB PI DMA; all 21 PI CRC checks passed. Their selector-1 median was 830,852 PI ticks (nominal 14.790 MB/s), versus 832,759 ticks (14.756 MB/s) during same-selector overlap, a small change in this setup. The comparison reaffirms a placement benefit for SP completion; it does not establish a universal 1.8-point gain.

The 64 KiB cached-fill cases `cached_fill_64k_0` and `cached_fill_64k_0_viblank` measured 79,380 and 79,396 median ticks respectively (16 ticks, about 0.02%). The run metadata reports VI off, so these case labels do not establish a VI-on/off comparison. Earlier accepted measurements showed VI scanout costs on other workloads and placements.

## Limits and next frontier

This run used one fixed boot PI tuple (`64/18/7/3`), one console and Pak, VI off, one probe build, and seven repetitions. It did not sweep RDRAM timing registers. It did not independently estimate Count frequency. The geometry pair results include probe-loop effects; compare only like-for-like kernels. The `contend_spx_*` cases are PI-only controls with zero SP iterations, not empty cases; their PI timing and CRC checks are valid and are included above.

Next, use the full 152-case data to select follow-up measurements rather than repeating this matrix unchanged:

1. Extend transfer-size and alignment curves for CPU uncached/cached paths, PI, and both SP DMA directions around cache-line, 0x800-byte, 2 KiB row, 1 MiB bank, and 2 MiB selector boundaries.
2. Run randomized/interleaved matched row-hit and row-conflict windows with an overhead-matched kernel, so row-transition latency is separated from loop cost.
3. Expand PI/SP placement comparisons across more lengths and target-bank mappings; add CPU cache-resident and RSP-compute overlap to determine which resource limits completion.
4. Compare VI on/off in matched workload pairs with the framebuffer placement controlled, using prior accepted VI results as positive controls.
5. After a read-only baseline and integrity path is independently reviewed, continue the timing frontier one documented field at a time with paired controls, full integrity checks, and bounded automatic restoration. Preserve failed values and do not repeat known failing settings.

These follow-ups remain physical-performance work. The train-data leakage/disjointness hold remains in force; no training, dataset scan, firmware change, or model-quality claim is included here. Diffusion remains parked.

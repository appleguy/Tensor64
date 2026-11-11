# Neural Life V25: exact light caching, filament contrast and Tick suitability

**2026-10-24, isolated Neon Life feature checkout.** Owner asked to keep developing better performance and design appeal, and whether Tensor64's Tick is helpful for the standalone visualizer. No canonical Tensor64 files, model benchmarks, Sum freezes, training runs, or other-agent worktrees changed. Source branch: `feature/neural-life-v19-controls-resolution-vu` in `/Volumes/NVM/Tensor64-Private/working/neural-life-v19-parallel-checkout-20261022`.

## Performance change

Macro-light grid is 32x32; texture/biological world is 256x240 in the currently reliable progressive V24/V25 output. Previous `write_fine_texture_band` computed four macro-light source lookups and two 8-bit horizontal linear interpolations **for every fine cell**. Horizontal interpolation is constant for every y in the same macro row, and the macro snapshot is immutable throughout one fine generation.

Opt-in `LIFE_LIGHT_ROW_CACHE=1` adds `life_light_rows.h`. For each macro row encountered in a band, two 256-entry 16-bit cached arrays hold the exact horizontally interpolated top/bottom source rows; the inner per-cell loop performs only the original *final vertical interpolation*, keeping the two integer right-shifts in the same order and preserving every texture index. The buffers use **1,024 bytes of stack**, no extra framebuffer/ROM resource, no SP DMA, no PI traffic, no RDPQ integration. With 128,256,512-pixel fine widths, they occupy 512,1,024,2,048 bytes respectively. The existing `LIFE_LIGHT_ROW_CACHE=0` path is kept for reproducibility and A/B comparisons.

**Native tests:** `test_light_rows.py` compares the old direct formula to cached rows over 25 independent 32x32 light grids, at every (x,y) for **128x120, 256x240 and 512x240**, including macro wraparound and all fixed-point rounding. Exact byte-level interpolation equality. The complete host suite now passes **25/25** tests.

## Ares preliminary measurements (not original hardware)

All builds used V25 status/live header, 256x240 progressive scanout, same 61,440 tissue cells, 10 bands, identical controller and RSP vector code, routed-only INT8 macro quantization, and separate fresh build directories. 11-second Ares sessions, each with no guest crash/cache warning.

| Arm | Median texture-stage Count ticks/display iteration | Ares last display iteration |
| --- | ---: | ---: |
| control, original bilinear | 791,215 | 240 |
| row cache, exact pixels | **673,579** | 240 |
| row cache + intrinsic afterglow ridge | 681,099 | 264 |

The exact row cache reduces emulator texture-stage cost by **14.87%**. The 11-second Ares display counts should not be extrapolated directly to physical FPS. All three source ROMs are independently hash-pinned.

## Physical original-N64 ABBA benchmark, MEASURED-PHYS

Hardware: original Nintendo 64 + Expansion Pak + SummerCart64 SCv2. Physical capture **2026-10-24 ~01:31–01:34 PDT**, in an authorized five-arm plus numeric-check session. Shared SC64 reservation held; console parked successfully and reservation released. Entire test ran with 256x240 progressive VI, exactly 61,440 intrinsic cells, ten 24-row partial updates/generation, one framebuffer, controller enabled. No art display or human TV observation was claimed. `run_v25_ab_physical.py` runs ROM SHA pin checks and strict console guard, invokes SC64 lock, records raw USB log + upload receipt + JSON per arm, and parks console on exit.

First stage: `neural_life_v25_cache_checked.z64`, SHA-256 `d104319d7554867195bdf8a907ec9f04bbd91ebac8ab61b0ed01f4ce14a60b8d`, yielded independent strict CPU oracle `LIFE,V20_CHECK,gen=0,tiles=120,cells=61440,errors=0` and gen=1 also zero. **122,880 cell positions with exact phase and energy**, no guest crash, RSP failure or cache warning.

Then **A–B–B–A** paired production tests, each 18 seconds of USB capture with frame timestamps and ~6 independent stage-profile rows. Source-ROM SHA:
- control: `a2f914be307260af132c41493a88c79f2e3cec60322383f0eefd3f6274750237`
- exact cache: `42c0ea16378b9051f9c61174136bf589e3b018d8eb01aa8e7a6f00222820ec6b`
- cached afterglow ridge: `9d59689d771f1bfbbe00ab858ac3080b31570ddd9f1587e47cade2e9737f020f`

| Stage/metric | Control, mean of paired medians | Cached, mean of paired medians | Effect |
| --- | ---: | ---: | ---: |
| CPU macrochemistry, Count ticks/display iteration | 1,444,669 | 1,445,641 | +0.07% |
| RSP fine-update incl CPU pack/scatter | 434,490 | 440,168 | +1.31% |
| **Texture generation** | **771,187** | **674,522** | **-12.535%** |
| CPU paint + cache writeback | 185,199 | 185,688 | +0.26% |
| **USB timestamp display iterations/s** | **16.45065** | **16.99224** | **+3.292%** |
| Complete 10-band generations/s | 1.6451 | 1.6992 | **+3.292%** |
| RSP failures / crashes | 0 / 0 | 0 / 0 | clean |

Control arms: 16.44655 and 16.45475 iterations/s. Cached arms: 16.99279 and 16.99170 iterations/s. This pairing is reproducible across two arms with stable per-stage measurements; it is not a statistical confidence interval. The source uses asynchronous USB guest counters rather than optical frame capture, so the speed is **display iterations**, not 60Hz VI refresh rate.

Raw evidence: `/Volumes/NVM/Tensor64-Private/working/neural-life-v25-physical-ab-20261024/` (per-arm `upload.txt`, `usb_log.txt`, `result.json`, top-level `meta.json` state `passed_console_parked_on_teardown`). Absolute 61,440-cell processing and 1.7 full tissue generations/sec are the numbers to compare to future proposals. The profile indicates CPU macro cost (~1.445M ticks/display iteration) now dominates texture (~675K), suggesting a *CPU macro compute* increment next.

## Aesthetic experiment: intrinsically brighter filament ridges

Compile with `LIFE_RIDGE_GLOW=1` to substitute a **monotone quadratic excitation transfer** `(energy²+255)>>9` for old `energy/3`. Low-energy afterglow becomes quieter and high-energy wavefronts brighter and more narrowly emphasized, without artificial line overlays, edge-wrap seams or a separate per-pixel morphology kernel. The phase and RSP numerical state are unchanged. Native tests check range, monotonicity and endpoints. This is an **option, not visually approved design**; whether it is prettier requires TV/owner feedback.

The physically run ridge ROM reported 17.0040 iterations/s in one 12-second capture, texture median 674,151 Count ticks/display, no guest failure. That is *not* evidence of a different visual quality or statistically meaningful speed advantage over the cache-only ROM. Keep normal cache as the recommended faster functional baseline until owner views both.

## Should Neural Life use Tick?

**Decision: not the current Tick token simulator directly, and not yet the highest-return investment.** `codesign/event_sim` (SimPy) is a measured, freeze-protected replay of model-token scheduling, PI weight/SD access, CPU stages, RSP GEMV, and router boundaries. Its good heldout language-model predictions are **not transferable timing constants** for Neural Life. Reusing its token hooks, capacity extrapolator, or frozen calibration would be a category error. Do not edit the model's established frozen registry, Sum or event simulator to insert Neural Life.

**Useful later:** create a standalone `neural_life/tick` or `life_sched.py` with the same discrete-event *methodology* when exploring CPU/RSP/RDP triple-engine interleave, multi-tile SP DMA, or VI scanout contention. Calibrate separately using this ROM's physical `LIFE,PROFILE` and existing opt-in `LIFE_PIPELINE_PROFILE` (submit, CPU pack overlap, RSP join, scatter) and future DP-busy/VI markers. Suggested graph:

```text
CPU macro → snapshot
CPU pack tile N → SP DMA in → RSP 8-lane update → SP DMA out → CPU invalidate/scatter
       \→ CPU pack tile N+1 concurrently
Fine band done → CPU texture index → CPU RGB5551/flush (or opt-in RDP CI8) → VI
Only after ten bands → swap fine-generation phase plane
```

Resources: one CPU thread, one shared SP/RSPQ frontend, one RDP rasterizer, coherent RDRAM DMA bandwidth, independent VI fetch. Enforce RSPQ overlay compatibility and exact cache ownership/fences. One measured pipeline event graph should predict a withheld physical build within an acceptable bound **before** making scheduling decisions. If the only proposed change is local interpolation arithmetic, skip simulation and measure Count ticks directly; Tick cannot add value there.

## Next two candidates

1. Profile and accelerate the **macro Q8/Gray-Scott CPU loop** at the same 3-iteration cadence, perhaps unroll/compact the INT8-hidden inference and cache-optimize the contiguous 32x32 cell neighborhoods. No reduced-quality cadence shortcuts. The current macro stage is about **52.6%** of the four measured stages combined.
2. Owner-compare the **ridge glow** and baseline aesthetic on actual video when appropriate. Keep the narrow V24/V25 progressive heartbeat and live brush; avoid fake static line overlays. If considering moving RGB5551 conversion to RDP, perform a separately scored end-to-end CPU/RSPQ/DP pipeline experiment first, not reuse V20 isolated RDP timing as a win.

**Promotion:** Recommend `LIFE_LIGHT_ROW_CACHE=1`, `LIFE_RIDGE_GLOW=0` as the next accelerated build. The default-off baseline path remains for exact comparisons; neither V24 owner baseline nor other lanes are modified.

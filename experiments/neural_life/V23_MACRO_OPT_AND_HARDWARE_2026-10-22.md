# Neural Life V23: measured software optimizations and 480i hardware handoff

**2026-10-22, standalone private Git checkout.** User explicitly requested a few optimizations and original N64 TV preview. The user is near the console. Physical SC64 is **owned by co-design as of 13:58 PDT**; never preempt an active reservation. No canonical repository changes.

## Selected visualizer
- **512×480 interlaced RGB5551**, one 491,520-byte framebuffer, no Z; **512×240 = 122,880 biologically independent cells** (two output scanlines/cell).
- **64×8 eight-lane RSP vector tile**, 240 DMA tiles/full generation, producer packs next tile while RSP executes current.
- Real N64 controller living brush, cyclic reaction, persistent filaments, phase/energy palette, V23 fixed-cell identifier.
- KSEG0 framebuffer alias and valid cache writeback retained. `LIFE_RSP_DUAL=0` (conservative alternate gave only 0.13% full-sim stage win in Ares).

## Optimization evidence

| V23 experiment | Result | Decision |
| --- | --- | --- |
| CPU bilinear interpolation algebra rewrite | Exact over **400,000 seeded native C cases**; texture stage did not improve in Ares | Disabled |
| Write/read CPU-owned CI8 texture through cached KSEG0 alias | Builds and two-generation RSP checks pass, but Ares texture and paint stages regressed | Disabled |
| **Only quantize INT8 neural inputs for routed neural cells** | Same neural inputs/Gray-Scott teacher algorithm, omit useless input quantization for the remaining 75% of cells | **Selected** |
| Matched 12s Ares display progression | **480 → 504 iterations** (5.0% more, single-run host metric, not physical) | Promising, provisional |
| Median macro-stage CP0 Count per display | **4,770,122.5 → 4,681,479.5** (1.86% lower in Ares) | Promising, provisional |
| RSP 2× full generation oracle on selected checked build | **2 × 240 tiles, 245,760 cells** independently checked, zero errors; no crashes or KSEG1 cache warnings | Pass |

The Ares full-renderer wall-time comparison is susceptible to emulator pacing/host load. The macro Count decrease is more specific but **neither is measured physical N64 speed**. Keep accepted V16 visual baseline intact.

## Frozen artifacts

- **Selected artist ROM:** `neural_life_v23_macro.z64`, SHA-256 `d792ef211749e052f7449a9c65f092a357287d338d377dd2e35e0e61181978b7`, unchecked for best runtime speed.
- **Physical numeric gate ROM:** `neural_life_v23_macro_checked.z64`, SHA-256 `59a7990a3b71457faa46931c72543ba4da310e5990638882dcff554a4f6d81e8`, `LIFE_RSP_VALIDATE=1` for first 2 generations only.
- **Frozen unoptimized control:** `neural_life_v23_control.z64`, SHA-256 `22cbf7d1e77e0cc2d08e6f53b3550f45abb14215a8ef67f7661531381552aeef`.
- Ares raw logs and metadata: `/Volumes/NVM/Tensor64-Private/working/neural-life-v23-macro-ares-20261022/{control,macro,macro_checked}`.
- 23 host tests pass. Standalone exact integer-bilinear test compiles with host C and compares 400k cases; the original bilinear is retained on the selected build.

## Hardware execution procedure

With **explicit release or empty reservation/lock** and the user still requesting TV preview:

1. Verify source guard in canonical Tensor64 without modifying it. Verify pre-frozen ROM SHA on isolated branch.
2. Reserve SC64 as `neural-life` for a short owner-view window, no interference with co-design.
3. Under one guarded session, upload **checked** ROM, run ~36 seconds and collect raw USB. Require two `LIFE,V20_CHECK ... errors=0` generations and no crashes.
4. Upload production `macro` ROM; run ~68 seconds, log at least three monotonic `LIFE,CPU_ART_FRAME` samples, derive physical iterations/s and 480i dimensions.
5. **Leave the production visual ROM running** for the user to observe, release SC64 hardware lock; reservation can expire naturally after owner preview. On upload/numerical failure park safely.
6. Ask owner if 480i video is visible, confirm left-on image, smoothness, controller responsiveness, and absence of filament/cursor artifacts. Actual VI output cannot be established by USB logs alone. Never falsely claim the owner saw it.

Script: `run_v23_hardware_visible.py --run` from this isolated directory. It accepts no unverified ROM bytes and refuses capture overwrite. Raw receipt planned at `/Volumes/NVM/Tensor64-Private/working/neural-life-v23-physical-480i-20261022/`.

**Note:** This run is pending release; status will only be marked MEASURED-PHYS after source logs are captured. Preserve and distinguish each evidence category.

# Neural Life V29: 4-neuron register-blocked Q8 inference, +2.63% original-N64 throughput

**2026-10-24 | MEASURED-PHYS | isolated worktree** `/Volumes/NVM/Tensor64-Private/working/neural-life-v29-neural-layout-20261024`, branch `agent/life-v29-neural-layout`. Source is based on physically verified V28 (`5f033d7`). Final video target is owner-authorized 512×480i, with actual independent fine biology 512×240 and 10 update bands. The original N64 + Expansion Pak + SummerCart64 SCv2 was reserved, used for a bounded 6-arm benchmark, **parked and released**. No changes to canonical Tensor64 checkout.

## Why optimize this CPU kernel

V28's exact sparse-active afterglow eliminated the 122,880-cell per-macro-update scan and raised physical throughput from 8.083 to 14.672 display iterations/s. `LIFE,CPU_SPLIT` then exposed the next bottleneck: **32×32 Gray–Scott/neural model ~3.121 million VR4300 Count ticks per macro update**, including chemical neighbors, INT8 neural inference for one-quarter of cells, and floating-point update. The network is 18→40→8 with 18×40 plus 40×8 = 1,040 signed INT8 weights (float biases, activation and chemical blend on CPU).

Original first layer: for each hidden neuron `h`, iterate input feature `j` and load `life_w1[j][h]`. Although the weights are `j`-major (40 contiguous bytes per row), this traverses them 40 bytes apart.

## V29 experimental kernels

Opt-in `LIFE_NEURAL_LAYOUT=0` is the preserved baseline.

- `=1`: **weight-major**: traverse each `j` row contiguously and keep 40 running `int32_t` accumulators. This may cost stack traffic and compiler register spills; must not assume better locality necessarily means faster.
- `=2`: **register groups of four output neurons**: in each `j` iteration, load four adjacent weights, update four independent `int32_t` accumulators, then perform each float bias+ReLU, keeping the second-layer floating-point summation in original `h` order. This avoids 40 accumulator spills and improves locality while keeping mathematical accumulation order exactly unchanged. No quantization/training change, no extra N64 framebuffer, no SP DMA or RSP overlay.

The independent compiled native `test_v29_neural.py` compares 50,000 Q7 signed input vectors including zero, saturation endpoints and random values. With `-ffp-contract=off` and no auto-vectorization, **all 400,000 floating-point outputs are bit-identical** for both alternatives. Without disabling FP contraction, host Clang can fuse / reassociate the new inlined float operations and give a few ULP differences; this is a compiler behavior limitation, not a physical on-console recurrent state bit-hash comparison. We do not claim physical bit-for-bit biological identity until such a harness runs. **28 host tests pass.**

## Emulator test

Ares exact same 512×240 biology / 512×480i rendering, V28 sparse motes and cached light, default radial colonies:

| Option | Median macro CPU Count ticks/display iteration | Effect |
| --- | ---: | ---: |
| Baseline 0 | 1,616,294 | baseline |
| Weight major 1 | 1,650,246 | +2.10% slower |
| Group 4 2 | 1,513,965 | -6.33% faster |

All ran without guest crashes or cache warnings. Checked grouped ROM completed RSP/CPU oracle generations 0 and 1, 240 tiles and 122,880 cells each, errors zero. Ares raw result folder: `/Volumes/NVM/Tensor64-Private/working/neural-life-v29-cpu-ares-20261024/`.

## MEASURED-PHYS test on original N64

ROMs verified by SHA and uploaded using the original SC64 lock/lease protocol, one shared framebuffer and normal controller. Captures and upload receipts: `/Volumes/NVM/Tensor64-Private/working/neural-life-v29-neural-layout-physical-20261024/`. Guarded runner `run_v29_neural_physical.py` executed **checked / control / group4 / weight-major / group4 / control**, then parked and released console. Capture `meta.json` state `passed_console_parked_on_teardown`.

| Physical measure | Control (2-arm mean) | Group 4 (2-arm mean) | Effect |
| --- | ---: | ---: | ---: |
| **USB display iterations/s** | **14.667685** | **15.054101** | **+2.6345%** |
| Full 10-band generations/s | 1.46677 | 1.50541 | +2.6345% |
| Macro Count ticks/display iteration | 1,288,380 | 1,217,988 | -5.464% |
| Neural/chemical CPU split Count ticks per macro update | 3,120,843 | 2,908,585 | **-6.80%** |
| Fine tile stage Count ticks/display iteration | 536,864 | 524,912 | -2.23% (unattributed secondary difference) |
| Texture stage Count ticks/display iteration | 926,231 | 926,149 | -0.01% |
| Paint/flush Count ticks/display iteration | 431,914 | 432,746 | +0.19% |

Individual controls: 14.66903 and 14.66634 iterations/s; group4: 15.05457 and 15.05363. Weight-major single run: **14.63147** iterations/s, **worse** than control. Each production 20s run had 5 CPU stage-profile samples and independent USB timestamps, no guest failures. The SHA-pinned checked group4 ROM **`8eccb22010bd1c24b2d15f3f8c7752b17a91625ecf6787c6afa103e25c40909c`** passed two physical complete RSP/CPU numerical generations with 0 mismatches. The RSP oracle tests the fine kernel, **not** the new CPU neural network itself. The native neural equivalence test establishes the latter only under specified host compiler flags.

Benchmarks verify USB iteration throughput, not optical TV picture. 512×480i VI output is configured, but owner still needs to confirm visible on their adapter.

**Recommendation:** promote **`LIFE_NEURAL_LAYOUT=2`** as the opt-in faster next build, preserve default `=0` for rollback and `=1` for regression. It adds another +2.63% above V28's +81.5% and does not increase RAM/tile data. Hold visual/biological numerical equivalence until 32×32 macro state checksums on N64 independently match.

## Next RSP and CPU directions

1. **First-layer RSP offload candidate, not yet built.** 256 routed cells/step, each performing 18×40 signed MACs = **184,320 multiply–accumulates per macro update**. Weights 720 bytes first-layer, 320 bytes second-layer, 1,040 bytes total; batch eight routed cells (~288 bytes Q7 inputs, ~1,280 bytes if returning 40 × 8 int32 accumulators). Fits a dedicated ~4 KiB DMEM tile packet if carefully designed, but cannot share current 8-lane fine overlay DMEM (~4,040/4,096 bytes occupied). Correctness should start with **exact int32 first-layer results** returned to CPU, preserve float bias/ReLU and second-layer float sum on CPU, then independently measure SP DMA, upload/flush, overlay switch and synchronization. Inferences should be batched per macro update to avoid frequent overlay switch while the fine tile pipeline is active.
2. **Gray–Scott float CPU cost.** The remaining 32×32 ×8 channels stencil uses expensive neighbor float loads, 8 feature Laplacians, nonlinear reaction and saturation. A compact fixed-point CPU approximation or RSP chemistry would change recurrence and needs training/quality acceptance, not silent promotion. A parameter-preserving SoA neighbor layout and reducing redundant repeated float loads can be researched with a per-step oracle first.
3. **RDP CI8 palette expansion.** 480i framebuffer paint/flush ~432k ticks/display; potential offload to DP, but current fine RSPQ overlay and DP share SP submission machinery. TMEM has available space when CPU painting; RDP tile streaming/VI arbitration requires a separately qualified A/B to establish the benefit.
4. **Tick grounding.** Physically measured per-tile V27 CPU submit/pack/join/scatter phases and V28/V29 stage splits are exported into the new optional Tick physical profile parser on branch `agent/life-tick-general-resources`. The parser preserves `MEASURED-PHYS-USB` stage evidence and leaves generic scheduling results `SIM-UNVALIDATED`; the true RSP compute and DMA occupancy remain unknown. No requirement to alter frozen LM Tick hooks.

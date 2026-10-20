# Neural Dream Sculpture v4: long-lived neural art and projected 3D frontier

**Date:** 2026-10-20, 14:07 PDT. **Lane H (visualizer), HOST evidence only in this increment.** Started from physical v3 report `a1eb493` and 11 independently verified N64 captures. No v4 SC64 uploads or reset. Co-design lead reclaimed console for SOL5/SOL6; current `/tmp/tensor64-sc64-supervisor.lock` action was `SOL5 single-session upload/passive-capture` at 14:05. Do not infer slot availability from a momentary free lock. Shared main and other agents' dirty/untracked work were preserved.

## Physical calibration anchor (NOT new measurements)

Proven v3 means from `docs/research_notes/2026-10-20_neural_dream_physical_matrix_v3.md`, raw in private `/Volumes/NVM/Tensor64-Private/working/neural-dream-physical-v3-20261020T203107Z/`:

| Mode | Frames/s | Frame interval |
|---|---:|---:|
| Full 576-triangle torus + neural 2D | 33.81 | 29.78 ms |
| Full neural 2D alone | 59.83 | 16.68 ms |
| 256-triangle torus + neural 2D | 46.78 | 21.49 ms |
| Full 576 triangles with recurrent NCA disabled | 43.60 | 23.14 ms |

The 2D-only rate is host USB telemetry, not an independently filmed VI output rate. Each was one short physical-console session. Colors were generated using original palettes, and no external HDMI video was available.

## Long-lived texture hypothesis and evidence

Background: image-target trained 144-INT8-weight NCA patterns at 32×32 match their target at 20 recurrent steps, but drift markedly by 160–320 steps. The previous `--stabilize` 20/32/48 training did not reliably help at 160 steps. To preserve learned biological texture dynamics without external assets:

1. Compute a **model-generated** 20-step checkpoint on a chosen procedural seed phase (both local cell channels), never using the image-target ground-truth pixels as runtime inputs.
2. For subsequent recurrent steps, apply the identical Q8 learned-NCA update then blend a small `alpha` back toward the checkpoint. Every-frame color palettes and 2D kaleidoscope motion stay independent. Slight deterministic input perturbations keep the neural state moving.
3. Sweep `alpha={0, .005, .015, .035, .075}` on five held-out phase seeds of marble, coral, caustic. `evaluate_long_horizon.py` uses actual exported Q8 neural weights and integer inference math for 320 steps per trial. Aggregate results in `image_nca_anchor_long_horizon.json`, schema `tensor64_neural_dream_long_horizon_anchor_v1` (HOST-NUMERICAL).

| Synthetic target family | Unanchored step-320 MSE | Anchored alpha=.075 step-320 MSE | Relative reduction |
|---|---:|---:|---:|
| Marble | .100970 | .051213 | 49.3% |
| Coral | .197985 | .053608 | 72.9% |
| Caustic | .064561 | .020908 | 67.6% |

All three retain measured nonzero per-step movement in the host evaluation and spatial std, but long-run contact sheets still show large flat-color patches. **Numerical image retention is not a blinded artistic preference result.** The contact sheet `image_nca_long_horizon_contact_sheet.png` is a locally ignored, HOST-RENDERED preview, not an N64 screenshot.

An opt-in ROM control `DREAM_ANCHOR_Q8=19` (`19/256` feedback) now records the checkpoint at exactly the twentieth real NCA update, blends subsequent updates toward it, and consumes 8 KiB of additional RDRAM for that snapshot. Normal build remains `DREAM_ANCHOR_Q8=0`. Independent variants `anchor_2d` and `anchor_lowmesh` compile. **CPU overhead, steady FPS, true perceptual quality and VI behavior are not physically measured.** Guest initial perturbation differs slightly from host setup; use a synchronized framebuffer diagnostic and raw captures to check visual parity.

## Genuine continuation training beyond 20 steps

`train_long_horizon_candidate.py` warm-starts the exported Q8 coral weights and performs new full recurrent BPTT training with local NumPy, without GPU or external art. The acceptance gate was frozen before experiments: at 160 steps held-out image MSE must be below 80% of original and at 20 steps must remain <=150% of original. Original Q8 coral reference: MSE20 `.0104033`, MSE160 `.138720`. Two distinct, preserved experiments:

- Trial A, 180 steps, horizons [20,40,64,96]: MSE20 `.0159392`, MSE160 `.0497507`. **Rejected**: violates original 20-step gate by about 2% relative to its cap. Keep `image_nca_coral_longtrain_probe.json` as a failure receipt.
- Trial B, 240 steps, short-horizon guard [20,20,40,64,96]: MSE20 `.0133626`, MSE160 `.0836225`. **PASS** the unchanged numerical gate; ~39.7% reduction in 160-step error against original. Exported only as `image_nca_coral_longtrain_shortguard_candidate.h`, 144 INT8 weights + 26 biases. Opt-in `DREAM_FAMILY=3` / matrix `coral_longtrain` builds using this checkpoint. **This is NOT a trained model automatically approved for artistic quality or console performance.** Other weight files and shipping defaults remain unchanged.

All training phases/seed, hyperparameters, quantization and generated holdout metrics live in the committed scripts/JSON. No paid services, proprietary images, GPU training or inference are used.

## Geometry frontier: strictly projected, not measured

`project_mesh_frontier.py` consumes exact `full`, `lowmesh`, `2d_only` verified N64 JSON records and computes a two-point slope from 576 and 256 triangle sessions. The measured RDPQ record interval difference gives **28.63 us per triangle** along that *one test variation*, including any indirect backpressure (NOT triangle hardware cost). Frame interval slope is **25.90 us per triangle**. Restrict extrapolation to fewer than 256 triangles; clip projected frame period to the observed 2D-only 16.68ms floor:

| New candidate | Triangle count | Two-point projected FPS (NOT observed) |
|---|---:|---:|
| `mesh192`, 12×8 quads | 192 | **50.41** |
| `mesh144`, 12×6 quads | 144 | **53.79** |
| `mesh144_period6` | 144 | **unpredicted** (changes both neural and texture cadences) |

These use the same 32×32 learned neural tile, constantly cycling palettes, and 24 independent kaleidoscope wedges. They may look too faceted. There is no variance estimate or physically validated linear scaling below 256 triangles, and CPU/RDP queue overlap/VI can be nonlinear. Do not promise 60 FPS based on two points. All three are independent, host-compiled opt-in ROMs.

## Tiny3D source-level investigation and deferred integration

**SOURCE-DERIVED, not built or timed.** The exact preserved Tiny3D Game Jam dependency is `HailToDodongo/tiny3d` commit `9356c0fdc52075b1617ccf46b0a5bfc4bc9cbc5c`, with independently pinned libdragon dependency `ac597ad386503005948f48e583e0bcf8c8c63782`. Local research source note: `/Volumes/NVM/n64-research/n64-reference/frameworks/n64brew/linked-projects/tiny3d/SOURCE_NOTES.md`, plus `skills/n64-tiny3d-development/SKILL.md`. Archived exact source (including MIT LICENSE) is in the local n64-research corpus, not copied into Tensor64. Its original archive, including excluded assets and vendored dependencies, stays private.

The pinned source path: `t3d_init` registers an RSP overlay; `T3DVertPacked` stores two vertices/32 bytes; `t3d_vert_load` DMA-loads CPU-generated vertex arrays into a limited cache, and `t3d_tri_draw`/ `t3d_tri_sync` transfer triangles to RDPQ after RSP transforms and clipping. Pinned `docs/modelOpt.md` documents a roughly 70-entry RSP vertex cache and mesh chunking. Tiny3D has real potential to reduce the measured 3D submission/transform bottleneck, but **cannot remove RDP fill cost**.

**Unmet prerequisites:** current Tensor64 N64 SDK has libdragon libraries but no pinned `libt3d.a` / installed `t3d.mk`, no locally qualified pair with the current libdragon headers, and no physical 256-triangle Tiny3D ROM. Do not vendor, change the installed toolchain, or add a second checkout just to chase a speculative speedup. Next self-contained host unit would compile this pinned Tiny3D source in a separate disposable *build output* directory using explicitly matched toolchain, then render a 256-triangle equivalent of the torus with identical CI8+TLUT and framebuffer/depth, acquire another short console slot, and compare actual FPS and visual correctness. Preserve incompatible build failures.

## Video availability and next admission

`system_profiler SPCameraDataType SPUSBDataType` identifies the Dell U3224KB webcam and an iPhone camera, but no dedicated USB/UVC HDMI capture adapter. Neither camera is a verified source of direct N64 HDMI/VI samples, so **no authentic N64 output video was captured**. A separate supported capture path would have to be arranged.

- SOL5/SOL6 benchmarking owns the SC64 console currently. Need explicit owner release, then the session manager and pinned ROM hashes, before *any* new physical upload or reset. Never preempt jobs or assume a free moment between sessions.
- Requested measurements: `nca_period6`, `tex_period6`, `both_period6`, `bg_fast`, `bg_fast_2d`, `anchor_2d`, `anchor_lowmesh`, `mesh192`, `mesh144`, `mesh144_period6`, `coral_longtrain` and aesthetic checks; start with most discriminating independent controls before combinations. Repeat A/B if effects are small; stop at first crash or owner change, preserve all raw failed runs.
- Maintain separate evidence categories: **MEASURED-PHYS** from original v3 (11 captures), **HOST-Q8 NUMERICAL** for NCA longevity, **HOST TRAINING** for new weights, **HOST-COMPILED ROM** for v4, **SOURCE-DERIVED** for Tiny3D, **PROJECTION** for sparse mesh forecast. No conversion of speculative gains into measured FPS.

The work was scoped to `experiments/neural_dream_sculpture/` and this receipt, while unrelated Neural Composer, SOL5/SOL6, archive, GPU inference, training and other dirty working files were preserved.

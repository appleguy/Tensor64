# Tensor64 Neural Dream Sculpture v2: physical comparison matrix and texture families

**2026-10-20 PDT.** Implemented and host-verified. **NOT A PHYSICAL PERFORMANCE REPORT YET.** Lane H. Extends physical baseline in [v1](2026-10-20_neural_dream_physical_v1.md) (CI8 ~35 FPS, image-fixed ~34 FPS). The current physical SC64 console was held by the W7 ROM B operator during this work. Never take the lock merely because a momentary gap appears between W7 sessions; the co-design lead owns the queue.

## Independent texture research

Primary sources consulted:

- Niklasson, Mordvintsev, Randazzo & Levin, *Self-Organising Textures* (Distill, 2021), https://distill.pub/selforg/2021/textures/: image-target texture NCA, diverse update horizons, stochastic dynamics, and Gram-statistics loss from pretrained VGG for appearance rather than pixel alignment. Our implementation **does not** use VGG, and no pretrained neural model is loaded.
- Mordvintsev & Niklasson, *μNCA: Texture Generation with Ultra-Compact Neural Cellular Automata* (2021), https://arxiv.org/abs/2111.13545: models down to 68 parameters, 8-bit quantized weights; not the exact architecture here.
- Local pinned SDK libdragon `rspq.h` (syncpoint and flush), `rdpq_attach.h` (detach/show/wait), and `rdpq.h` (`rdpq_sync_full`): code-level semantics, not evidence of physical RDP timing.

The experiment trains two **additional** independently quantized 144-weight, 26-bias NCA families on synthetic, self-authored image patterns, using 12 training phases / 5 held-out phases and 20-step recurrent image reconstruction with NumPy. These are controlled functional/aesthetic probes, not photograph-to-generative-art texture synthesis or a human-rated quality study.

| Family | Q8 held-out 20-step MSE | Untrained target MSE | Mean pixel spatial std at 20 steps | 20-step indexed-texture entropy |
|---|---:|---:|---:|---:|
| Marble (v1) | ~0.0318 | ~0.0899 | ~0.238 | recorded in `image_nca_family_eval.json` |
| Coral | 0.01035 | 0.09106 | 0.2725 | 7.54 bits |
| Caustic | 0.00653 | 0.04716 | 0.1988 | 5.57 bits |

**Critically, these target distributions differ**: never compare MSE across family rows as an overall artistic ranking. Prefer within-family normalization. Their previews under `image_nca_*_preview.png` are **host-generated** and deliberately untracked.

### Host long-rollout and stabilization admission

A locked set of independent seeds is evaluated at 20/40/80/160 recurrent steps in `evaluate_families.py`. A key quality failure: images learned for 20 steps drift substantially after 80/160, despite remaining visually textured. Q8 target-image MSE on held-out phases:

| Steps | Marble | Coral | Caustic |
|---|---:|---:|---:|
| 20 | see JSON, ~0.0318 | 0.01040 | 0.00652 |
| 40 | 0.06206 | 0.05986 | 0.02240 |
| 80 | 0.09131 | 0.07080 | 0.04881 |
| 160 | 0.09719 | 0.13872 | 0.05646 |

The optional `--stabilize` experiment trains over repeating rollout horizons 20/32/48 rather than only step 20. Its *caustic* run reduced the 40- and 80-step loss (~0.00838 / 0.02191) but **worsened** 160-step MSE to ~0.0786 and the 20-step target error to ~0.0102. **Rejected for v2 model promotion.** Generated stable checkpoints stay locally ignored and preserved. Future: NCA state pooling and longer-horizon perceptual texture objectives with explicit temporal/diversity/brightness gates, not simply more static pixel loss.

## Isolated v2 N64 rendering controls

`experiments/neural_dream_sculpture/build_matrix.py --run` generates a reproducible, SHA-256-recorded private-build matrix in ignored `build-matrix/manifest.json`. Each variant has its **own build directory**; mixing compiled objects with different C flags is forbidden. Source artifacts and test scripts can be committed, ROM bytes and raw captures remain local.

| ROM variant | Single changed axis / purpose |
|---|---|
| `full` | image-NCA fixed-point, full kaleidoscope + 576-triangle 3D torus, animated palette |
| `2d_only` | remove 3D CPU mesh projection and triangle draw; 24 textured wedges remain |
| `3d_only` | remove neural-textured background; textured torus remains |
| `nca_frozen` | disable recurrent state advance; keep texture updates, mesh, TLUT work |
| `palette_static` | freeze palette values at frame 0; keep TLUT upload frequency identical to control |
| `fenced` | change async `rdpq_detach_show` to blocking `rdpq_detach_wait` and `display_show` |
| `staged_fence` | force a queue syncpoint before RDP completion to measure separate **blocking tails**, not total RSP/RDP cycles |
| `coral64` | 64×64 CI4 bilinear reconstruction from 32×32 learned cells; TLUT-enabled CI4 tile consumes 2 KiB |
| `caustic_full` | same architecture, independently trained caustic target model |

`DREAM,PROFILE` records CP0 intervals for model+texture preparation, palette + CPU mesh setup, display buffer acquisition wait, CPU RSPQ enqueue, optional RSP queue syncpoint wait, detach/fence, and total CPU interval. The RDP itself is asynchronous. Even a syncpoint followed by RDP full fence reveals **critical-path wait**, not independent engine utilization. The VI scanout time cannot be isolated by these modes. The standalone `verify_profile.py` validates complete marker batches, exact ROM digests and host USB frame pacing. Do not infer standalone RSP/RDP/VI utilization from a difference between host timestamps.

Geometry adds an NCA-modulated threefold flower deformation to the toroidal surface. The optional 64×64 CI4 upscaler is a **bilinear reconstruction** of 32×32 model output: no new neural detail or improved learned spatial resolution is claimed. It does halve apparent texel step size before the RDP bilinear filter; 64×64 CI4 uses 2048 bytes, fitting within the 2 KiB texture budget with TLUT enabled. It has only been built/host-tested, not yet captured on physical hardware. CPU cost and aesthetics pending.

### Physical admission when W7 finishes

1. Read live `AGENTS.md`, W7 owner cursor, and SC64 session protocol. Require confirmed release of the owner **and** the hardware lock. Never preempt or reset W7.
2. Compare `full`, `2d_only`, `3d_only`, `nca_frozen`, `palette_static`, `fenced`, `staged_fence` in short 12–18 second runs, ideally alternated / replicated with stable console video mode and build hashes. Every run must use `run_physical.py` with `--run`, the manifest ROM's exact SHA, and a *fresh* directory in `/Volumes/NVM/Tensor64-Private/working`. Pass each capture through `verify_profile.py` and archive raw failures unchanged.
3. If the profile identifies CPU geometry as dominant, evaluate pinned Tiny3D against the same geometry and shared NCA/palette baseline. If fill/VI dominates, prefer smaller overdraw, coarser render/VI pacing, or lower effective resolution before changing microcode.
4. Record both physical timing and visually verified output. Only the RDP framebuffer diagnostic is currently available. `system_profiler SPCameraDataType SPUSBDataType` found an integrated monitor UVC webcam, but **no identifiable HDMI/video capture input**; authentic HDMI/VI recording has not happened. Do not claim otherwise.
5. Compare coral64 against plain CI8 using normalized image target metrics *and* physical frame rate; do not promote higher resolution simply because it looks smoother in host preview.

No external paid services, GPUs, other inference engines, tape, or non-Tensor64 repositories were used. The concurrent model-training, Neural Composer, co-design and W7 lanes remain untouched.


## Curated TLUT color programs (host-build increment)

Beyond the baseline rainbow cycle, 4-node looping RGBA16 palette programs
are available: `DREAM_PALETTE_STYLE=1` ultraviolet/indigo/cyan/magenta,
`=2` bioluminescent teal/coral/sunlight, and `=3` molten purple/red/amber.
The neural indices, 32×32 cell state, TLUT upload size and 3D geometry
remain identical; only RGB mapping changes. `build_matrix.py` adds
`ultraviolet` and `bioluminescent` as separately compiled controls.
`preview_palette_families.py` generates a 3×4 deterministic NumPy
contact sheet from held-out Q8 neural states and the corresponding palette
functions, clearly labeled **HOST-ONLY**, not a physical screenshot.
The programs have been source-tested and built, but no physical palette
preference or colorimetry result is asserted.

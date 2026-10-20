# Neural Dream Sculpture v5: physical cadence and geometry frontier, 2×2 style objectives, Tiny3D build gate

**2026-10-20 15:11 PDT.** Lane H, continuation after `4da4931`. **Evidence categories separated**: original Nintendo 64 CPU CP0 + host USB pacing, CPU-only NCA training/evaluation, isolated Tiny3D source build, and explicit absence of verified video. Do not conflate any two.

## Authorized hardware operations and source authority

The co-design lead completed its SOL6 v7 five-pair batch and explicitly wrote `Console released to Neural Dream 15:04` to `docs/research_notes/2026-10-19_codesign_lead_cursor.md` line 899. Before any SC64 use, the checkout passed `scripts/check_upstream_main_only.sh`, no SC64 debugger/session was active, `run_matrix_physical.py` independently SHA-256-verified all 23 previously compiled ROMs against `build-matrix/manifest.json`, and the short batch acquired a fresh session-manager lock for each ROM.

**Private immutable run directory:** `/Volumes/NVM/Tensor64-Private/working/neural-dream-physical-v4-20261020T220630Z/`

- `matrix_input.json` pins every planned ROM's full SHA-256 and pre-registered compile-time flags.
- Each completed variant has its own raw `<variant>/upload.log`, `<variant>/usb_log.txt`, `<variant>/meta.json`, `<variant>.launcher.log`, and verified `<variant>.verified.json`. All 10 completed modes had status `captured`, >=2 monotonic 120-frame marker blocks and expected configuration/hash; no logged guest crashes.
- `progress.json`, `summary.json`, and `analysis_verified_v4.json` are derived. **Batch complete=false**: ten completed; `mesh144` was **blocked before ROM upload** because its `run_physical.py` upstream-main preflight temporarily failed to contact origin, not a guest/graphics crash; `mesh144_period6` was **never attempted**. Preserve `mesh144.launcher.log` as the failure receipt. On a subsequent separate check the guard passed again, but the brief console window was ending, so no bypass, retry, power cycle or further hardware use occurred. The lane was explicitly handed back to `t64-codesign` via Herdr at ~15:10.
- **No external video**: USB and Camera device queries still identify the Dell webcam/iPhone but no proven HDMI capture input. Guest/host frame pacing is not an HDMI recording of VI output.

## Real N64 results: 10 complete, one short run per mode

| Mode | Observed FPS | Model+texture CPU (ms/frame) | RDPQ record interval (ms/frame) | Other |
|---|---:|---:|---:|---|
| `full`: 576 triangles, NCA period3 | **33.82** | 8.986 | 18.138 | v3 was 33.81 |
| `2d_only`: neural kaleidoscope | **59.83** | 9.251 | 1.454 | ~5.55 ms framebuffer wait |
| `lowmesh`: 256 triangles + 2D | **46.78** | 8.982 | 9.043 | v3 also 46.78 |
| `nca_period6` (same geometry) | **39.87** | 4.633 | 18.010 | +17.9% FPS versus full |
| `tex_period6` (same neural cadence) | **33.98** | 8.891 | 18.083 | +0.5%, effectively noise |
| `both_period6` | **40.00** | 4.491 | 18.076 | +18.3%; little beyond NCA only |
| `bg_fast_2d` | **59.83** | 9.248 | 0.653 | RDPQ record interval down ~0.801 ms, delivered rate VI/buffer capped |
| `anchor_2d` (`DREAM_ANCHOR_Q8=19`) | **59.83** | 9.364 | 1.303 | 8 KiB extra snapshot, no FPS loss in short 2D run |
| `coral_longtrain` (new Q8 weights) | **59.83** | 9.245 | 1.453 | candidate runs, appearance not independently judged |
| `mesh192`: 192 triangles + 2D | **50.52** | 8.975 | 7.617 | +8.0% over 256 tris |

**Measured conclusion:** recurrent NCA work is the significant controllable CPU update expense (period6 saves ~4.35 ms/frame); updating/uploading the indexed texture less often buys <0.1 ms/frame. The old 576-triangle projection+RDPQ submission path is still the primary 3D throughput limiter. Animated color cycling remained cheap in v3. The fast trig optimization saves CPU command production in 2D, but its scene was already close to the 60-Hz frame pacing ceiling. The v4 192-triangle measurement 50.52 FPS is close to the older physical-derived **projection** 50.41 FPS; it does not verify linear scaling beyond this specific new point.

**No claim** of sustained 60 FPS combined 3D+2D, of VI-measured 60 FPS, of independent RSP/RDP utilization, or of aesthetically pleasing external video. The 144-triangle/combined period6 predictions and ROMs remain unmeasured. Reducing neural update cadence changes the actual neural evolution frequency and may compromise perceived dynamism, even while palette and camera move every frame. Individual 12-second runs have no statistical confidence interval.

## Pixel-only versus handcrafted style/temporal objectives: honest negative result

Reproducible `train_style_nca.py` is CPU-only NumPy, a matched 2×2 design with four equal-budget continuation arms. Every arm warm-starts from the same 144-weight Q8 coral checkpoint; training phases, five held-out phases, Adam schedule and 160 steps are matched. Axes are **pixel-only or handcrafted four-channel Gram loss** (centered luminance, x/y gradients, Laplacian; coefficient 2), and **single-horizon 20 or temporal horizon 20/40/64**. The Gram gradient has finite-difference-tested adjoints and is **not** a pretrained VGG/LPIPS/perceptual embedding or a validated measure of beauty. A first style-weight 8 trial also ran; its results are preserved separately.

| Q8 coral arm | Holdout pixel MSE @20 | Pixel MSE @160 | Gram feature error @160 | Spatial std @160 |
|---|---:|---:|---:|---:|
| Original trained Q8 | .01040 | .13872 | .14679 | .42069 |
| Pixel-only, 20-step continuation | .01171 | .23080 | .00212 | .26261 |
| Pixel-only, multi-horizon | .01252 | .14475 | .00137 | .30536 |
| Gram style + pixel, 20-step | .00924 | .19729 | .02926 | .31722 |
| Gram style + pixel, multi-horizon | .01714 | **.31651** | .01862 | **.11144** |

**Rejected style objective**: the joint style+temporal arm almost collapses long-term contrast even when its handcrafted Gram loss appears smaller. The temporal pixel arm helps relative to same-budget pixel-only continuation, but does not beat the original 160-step error. Previous v4 guarded longer-horizon training (MSE160 .08362) and inference-generated anchor (coral MSE320 ~.0536 vs unanchored .1980) remain more promising for lasting art. No new style-trained weights were exported to N64 or promoted.

Host receipts: `image_nca_coral_style_objectives.json` (weight 8), `image_nca_coral_style_objectives_w2.json` (weight 2), and `image_nca_coral_factorial_objectives.json` (full 2×2). The first two runs used the same pixel-only reference, and these are not independent rerandomized trials.

References: Niklasson et al., [Self-Organising Textures](https://distill.pub/selforg/2021/textures/) uses image statistics from a pretrained visual network, unlike our local derivative-feature Gram matrix. Mordvintsev & Niklasson, [μNCA](https://arxiv.org/abs/2111.13545) motivates a compact neural rule but does not validate these new control objectives.

## Pinned Tiny3D: isolated, failed compatibility build

The selected MIT-licensed Tiny3D snapshot is `HailToDodongo/tiny3d` commit `9356c0fdc52075b1617ccf46b0a5bfc4bc9cbc5c`, selected source locally preserved under the private N64 research corpus. Its original archived Game Jam libdragon pin is `ac597ad386503005948f48e583e0bcf8c8c63782`. No new external download, second Git checkout, or SDK installation was made.

A **disposable copy** was made only at `/Volumes/NVM/Tensor64-Private/working/neural-dream-tiny3d-compat-20261020/source`; build log under `.../build.log`. Running `make -j2` against the existing `N64_INST=$HOME/.local/share/n64-toolchain` (GCC 16.2.0) **failed**, beginning with missing SDK definitions `fm_vec3_t`, `fm_vec4_t`, `fm_quat_t`, `fm_mat4_t` expected by `src/t3d/t3dmath.h:21-24`. Cascading matrix errors follow. No library successfully qualified and no Tiny3D benchmark ROM was produced. This is an **ABI/header incompatibility** with the current installed SDK and pin, not evidence about RSP/Tiny3D speed. The archived Tiny3D source requires a matching libdragon fastmath API and staged compatible RSP/graphics build. Do not patch the production SDK or replace existing libdragon to make an unfair comparison; a future slot needs a pinned, isolated dependency closure.

## Next steps

1. Preserve SC64 ownership. Under a **new explicit released slot** and successful mandatory origin guard, collect `mesh144` + `mesh144_period6` A/B, plus replicate `192` and `full`, with video/visual review if authentic hardware capture can be arranged. The current first `mesh144` attempt is guard-blocked, NOT a physical result.
2. If the combined 144-triangle/cadence control approaches 60 FPS, judge silhouette fidelity versus 192/256-triangle geometry with the cycling learned indexed textures. Do not accept an obviously faceted sculpture merely for a frame-rate target.
3. Preserve the working NCA anchored/long-horizon candidates as opt-in. Evaluate richer perceptual features (possibly image-embedding losses in bounded offline CPU training, subject to explicit model provenance), explicit motion entropy/oscillation goals, held-out initial conditions, and independent human visual preference. Handcrafted Gram alone is insufficient.
4. For a fair Tiny3D benchmark, qualify exact Tiny3D+libdragon source/toolchain in separate scratch, verify ROM correctness, then compare **the same neural texture, exact 256-triangle mesh, depth and palette geometry** with matched physical runs.
5. Actual HDMI/VI capture hardware is still missing. Do not relabel RDP framebuffer diagnostics or the Mac webcam as HDMI evidence.

**Validation gate at the end of this increment:** all 25 scoped host tests pass; 10 physical captures independently verified; 2 remaining attempts correctly classified as blocked and not attempted. All changes confined to `experiments/neural_dream_sculpture` and this source note; unrelated model training, inference, Neural Composer, cloud agents, tape and other work remain untouched.

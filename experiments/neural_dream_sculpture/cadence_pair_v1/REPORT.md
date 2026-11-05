# Dream Sculpture: matched 2D texture cadence

**Partial qualification: host visuals and CPU-only EMULATOR counters are complete. Rendered Ares cost remains unavailable under the no-GPU scope. No physical session was run.**

Ten variants build from the existing `../main.c` through an anchor-checked transformation. Original model, palette and 24-wedge geometry functions are reused. The original source and other agents' work are unchanged. Raw evidence, ROMs and the video are durable at:

`/Volumes/NVM/Tensor64-Private/working/t32-cadence-v1-sol/`

The side-by-side [HOST video strip](/Volumes/NVM/Tensor64-Private/working/t32-cadence-v1-sol/side_by_side_host.mp4) is 1200×404 H.264, 256 frames at a presentation rate of 60 Hz (4.267 seconds). Every tile is labelled HOST. It is a CPU-rendered illustration, not an N64 or Ares video capture.

## Cadence recommendation

**For the requested N={1,2,4,8} sweep, use N=1 provisionally.** The recorded engineering heuristic selects the largest N with mean paired 1−SSIM ≤0.01 and p95 ≤0.03 against N=1. N=2 misses the p95 bound; N=4 and N=8 lose more detail while the measured CPU-only frame interval stays essentially unchanged. These thresholds express a fidelity preference, not validated human aesthetic judgement.

**The existing phase-aligned N=3 control deserves the first physical A/B.** Its host pixels are identical to N=1 because the model evolves every third frame. It uses less CPU texture preparation and upload recording. There is no reason from this experiment to change the production visualizer to N=1: the powers-of-two recommendation is conditional on that requested sweep. Keep the production default pending the later matched physical session.

All units below are **EMULATOR CPU-only** except the explicitly HOST columns. Frame values include guest framebuffer waiting. Texture upload values time CPU command recording, not asynchronous RDP execution.

| Texture cadence N | CPU-only frame ms | Texture build µs/frame | Upload recording µs/frame | HOST temporal 1−SSIM | HOST paired mean / p95 1−SSIM | Texture changes /255 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 16.6534 | 421.154 | 44.744 | 0.036301 | 0 / 0 | 85 |
| 2 | 16.6516 | 235.399 | 22.714 | 0.036136 | 0.005721 / 0.045009 | 84 |
| 4 | 16.6515 | 128.683 | 11.730 | 0.038095 | 0.016552 / 0.056261 | 63 |
| 8 | 16.6522 | 63.874 | 6.146 | 0.040588 | 0.047810 / 0.139796 | 31 |
| Existing aligned 3 | 16.6538 | 161.663 | 16.849 | 0.036301 | 0 / 0 | 85 |

N=8 reduces the measured texture-build CPU interval by 84.8% versus N=1, but produces larger, less frequent jumps. The higher temporal difference at N=8 does not establish better animation. Palette energy changes little: 0.000384, 0.000383, 0.000381 and 0.000379 respectively. All cadences retain visible spatial change in the HOST sequence; slower cadence does not freeze the palette or camera. The curve supplies no evidence of a rendered-frame speedup.

## Matched controls

`baseline_3` is 2D, CI8, image-trained fixed-point model, NCA period 3, texture-build and upload period 3, cycling palette. Each control changes one conceptual variable relative to it. A cadence changes both CPU texture reconstruction and its actual upload together. All variants initialize the texture once, including the disabled control.

| Control | Change | CPU-only frame ms | HOST temporal 1−SSIM | Texture-space palette energy | Texture changes /255 |
|---|---|---:|---:|---:|---:|
| `legacy_2d` | Upload every frame, retaining the old physical-control configuration | 16.6548 | 0.036301 | 0.000384 | 85 |
| `baseline_3` | Matched reference | 16.6538 | 0.036301 | 0.000384 | 85 |
| `geometry_only` | Flat combiner; preserve geometry, model and upload workload | 16.6538 | 0.000027 | 0.000384 | 85 |
| `palette_static` | Palette phase fixed at zero | 16.6543 | 0.033146 | 0 | 85 |
| `texture_disabled` | No texture reconstruction/upload after initialization; model still evolves | 16.6529 | 0.005260 | 0.000391 | 0 |
| `model_disabled` | No recurrent model updates; seed and cadence otherwise unchanged | 16.5791 | 0.000643 | 0.000392 | 0 |

Geometry-only is a flat field because the same-colored wedges cover the viewport; its tiny difference is a host rasterization seam artifact. Its nonzero palette energy describes retained texture-space state, which the flat combiner ignores. Palette-static still evolves spatially. Texture-disabled retains camera/palette motion but loses neural spatial evolution. Model-disabled produces a uniform texture from the original seed's constant B channel; palette cycling alone changes its color. Nonzero palette energy therefore cannot by itself prove that neural art is alive.

## What Ares does and does not measure

The local native Ares core is used headlessly with GPU acceleration **false**, deterministic entropy, Homebrew Mode and Expansion Pak enabled. There is no GUI, physical-device access or GPU dispatch. The existing CPU-only runner pattern is adapted from `scripts/demo_dryrun_sco292_v1.sh`.

The installed source's `ares/n64/rdp/render.cpp` has empty `textureTriangle`, `textureZbufferTriangle`, `shadedTriangle` and related handlers (around lines 570–604). `ares/n64/vulkan/vulkan.cpp` explicitly reports no RDP rendering support when Vulkan is disabled. Consequently:

- CP0 Count measurements of guest CPU work and VI/buffer pacing are available for all 256 frames of every variant. Count ticks are converted at 46.875 MHz.
- Upload recording is instrumented directly around `rdpq_tex_upload`; texture reconstruction has a separate interval. Skipped-call branch overhead remains in the upload timer.
- Rendered Ares frame cost and asynchronous RDP texture-upload execution cost are **unmeasured**, stored as null in the results. The near-16.65 ms values are not a qualification of textured RDP throughput.

The previous `DREAM_TEX_PERIOD` controlled only CPU reconstruction; it still called `rdpq_tex_upload` every frame. The experiment adds a separate `DREAM_UPLOAD_PERIOD` and a genuine frozen texture control. TLUT upload remains every frame in every variant. No isolated RSP/RDP utilization claim is made.

## Comparison with existing physical controls

The [README](../README.md) and [v5 physical receipt](../../../docs/research_notes/2026-10-20_neural_dream_v5_physical_cadence_style_tiny3d.md) report **59.83 FPS** for `2d_only`, **33.82** for the full 576-triangle scene, **46.78** for 256 triangles, **50.52** for 192 triangles, **39.87** for full-scene NCA period 6, and **33.98** for full-scene texture-build period 6. These were short physical USB-marker runs, not VI/HDMI measurements or results from this experiment.

Only `legacy_2d` matches a measured configuration: the old `2d_only` flags, NCA/build period 3 and upload every frame. Its instrumented rebuild's CPU-only Ares interval corresponds to about **60.043 frames/s**, giving a **1.0036× diagnostic Ares-CPU/physical-USB ratio** against 59.83. This ratio compares different timing observables and excludes Ares rasterization; it is not a rendered Ares-to-console calibration. The new ROM is not byte-identical to the historical physical ROM because it adds instrumentation.

`baseline_3`, the four ablations and N=1/2/4/8 each differ from the measured 2D configuration. Their matching physical FPS and rendered-Ares/physical ratios are **unavailable**. The old full-scene controls are out of domain for this 2D-only matrix. No physical FPS is assigned to any new ROM.

## Method and reproduction

The deterministic seed phase is 0.23, model cadence is 3, and frame/camera timeline is 0…255 in every run. There is no controller input. The model, palette, geometry, CI8 format and default family are fixed. `geometry_only` changes the combiner while preserving the computation as a rendering control.

The HOST adapter executes the same C model, palette and wedge functions and uses a small CPU rasterizer with bilinear indexed-texture sampling. It approximates RDP filtering, precision, antialiasing and edge coverage; it is not a bit-exact RDP model. There are no 3D geometry claims.

Per-frame CSVs record blockwise luma 1−SSIM (8×8 windows, standard C1/C2 constants), RGB mean absolute difference normalized by 255, and texture-space palette-cycle energy (mean squared RGB change under the new versus previous palette at fixed current texture indices, normalized by 255²). `paired.csv` compares each frame with N=1 at the same timeline index. The tables exclude frame zero, which has no predecessor; p95 uses nearest rank. Machine epsilon around zero is shown as zero.

From this directory, using the installed toolchains and local Ares archives:

```sh
mkdir -p /Volumes/NVM/AI_Agent_Runtime/tmp/t32-cadence
env TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp/t32-cadence GOARM64=v8.5 CGO_ENABLED=0 \
  go run . --stage all --output /Volumes/NVM/Tensor64-Private/working/t32-cadence-reproduction
```

Use `build`, `host`, `strip`, `ares`, `analyze` or `verify` stages to resume without rerunning completed stages. Source anchors deliberately fail if the original code changes. Native C/C++ compilation targets the detected Apple M2 Ultra (`-mcpu=apple-m2`, arm64); the N64 SDK supplies `-march=vr4300 -mtune=vr4300 -mabi=o64`. Effective compiler commands, architecture checks and disassemblies are retained privately. HOST wall-clock microseconds are recorded but are not used as N64 timing evidence.

Verification hashes all ten ROMs, validates every frame number and upload schedule, checks frozen texture and static palette controls, and independently rebuilds N=4 byte-for-byte. It also repeats N=4 HOST rendering and Ares execution: HOST pixels and Ares CP0 telemetry must match exactly. HOST wall-clock timing fields are naturally variable. `go vet ./...`, `go test ./...` and `go test -race ./...` cover source anchors, invariant cadence/model settings and SSIM identity/symmetry/extreme fields.

## Physical handoff and remaining work

[`physical_manifest.json`](physical_manifest.json) pins all ROM hashes and full flags, with alternating A/B/A/B schedules against `baseline_3`. It is **PLANNED_ONLY** and was not executed. These ROMs hold after frame 255; the two USB profile markers at 120 and 240 support a matched short interval, not sustained visual assessment. A later physical session needs its own current resource admission and ROM readback under the existing shared SC64 procedure.

The remaining qualification is rendered Ares frame/upload cost. The no-GPU installed backend cannot supply it. Resume that part only when a qualified CPU rasterizing Ares backend is locally available within the task's scope; use the frozen source/flags and preserve the CPU-only results as a separate evidence class. No repeated ROM builds, training, GPU use or console access is needed to review the completed host experiment.

`EVIDENCE.md`, `evidence_hashes.json`, build manifests, raw outputs and failed-attempt logs live with the private evidence. Initial SDK-environment setup, unavailable FFmpeg drawtext and stdout-prefix parsing failures were corrected; their logs are retained. No external network download, training, WRX80 action, SC64 operation or production SDK change occurred.

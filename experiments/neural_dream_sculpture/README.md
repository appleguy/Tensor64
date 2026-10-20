# Tensor64 Neural Dream Sculpture: baseline v0 and image-trained v1

Standalone experimental N64 ROM for a psychedelic neural-texture visualizer.
Lane H / graphics exploration. This project does **not** use, modify, or
block Ultra's model training or inference, and owns no permanent console slot.

## Actual ML

`train_nca.py` trains a two-channel, local reaction-diffusion surrogate (4
input features: two cell states and their 4-neighbor Laplacians; 12 ReLU
neurons; 2 output state changes). The **72 learned Q8 weights** and 14 learned
biases are compiled into the N64 ROM via `nca_weights.h`. No model is
downloaded and no inference service is needed. The Gray-Scott teacher is
procedural: the network is genuinely trained, but this is not an end-to-end
learned artist or a generative image model.

Training: 14,336 synthetic local-feature examples; 2,048 held-out, seed
20261020. Floating MSE ~0.00011596, Q8 MSE ~0.00012137, zero-prediction MSE
~0.086002. One-step Q8 MSE/zero-baseline MSE ~0.00141. Note: this
**does not** imply equivalent long-horizon fidelity or aesthetic quality.
The initial rollout converged to a uniform state. We explicitly inject
spatial perturbations every 72 neural steps; a 250-step host rollout keeps
nonzero contrast (V std ~0.04259). Periodic stimulation is non-neural,
and 2D interference phase fields amplify the neural states.

## Rendering

- Native libdragon RDPQ, not Tiny3D (not installed in the pinned SDK).
- 320x240 RGBA16 display, separate 16-bit depth buffer.
- CPU transforms and projects a deforming toroidal mesh, 24x12 quads,
  **576 depth-tested, vertex-lit textured triangles**.
- 32x32 CI8 or CI4 neural-driven indexed texture; texture re-uploaded
  every third frame, palette uploaded **every frame**.
- TLUT RGBA16: 256 colors (512 bytes) for CI8 or 16 colors (32 bytes)
  for CI4; four intersecting phase fields create swirling color bands.
- 24 background kaleidoscope wedges, smooth rotation and deformation.
- RSP performs RDPQ command processing; RDP triangle fill, depth, TLUT and
  interpolation. This v0 does **not** offload neural inference to the RSP.
- Timings logged `DREAM,FRAME` are CPU wall-clock intervals around
  model update and frame submission. They do not isolate independent
  CPU/RSP/RDP work or measure actual VI frame delivery.

A host-only visualization is produced by `preview_nca.py` in
`host_neural_rollout.png`. It shows 2D indexed-texture evolution, **not**
the 3D ROM and **not** a physical N64 screenshot.

## Build on Mac Pro

```sh
cd "/Volumes/NVM/AI Coding Projects/Tensor64/experiments/neural_dream_sculpture"
export N64_INST="$HOME/.local/share/n64-toolchain"
export PATH="$N64_INST/bin:$PATH"
"/Volumes/NVM/AI Coding Projects/Tensor64/.venv/bin/python" train_nca.py
"/Volumes/NVM/AI Coding Projects/Tensor64/.venv/bin/python" -m unittest -v test_dream.py
make BUILD_DIR=build-ci8 DREAM_CI4=0 ROM_NAME=dream_ci8 -j3
make BUILD_DIR=build-ci4 DREAM_CI4=1 ROM_NAME=dream_ci4 -j3
shasum -a 256 dream_ci8.z64 dream_ci4.z64
```

Build ROMs and raw host images are intentionally ignored; preserve local
binaries and SHA-256 in private capture records when testing on hardware.

## v1: image-trained neural sculpture and kaleidoscope (2026-10-20)

The v1 trainer uses **actual image reconstruction loss**, not the v0 local
Gray-Scott equation as its training objective. The 32×32 images are original
procedural marbling/contour targets generated in NumPy: no copyrighted image
downloads, GPU jobs or paid inference. A 4→24→2 recurrent local NCA has 144
learned Q8 weights, 26 learned biases, and 20-step backpropagation-through-time.
Held-out target-image MSE: 0.03177 (Q8), against initial-field MSE 0.08990.

For N64, `DREAM_ART=1` substitutes `image_nca_weights.h`; `DREAM_FIXED=1`
performs true integer dot products on Q8 input features and 8-bit stored
weights, with int32 accumulator and float state integration. Host parity:
6.05e-7 MSE versus Q8 float reference on held-out complete images.

`DREAM_BG_TEX=1` shares the same indexed texture/palette between the lit
3D mesh and 24 animated radial background triangles. No second texture
upload is needed. For a synchronized *diagnostic* framebuffer probe,
`DREAM_CAPTURE_PIXELS=1` reads every fourth RGBA16 pixel after
`rdpq_detach_wait`, logs 60 checksummed rows over USB, then remains idle with
interrupts enabled until the session's host-controlled AUX reboot. **Do not
turn this mode on for continuous screensaver use.** No raw USB logs are committed.

```sh
# CPU-only (uses the project's NumPy; ensure OpenBLAS stays single-threaded)
OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python train_image_nca.py --steps 340
OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python -m unittest -v test_dream.py test_image_nca.py
make BUILD_DIR=build-artfixed ROM_NAME=dream_art_fixed_ci8 DREAM_ART=1 DREAM_FIXED=1
make BUILD_DIR=build-artbg ROM_NAME=dream_art_bg DREAM_ART=1 DREAM_FIXED=1 DREAM_BG_TEX=1
# Verify each actual built .z64 SHA before sending to run_physical.py.
```

Use the checkout's `.venv/bin/python` absolute path if this experiment folder
is the working directory. Build outputs can be deleted/recreated; never
overwrite the separate Mac-owned private capture directories.

**Physical evidence and exact hashes:** see
[`docs/research_notes/2026-10-20_neural_dream_physical_v1.md`](../../docs/research_notes/2026-10-20_neural_dream_physical_v1.md).
This includes four successful real-console continuous runs, two successful
single-frame diagnostics, one preserved RSP crash in the old capture
configuration, and a fifth continuous run correctly **rejected** because
W7 acquired the SC64 lock. The verified physical framebuffer sample is
private: `/Volumes/NVM/Tensor64-Private/working/neural-dream-bgcap-20261020T175733Z/physical_kaleidoscope.png`.
It is RDP buffer content, **not** an HDMI image. Frame rate for the continuous
textured-kaleidoscope mode has not yet been measured.

The 2021 [Self-Organising Textures](https://distill.pub/selforg/2021/textures/)
work and [μNCA](https://arxiv.org/abs/2111.13545) inspired this experiment,
but the v1 implementation and its synthetic-target training are independent
and are *not* reproductions of their VGG-perceptual-loss or 68-parameter models.

## Physical hardware qualification and future experiments

Follow repository `AGENTS.md` and
`docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`. Specifically, respect the
active W7 (or other current) owner and its locked capture queue. Do not touch
the console until the higher-priority owner releases the slot. The ROM calls
`t64_crash_recovery_install()` first and links the standard crash recovery
objects; the runner acquires `sc64_session` and guarantees AUX reboot.

`run_physical.py` defaults to a no-device dry-run. After console release,
use a fresh private output directory and the ROM's actual SHA:

```sh
python3 run_physical.py --rom dream_ci8.z64 \
  --expected-sha256 "$(shasum -a 256 dream_ci8.z64 | awk '{print $1}')" \
  --output "/Volumes/NVM/Tensor64-Private/working/neural-dream-YYYYMMDD-ci8"
# When the HIL owner confirms that the physical slot is free, add --run
```

Baseline v0 CI8/CI4 and v1 float/fixed neural captures have been collected.
Do not extrapolate their FPS to the v1 textured-background variant or infer
independent RSP/RDP utilization. Remaining qualification order:

1. Wait until the W7 owner **releases** the SC64 session (our 1-second
   lock deadline already rejected a collision harmlessly).
2. Benchmark the continuous texture-background v1 ROM on the real N64, then
   visually inspect an external HDMI capture, if a capture device is available.
3. Implement matched controls: geometry-only, palette-static, texture update
   disabled, and model disabled; isolate RSP/RDP fences if safe.
4. Repeat alternating A/B sessions before a sustained FPS/quality decision.
   Only then justify Tiny3D or RSP-offloaded neural kernels.

## References and limits

- Original neural cellular automata texture generation: Mordvintsev et al.
  (2020), *Growing Neural Cellular Automata*, Distill.
- Ultra-small learned NCA: `μNCA: Texture Generation with Ultra-Compact
  Neural Cellular Automata`, arXiv:2111.13545. The implementation here is
  independent and **not** the exact 68-parameter μNCA architecture.
- The pinned libdragon installation headers `rdpq_tex.h`, `rdpq_mode.h`,
  `rdpq_tri.h`, `rdpq_attach.h`, and `surface.h` are the API source
  checked on this host.
- For Tiny3D, follow the pinned revision / rights guidance in
  `/Volumes/NVM/n64-research/skills/n64-tiny3d-development/SKILL.md`.

Open issues: CPU-side projection, no near-plane clipping (current torus
stays distant), no external HDMI capture, no isolated RSP/RDP profiler, no
matched Tiny3D proof, and no long-term independent artist-quality assessment.
One capture-only RSP queue crash is preserved in the research note.


## v2: controlled scenes and independently trained texture families

See the dated [v2 evidence and limitations](../../docs/research_notes/2026-10-20_neural_dream_v2_matrix_and_texture_families.md).
The CPU-only image trainer accepts `--family marble|coral|caustic`. Each family
has its own checked-in 144-weight Q8 header and 20-step held-out metrics.
This project trains against generated 32×32 target images, not copyrighted
artwork or an external image generation model.

```sh
cd "/Volumes/NVM/AI Coding Projects/Tensor64/experiments/neural_dream_sculpture"
export N64_INST="$HOME/.local/share/n64-toolchain"
export PATH="$N64_INST/bin:$PATH"
OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python train_image_nca.py --family coral --steps 340
OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python train_image_nca.py --family caustic --steps 340
OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python -m unittest -v test_dream.py test_image_nca.py
OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python evaluate_families.py
../../.venv/bin/python build_matrix.py --run
```

The build matrix produces independently compiled ROMs: 2D-only, 3D-only,
full composite, neural-off, static palette, two diagnostic fence modes,
64×64 CI4 coral (2× bilinear upsample from 32×32 neural state), and caustic.
Each ROM's SHA and flags are recorded in ignored `build-matrix/manifest.json`.
The 64×64 CI4 tile is 2048 bytes; with TLUT lookup enabled this fits the
available RDP texture memory, unlike 64×64 CI8 (4096 bytes).

Run the physical harness only **after the current W7 agent releases its
reserved SC64 console slot**. The one-second shared lock deadline prevents
collisions but does not itself establish lane ownership. With an allowed,
completed capture directory:

```sh
../../.venv/bin/python verify_profile.py "/Volumes/NVM/Tensor64-Private/working/<fresh-capture>"   --sha256 "<matching-ROM-sha256>"
```

`DREAM,PROFILE` times include CPU model, mesh prep, framebuffer wait and
command-recording phases; RSP syncpoint and RDP full-fence variants measure
*blocking critical-path tails*, not isolated engine utilization. USB frame
rate is not an external VI/HDMI capture. The monitored Mac Pro has no
identified HDMI capture device as of 2026-10-20.

An optional `train_image_nca.py --stabilize` runs 20/32/48-step training.
Its caustic experimental result improves 40/80-step fidelity but is worse
at 160 steps. It remains an **unpromoted, locally ignored checkpoint**,
rather than silently replacing the accepted 20-step model.


Curated palette variants additionally use `DREAM_PALETTE_STYLE=1`
(ultraviolet), `=2` (bioluminescent) and `=3` (molten). To inspect
all four palettes against all three NCA families in a deterministic,
non-physical **host** contact sheet run:

```sh
OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python preview_palette_families.py
```


## Independent 3D geometry-density control and safe batch runner (next increment)

The normal torus has 24×12 quads (576 triangles). A matched comparison
variant uses 16×8 quads (256 triangles), retaining the same neural model,
texture resolution, palette uploads and **24 background wedges**. It changes
mesh tessellation alone, so the expected benefit can be properly attributed
to 3D projection and triangle emission if measured.

The private capture batch script first validates every compiled ROM hash,
requires explicit acknowledgement that the *owner's entire SC64 reservation*
has ended (not merely a free moment between individual W7 runs), rejects
active W7/SC64 debug processes, and stops on the first failed session.
It never runs hardware in default mode:

```sh
../../.venv/bin/python build_matrix.py --run
../../.venv/bin/python run_matrix_physical.py --variants full,2d_only,lowmesh
# AFTER live W7 lead confirms release AND current lock is free:
../../.venv/bin/python run_matrix_physical.py --run --owner-released   --variants full,2d_only,3d_only,nca_frozen,palette_static,lowmesh   --seconds 16
```

Every variant uses a new `sc64_session`, preserves original private USB
and upload logs, and invokes `verify_profile.py` offline with the expected
ROM SHA and instrumentation flags. Result summaries stay under a fresh
`/Volumes/NVM/Tensor64-Private/working/neural-dream-matrix-v2-*/` folder.
There are no automatic background attempts or hardware polling.
For sufficient VI cadence assessment, an external HDMI capture device
would be needed; host-observed debug log FPS is not a VI field counter.


## Experimental Neural Dream v3 profiling controls

`DREAM_NCA_PERIOD` and `DREAM_TEX_PERIOD` independently determine neural
evolution and texture upload cadences (default 3 frames each; 6-frame
counterfactual controls), while the color palette continues changing every
rendered frame. `DREAM_BG_FAST=1` reduces repeated per-wedge trig to four
trig calls per frame plus precomputed unit-circle vectors, with a reversible
default reference implementation.

`build_matrix.py --run` now generates 17 independently built ROMs with
frozen SHA-256 hashes; `run_matrix_physical.py` preserves independent physical
captured runs only when the W7 owner explicitly releases its console slot.
`analyze_matrix.py <private-batch-folder>` compares **verified**, hashed
physical captures, clearly treating CPU blocking intervals and host USB FPS
as different from isolated RSP/RDP/VI engine utilization.

See [v3 admission and frozen predictions](../../docs/research_notes/2026-10-20_neural_dream_v3_cadence_and_bg_fast.md)
for the full physical receipt.


## v4: long-lived 144-weight texture candidates and projected 3D frontiers

The canonical physical baseline remains the **11 verified v3 SC64 captures**, not
host simulation. The v4 work is host-numerical, host-training, independent N64
ROM compilation, and source-level Tiny3D investigation. See the [dated v4
research receipt](../../docs/research_notes/2026-10-20_neural_dream_v4_long_lived_and_mesh_frontier.md)
for full provenance and rejection/promotion rules.

Two independent methods improve neural longevity without GPU or any paid
service: `evaluate_long_horizon.py` sweeps soft feedback to a **model-generated**
20-step recurrent state over 320 steps, and `train_long_horizon_candidate.py`
performs actual continuation BPTT across multiple recurrent horizons. The
first long-training run was rejected by the pre-set early-quality gate; the
second guarded trial passed its numerical gate and exported an isolated coral
candidate, **not** promoted to the default visualizer.

```sh
cd "/Volumes/NVM/AI Coding Projects/Tensor64/experiments/neural_dream_sculpture"
OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python evaluate_long_horizon.py
OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python render_anchor_preview.py
OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python train_long_horizon_candidate.py --family coral --iterations 180
OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python train_long_horizon_candidate.py --family coral --iterations 240 --shortguard
OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python -m unittest -q test_dream.py test_image_nca.py
../../.venv/bin/python build_matrix.py --run
```

Opt-in `DREAM_ANCHOR_Q8=19` snapshots the internally learned 20th recurrent
state (8 KiB) and softly biases subsequent updates toward it. Default is
`=0`. Opt-in `DREAM_FAMILY=3` loads the separately trained coral candidate.
The build matrix adds `anchor_2d`, `anchor_lowmesh`, `coral_longtrain`,
`mesh192`, `mesh144`, and `mesh144_period6`. All differ from the measured
v3 ROMs and therefore **need fresh console qualifications**. The 144- and
192-triangle expected FPS figures from `project_mesh_frontier.py` are a
two-point linear forecast, not guaranteed hardware performance.

The pinned Tiny3D research corpus provides source-code evidence for a
CPU-to-RSP vertex transform and triangle submit path. The current SDK has
no qualified `libt3d.a`/header integration, so we have intentionally **not**
vendored or built Tiny3D and have not preempted the SOL5/SOL6 console lane.
No HDMI capture adapter was identified. Host PPM/PNG previews are intentionally
untracked and never labeled as N64 HDMI images.


## v5: physical cadence, geometry, perceptual training and Tiny3D compatibility

The [v5 physical/evidence receipt](../../docs/research_notes/2026-10-20_neural_dream_v5_physical_cadence_style_tiny3d.md)
records **10 genuinely captured, independently verified v4 ROMs**, with exact
raw session evidence held privately outside Git. The comparison controls
demonstrated 2D neural animation at 59.83 FPS, the combined 576-triangle
sculpture at 33.82 FPS, 256 triangles at 46.78, and 192 triangles at 50.52.
Updating the learned NCA every 6 instead of 3 displayed frames improved the
full scene to 39.87 FPS. Updating only texture uploads half as often yielded
33.98 FPS; the neural kernel, not texture transfer, was the dominant update
expense. The independently trained coral and model-state-anchored 2D ROMs
also measured 59.83 FPS in *short* physical runs, not long-run visual quality.

The **last two ROMs were NOT measured**: `mesh144` was rejected *before
upload* by the mandatory origin/main connectivity preflight; the batch
aborted without attempting `mesh144_period6`. They require fresh SC64
ownership and hash-verified sessions. The safety controller returned the
console to the co-design lead, with no forced recovery or external process
interference. Never treat a clear file lock as proof of slot release.

For independent provenance-aware postprocessing:

```sh
../../.venv/bin/python analyze_matrix.py   "/Volumes/NVM/Tensor64-Private/working/neural-dream-physical-v4-20261020T220630Z"
```

`train_style_nca.py` provides a matched 2×2 **CPU-only** comparison of
image-pixel training versus handcrafted local Gram-style feature losses and
20-step versus 20/40/64-step horizon objectives. The perceptual-style
features are luminance, spatial derivatives and a Laplacian, **not
VGG/LPIPS or human aesthetic judgement**. An offline gradient finite-
difference test passes, but the style+temporal trial loses long-term
contrast and was **rejected**; no new weights were promoted. Reproduce:

```sh
OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python train_style_nca.py   --family coral --iterations 160 --style-weight 2 --factorial
```

The pinned Tiny3D source was compiled in a disposable *private copy* and
failed against the installed SDK due to missing libdragon fastmath types
(`fm_vec3_t`, `fm_mat4_t`, etc.). It is not linked into a Tensor64 ROM
and did not affect system headers or production tools. No authentic HDMI
capture adapter was identified; host-only PNG previews and USB pacing
must not be presented as video capture.


### Mandatory console handback after physical runs

An original N64 game/visualizer may remain visible even after data capture
and the guest debug listener have exited. An empty SC64 supervisor lock alone
does **not** guarantee that the console has stopped rendering. The batch
runner now always attempts an **additional verified final cleanup** after
any started hardware session, including batches that fail midway. It uses
the approved `scripts/sc64_console_reset.py` with a bounded one-second
SC64 lock acquisition, then verifies cartridge identity. A separately
active physical owner prevents that cleanup instead of being reset. The
private `console_cleanup.log` and `summary.json.console_cleanup` record
the exact outcome. The batch fails closed if final cleanup cannot be
verified; report that status to the user and current console owner.

This verifies AUX reset and SC64 responsiveness, not the actual HDMI/VI
frame contents. To finish a user-visible handoff, notify the owner and
confirm there is no continuing guest/debug activity; if a visualizer
remains on the display, use an owner-authorized console reset or
power-cycle, not a silent new benchmark run.

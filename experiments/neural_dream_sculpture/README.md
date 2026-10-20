# Tensor64 Neural Dream Sculpture v0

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

## Physical hardware qualification (still required)

Follow repository `AGENTS.md` and
`docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`. Specifically, respect the
ongoing B-P1/B-P2 RDRAM owner and its locked capture queue. Do not touch the
console until the higher-priority owner releases the slot. The ROM calls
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

Do not claim frame rate, palette-update cost, or RSP/RDP speed without real
physical capture. Suggested acceptance order:

1. 10-18 seconds at 320x240 for CI8, then independently CI4.
2. Confirm USB `DREAM,START` and at least two 120-frame `DREAM,FRAME`
   aggregates; compare host timestamps to frames and check failures.
3. Inspect a real video/HDMI capture for depth correctness, seams, animation
   smoothness, palette color, texture wrapping and actual aesthetic merit.
4. Implement matched control modes: geometry-only, palette-static, texture
   update disabled, and model disabled; predefine CPU/RSP/RDP timing bounds,
   and collect multiple cold sessions. Only then optimize triangle count
   or add actual Tiny3D integration / RSP-offloaded NN kernels.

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

Open issues: v0 renders via CPU-side projection rather than Tiny3D, no
perspective-clipping for near-plane geometry (current torus stays distant),
no measured FPS, no hardware screenshot, no isolated RSP/RDP profiler,
and the neural dynamics require explicit reinjection to stay alive.

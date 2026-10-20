# Neural Dream v2: matched geometry LOD and fail-closed physical matrix harness

Date: 2026-10-20 (PDT). Lane H, scoped visualizer continuation from owner-requested commit `3a50890`. **Status: HOST-VERIFIED ONLY; no new physical-console capture.**

## Console admission verdict

W7 is still the active owner of the physical SC64 console. Live Mac Pro process evidence at ~13:05 PDT showed `scripts/run_w7_overlap_v1_physical.py` running ROM B v3 session 16 (`.../20261020-130238_bv3_s16`), with `sc64deployer ... debug --no-writeback` also active and the shared `/tmp/tensor64-sc64-supervisor.lock` used by the session manager. The current W7 lead cursor reserves a 24-session campaign. **A free lock between W7 sessions is not a release.** No new Neural Dream guest upload, AUX reboot, hardware measurement or outside-queue console access was attempted. All prior (v1) physical results remain cited in the previous physical receipt; do not confuse old ~34–35 FPS measurements with the unmeasured v2 matrix.

## Changes

- Added compile-time `DREAM_MESH_U` / `DREAM_MESH_V` with guards. Default remains 24×12 quads = 576 depth-tested triangles; `lowmesh` builds 16×8 quads = 256 triangles, a 55.6% triangle reduction. Both retain the **same fixed 24-wedge background count** (`DREAM_BG_SLICES=24`), neural family, pixel format, color cycling, depth format and display resolution. This removes the previously discovered confound that used the same segment count for both background and sculpture.
- Extended `build_matrix.py` to produce a 12-variant independent-build matrix and SHA256 manifest. Distinct build directories prevent incompatible CFLAGS from sharing object files. Art/control variants: `full`, `2d_only`, `3d_only`, `nca_frozen`, `palette_static`, `fenced`, `staged_fence`, `coral64`, `caustic_full`, `ultraviolet`, `bioluminescent`, `lowmesh`.
- Implemented `run_matrix_physical.py`, default **dry-run**. An active hardware run requires `--run --owner-released`; the operator must confirm the lead's **full reservation** ended before passing those flags. The runner rechecks active W7/debug processes, verifies all ROM hashes, invokes the prior per-ROM `sc64_session` harness, verifies the exact captured guest instrumentation flags, preserves raw logs/failed captures, stops on first failure and writes summaries in *new* private evidence folders. It does not poll for W7 release, queue a background run, reset another owner's hardware or quietly overwrite evidence.
- Added host tests for matched LOD design and batch manifest SHA validation. The existing debug telemetry separates model preparation, CPU mesh/CLUT work, `display_get` wait, RSPQ recording, optional RSP syncpoint tail, and optional blocking RDP completion tail. These are CP0 **critical-path intervals**, not independent RSP/RDP hardware utilization percentages or authoritative VI field timing.
- No Tiny3D substitution was made, because the physical profile has not isolated a justification and a pinned Tiny3D build is not present in the production N64 SDK.

## Verification

- `OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python -m unittest -q test_dream.py test_image_nca.py` in `experiments/neural_dream_sculpture`: **14 tests passed**.
- `../../.venv/bin/python build_matrix.py --run`: **12 native ROM builds passed**, with unique per-variant SHA256 in ignored `build-matrix/manifest.json`. Example recorded artifacts after final rebuild: `full` SHA prefix `b6ca230af245ee9d`; `2d_only` `40af2f30228393bd`; `lowmesh` `90b5ad2a05ee8086`. Use the full current digest from the manifest when running.
- Dry run: `run_matrix_physical.py --variants full,2d_only,lowmesh --seconds 16` printed a non-hardware plan; intentional `--run` without `--owner-released` was rejected before hardware access.
- No GPU workloads, production inference, tape, Neural Composer, other agents' dirty files, or co-design sessions were modified.

## Predictions registered before physical measurements

These are **hypotheses**, not observations. Holding the NCA and 320×240 display fixed, 2D-only should reduce CPU geometry/RSPQ triangle-submission cost relative to full, and 256-triangle lowmesh should reduce CPU command emission relative to 576. Whether either exceeds 40 or 60 FPS is unknown. If `fb_wait_us` dominates, VI/buffer or RDP fill throughput may be the limiter rather than CPU geometry. Synchronous fence variants deliberately remove CPU/GPU overlap, so their end-to-end FPS cannot be used as the normal optimized FPS.

### Next physical slot, only after confirmed W7 release

From the canonical project checkout:

```sh
cd "/Volumes/NVM/AI Coding Projects/Tensor64"
bash scripts/check_upstream_main_only.sh
cd experiments/neural_dream_sculpture
../../.venv/bin/python build_matrix.py --run
../../.venv/bin/python run_matrix_physical.py --variants full,2d_only,lowmesh
# After verifying lead handoff, no reserved SC64 slot, and no active SC64 job:
../../.venv/bin/python run_matrix_physical.py --run --owner-released --seconds 16 \
  --variants full,2d_only,3d_only,nca_frozen,palette_static,lowmesh,fenced,staged_fence,coral64,caustic_full,ultraviolet,bioluminescent
```

Verify offline `*.verified.json` and `summary.json` from the fresh private batch folder. An explicit 12-variant batch will take multiple minutes; it must not be launched while the lead's console queue is reserved. Repeat selected controls in alternating order before promoting a performance winner, and only propose Tiny3D/VI integration if justified by actual physical evidence. For visual assessment an external authorized HDMI capture device is still needed; debug USB / RDP framebuffer readback is not external video.

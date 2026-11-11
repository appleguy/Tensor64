# Neural Life V19: living-brush controller, 256×240 intrinsic cells and VU recurrence

**October 22, 2026, software-only isolated development.** Owner explicitly authorized branch/parallel checkout. Main Tensor64 working copy is protected by an active SOL10 agent worktree/strict guard; V19 is built and tested in a separate private snapshot, **not yet merged or pushed into canonical Tensor64**. No SC64 console was used without a released hardware slot. **V16** remains the last owner-approved visual output, V18 remains the physically measured CPU/RSP baseline.

## What the controller does

The original N64 controller now aims a responsive visible reticle into the **intrinsic** 128×120 (or optional 256×240) life tissue:

| N64 input | Behavior | Why |
| --- | --- | --- |
| Analog stick | Move aim directly, 23-unit deadzone, two movement speeds | Predictable control even with worn original N64 sticks |
| D-pad | Precise 1-cell steps with short delayed repeat | Pixel-accurate editing without runaway movement |
| Hold A | Plant/energize colony cells and nourish macrochemistry | Bright immediate growth, spreading fine wavefronts |
| Hold B | Clear/damage colony cells and macrochemistry | Carve canals and challenge the ecosystem |
| Tap Z | Send a growing toroidal excitation shockwave | Large, visually legible change that lasts several fine generations |
| C-Up / C-Down | Grow / shrink brush (radius 1–6 fine cells) | Fine editing to large gestures |
| C-Right | Restore medium brush size | Quick access to a predictable tool |
| C-Left | Pause/unpause world evolution (aim remains live) | Inspect and compose patterns without time pressure |
| L / R | Cycle biome backward/forward **without resetting cells** | Live palette / reaction character exploration |
| Start | Regenerate current biome, recenter cursor and reset brush | Predictable clean restart |

Implementation is in `life_controls.h`, pure C with no libdragon dependency. Every brush stroke affects both fine phase planes to survive band swaps and updates persistent excitation. Macroscopic reaction cells also receive physical-scale changes. Z-ring effects are applied **after** computing a fine band and advance in age **once per full fine generation**, not once per partial-screen paint. The N64-facing mapping is in `main.c`.

`life_cursor.h` renders a tiny fixed-color circular aiming reticle, restoring the previous position from the simulation texture and static version cells. Only small cache-line ranges are written back. Static reticles are **not** redrawn every frame: a new overlay is needed only when moving, changing mode/tool, or when the containing band repaints. This respects the single cached 256×240 RGB5551 framebuffer; no Z buffer, second display surface or RDPQ requirement is introduced. Actual original-N64 cache/VI responsiveness and input feel are **not yet owner-tested**.

## Higher intrinsic resolution

Optional `LIFE_FINE_DOUBLE=1` raises phase, afterglow, mote density/trail and texture geometry from **128×120 = 15,360 cells to 256×240 = 61,440 cells**, a **4.0× increase** over V18 and **20.0× V16's 64×48 microdomains**. The full-resolution mode maps one simulation cell to one physical display pixel. Its independent build uses **ten 24-row update bands** and *12,288 framebuffer bytes written back each displayed iteration*. The 128×120 variant uses five 24-row bands and 24,576 bytes flushed per iteration. This is a **software writeback byte count**, not measured external bandwidth or an N64-wide cache miss rate.

- Compiled CPU-only V19 128×120: ELF BSS **170,056 B**, ROM SHA-256 `2e71917cd60e436fa7b51d5466f2e3567f069c002a6d409dcff79960d4c784fa`.
- Compiled CPU-only V19 256×240: ELF BSS **446,536 B**, ROM SHA-256 `c66e256924281990d5f4e3791c27b0001d6a5951212ca5cfcf6a3bda26281324`.
- Single visible framebuffer remains **122,880 B**, no second/depth buffer.
- The `V19` fixed-cell label doubles its glyph scale in native-pixel mode to remain legible.
- 256×240 is **CPU-only** for now. The V18 scalar RSP tile oracle and address/seed packing are for 128×120, and an explicit compile-time guard prohibits misusing them at the enlarged geometry.

Two separate **12-second Ares smokes** both reached 480 guest display iterations and 160 macro steps, with no reported crashes, but these are *emulator results*, **not physically measured rates or video quality**. Moreover, the same 480 display iterations correspond to 96 full fine generations at five bands versus 48 at ten bands. Ares equal progress is **not evidence that 256×240 is physically free**. Raw metadata/logs: `/Volumes/NVM/Tensor64-Private/working/neural-life-v19-controls-resolution-ares-20261022/`.

## First actual RSP vector-stage experiment

The `rsp_fine_vec.S` opt-in overlay retains the proven **64×8 scalar eight-neighbor phase search and SP DMA packet**, but batches the eight **afterglow recurrences** through eight 16-bit RSP vector lanes. This is **genuine RSP VU arithmetic for the recurrence**, *not* full-neighbor vectorization and not a maximum-throughput design. No packet format or output ABI changes were introduced.

The standalone RSPQ numerical probe compiled and passed **16/16 Ares guest cases**, each checking 512 new phases and 512 new excitation bytes. The vector recurrences matched the CPU oracle exactly.

Matched emulator probe comparison, 16 identically seeded cases each:

| Ares guest CPU Count ticks/tile | Scalar baseline | VU recurrence |
| --- | ---: | ---: |
| Median | 43,246.5 | 45,060.5 |
| Mean | 43,220.6 | 45,025.1 |
| Mismatched output bytes | 0 | 0 |

The VU recurrence **regresses by 4.18% median end-to-end in Ares** (higher ticks are worse). CPU packing of 8 scalar neighbor-count/kick values plus VU setup and extraction outweighs its benefit. This is **not a physical-console result**, and no throughput win may be claimed. ROM vector probe SHA-256 `cc0e4d821621d39534cfd98c7a19cfaa5ca91cd30a5ae1ca97d8f32a6b10b534`. Raw Ares logs: `/Volumes/NVM/Tensor64-Private/working/neural-life-rsp-v19-scalar-vu-ares-20261022/`.

**Next vector initiative:** replace the *eight-neighbor phase search itself* with eight-lane vector comparisons; consider 32×8 or 64×8 tiles with a lane-packed 16-bit halo, and measure preprocessing/DMA/queue cost. The scalar V18 was physically measured **6.8% slower than CPU-only**, so vector unit usage alone is not an accepted performance milestone. Seek correct real-N64 end-to-end speedup in **full fine generations per second**, with frozen controller playback and the same screen/band settings, not isolated VU throughput.

## Validation and owner acceptance gates

Run `python3 -m unittest -v test_fullres test_life_controls test_life_cursor test_rsp_fine test_fine_world test_life test_visuals test_capture`: **19/19 host tests pass**. The added tests compile and run the exact C gesture, reticle, and native-resolution simulation helpers, including deadzones, repeat timing, reset/mode/pause, dual-plane brush, wrap, toroidal pulse, static label, canaries and 10-band equivalence. Guest/Ares smoke covers the ROM's idle input path, **not human controller feel or every press**.

The original owner-approved V16 .z64 binary was not edited. Physical tests still needed, *after an explicit H-lane console release*: confirm joystick/DPAD deadzones and speed, visually engaging A/B/Z response, pause, small label, intact VI cache coherency and no stale cursor ghosts; measure 128×120 vs 256×240 CPU physical timing. Probe the VU recurrence on real hardware only after numeric regression is acceptable to pursue. Auto-park promptly when evidence complete.

## Building the isolated source

Isolated source root: `/Volumes/NVM/Tensor64-Private/working/neural-life-controls-v19-isolated-20261022`. Export `N64_INST=$HOME/.local/share/n64-toolchain` and prefix `$N64_INST/bin` to `PATH`.

```sh
cd /Volumes/NVM/Tensor64-Private/working/neural-life-controls-v19-isolated-20261022/experiments/neural_life
# Real-time interactive high-resolution CPU art
make BUILD_DIR=build/controls_v19_half_final ROM_NAME=neural_life_v19_half \
  LIFE_HIRES=1 LIFE_CPU_ART=1 LIFE_COMPACT_VIDEO=1 LIFE_CPU_CACHED_FB=1 \
  LIFE_MICRODOMAINS=1 LIFE_CLEAN_ART=1 LIFE_SEPARATE_CADENCE=1 \
  LIFE_MACRO_PERIOD=3 LIFE_MICRO_PERIOD=2 LIFE_VERSION_TAG=19 \
  LIFE_VERSION_CELLS=1 LIFE_FILAMENTS=0 LIFE_FINE_WORLD=1 \
  LIFE_FINE_DOUBLE=0 LIFE_RSP_FINE=0 LIFE_FINE_BANDS=5 \
  LIFE_WAIT_MS=0 LIFE_PROFILE=1 LIFE_INTERACTIVE=1 LIFE_CAPTURE_PIXELS=0

# Use the same flags but change LIFE_FINE_DOUBLE=1,
# LIFE_FINE_BANDS=10, unique BUILD_DIR and ROM_NAME for 256x240.

# Guest RSP vector afterglow correctness probe
make -f rsp_probe.mk BUILD_DIR=build/rsp_vec_v19_probe \
  ROM_NAME=neural_life_rsp_vec_v19_probe LIFE_RSP_VEC=1
```

## Integration handoff

This is an independently validated feature prototype. **The strict canonical repository preflight failed because another agent-owned worktree was active**, not because of failing V19 unit/build tests. Do not alter, merge, remove or rebase the SOL10 agent branch to make room. When normal main-only repository policy is restored, review the isolated patch against the new canonical head, rerun host builds, then commit/push scoped Neural Life changes only. V19 cannot be called repo-integrated until that occurs.

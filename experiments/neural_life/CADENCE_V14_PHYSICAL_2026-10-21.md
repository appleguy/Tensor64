# Neural Life v14: decoupled macrochemistry and fine-domain cadence (2026-10-21)

## Physical result

**Original N64 + Expansion Pak + SC64**, one 256x240x16 framebuffer,
cached CPU scanout, no RDPQ, no depth buffer. Bounded 110-second
physical-console capture ended with verified park and SC64 release.
The user had approved continued development after confirming the
v13 fine-domain display was both more interesting and faster on their TV.

| Physical guest telemetry | v11 post-reset | v13 owner-preferred | v14 decoupled |
| --- | ---: | ---: | ---: |
| Measured USB-frame cadence (FPS) | 4.5033 | **8.4309** | **10.0289** |
| Last frame observed | 1,032 | 1,008 | 1,104 |
| Display resolution | 256x240 | 256x240 | 256x240 |
| Visual domain texture | 32x32 | 64x48 | 64x48 |
| Fine-domain updates | coupled to macro | every 2 frames | every 2 frames |
| Expensive macro world updates | every 2 frames | every 2 frames | **every 4 frames** |
| Native guest crash | none logged | none logged | none logged |
| Human TV visibility | yes | yes, preferred | **not yet observed/confirmed** |

The v14 measured cadence improves **18.95%** over v13, and 2.23x over v11.
Because macrochemistry updates half as frequently, this is *not* a
quality-neutral optimization. Fine-scale cyclic domains still update
every second rendered frame, while the 32x32 hybrid neural+reaction
world evolves more slowly. Preserve v13 as **aesthetic baseline** until
the owner compares them visually, and avoid silently promoting a mere
speed improvement as better art.

Exact v14 ROM: `experiments/neural_life/neural_life_cadence_v14.z64`,
SHA-256 `6b96225a7b6856c9173ae4cce116ec7b5abc78dd23f5488a61794cbdd21682f8`.
Raw private capture:
`/Volumes/NVM/Tensor64-Private/working/neural-life-cadence-v14-physical-20261021/`.
Raw `usb_log.txt` SHA-256
`62d3353efafb24d43fbf050a685387632de8c7bdbc5fc4ca72c70e43fee9ea5e`.
46 time-stamped monotonic `LIFE,CPU_ART_FRAME` markers; computed using
first/last independent host USB timestamps. Do not interpret as 10-Hz
VI refresh or HDMI-recorded video.

**Important historical capture metadata caveat:** v13 and v14
`meta.json.status` were incorrectly written `incomplete`, because
the pre-fix parser relied on `visible` in the ROM filename or a
one-time START message that the USB listener sometimes missed.
The full frame markers, exact ROM SHA and clean teardown remain valid
evidence. Updated `run_physical.py` now classifies **by repeated
`LIFE,CPU_ART_FRAME` markers**. Preserve the old raw metadata unchanged;
do not misrepresent it as completed numerical model verification.

## Control and build

The optimization is opt-in with build flags:
`LIFE_SEPARATE_CADENCE=1 LIFE_MACRO_PERIOD=4 LIFE_MICRO_PERIOD=2`.
Previous v13 code path remains unchanged when
`LIFE_SEPARATE_CADENCE=0`. All options preserve one 120 KiB video
buffer and no depth surface. The cyclic fine-domain layer remains a
small 64x48 double-buffered **simulation state**, not additional
video framebuffer memory. Model weight ring buffering remains untouched.

```sh
cd "/Volumes/NVM/AI Coding Projects/Tensor64/experiments/neural_life"
export N64_INST="$HOME/.local/share/n64-toolchain"
export PATH="$N64_INST/bin:$PATH"
make BUILD_DIR=build-cadence-v14 ROM_NAME=neural_life_cadence_v14 \
  LIFE_HIRES=1 LIFE_CPU_ART=1 LIFE_COMPACT_VIDEO=1 \
  LIFE_CPU_CACHED_FB=1 LIFE_MICRODOMAINS=1 LIFE_CLEAN_ART=1 \
  LIFE_SEPARATE_CADENCE=1 LIFE_MACRO_PERIOD=4 \
  LIFE_MICRO_PERIOD=2 LIFE_CAPTURE_PIXELS=0
```

Ares smoke: 9 seconds, frame 96 reached, correct decoupled
configuration, no reported guest crash. Physical run has independent
authority for timing. All 14 scoped host tests pass.

## Next experiments

1. Ask owner whether v14's faster small-scale dynamics improve the
   *appearance* relative to the v13 ROM they liked.
2. If yes, consider eliminating repeated 4x5-pixel expansion loops
   with a cached one-row fanout and `memcpy` for the other rows,
   carefully testing actual VI scanout and single-buffer cost.
3. If the v13 colony growth felt more alive, try
   `LIFE_MACRO_PERIOD=3` with v13 micro cadence and compare
   physical FPS plus longer-run evolution, or accelerate its macro
   chemistry without reducing tick frequency.
4. Later, test true 128x96 fine texture *only* if RAM, RDP TMEM
   compatibility (in optional RDP mode), frame rate, and appearance
   remain acceptable. No unjustified visual-performance extrapolations.

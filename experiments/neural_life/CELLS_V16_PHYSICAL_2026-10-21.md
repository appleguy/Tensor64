# Neural Life v16: cell-fixed version badge, no seam filaments (2026-10-21)

## Owner observation, physical N64

**Owner physically observed v16 on their television**, describing it as looking great, reporting that both the previous flickering version indicator and the anomalous cell-edge filaments were fixed, with good performance. This is a direct human TV observation, distinct from the logged frame cadence or emulator results. v16 is **the latest owner-approved visual baseline**. The v13 and v15 exact build recipes and private evidence remain retained for comparisons.

V16 preserves the 32x32, eight-state-channel hybrid learned/Gray-Scott macro world and 64x48, 16-phase cellular microdomains. Macrochemistry advances every **3** frames and fine-domain tissue every **2** frames. It uses one 256x240x16 120 KiB framebuffer, cached CPU stores with writeback, no second display framebuffer and no Z allocation. User-approved visuals remain full-screen; no color bars or progress strips.

### Fixes relative to v15

- The version label is now **fixed 3x5 cell glyphs** that spell `V16`. Its cells are initialized once and drawn with constant RGB5551 colors into the existing 64x48 texture grid's 4x5 screen-pixel cells. No moving translucent backdrop or per-frame pixel text rasterization. No RDPQ or extra framebuffer required.
- Experimental discontinuous one-pixel excitatory filaments are disabled (`LIFE_FILAMENTS=0`); v15 had `LIFE_FILAMENTS=1`. This removes the most plausible source of odd seams at cell edges.
- These fixes are user-confirmed together. The separate individual causal contribution of each change is not isolated by a controlled two-factor study.

### Exact console measurements

| Original N64 + Expansion Pak; USB frame telemetry | v13 | v14 | v15 | **v16** |
|---|---:|---:|---:|---:|
| Measured frames/s | 8.431 | 10.029 | 8.846 | **9.346** |
| Last completed guest frame marker | 1008 | 1104 | 1152 | **1152** |
| Last neural macro simulation step | 504 | 276 | 384 | **384** |
| Guest crash in raw log | no | no | no | **no** |
| Owner visually qualified | yes, preferred at that point | not separately | yes, flagged artifacts | **yes, fixes confirmed** |

V16 is **5.6% faster than v15**, with the same 3:2 update scheduling and no reported guest crash. V14 was faster because its macro chemistry ran less frequently, so its 10 FPS should not be called superior to v16's visual evolution. All these FPS are USB frame-marker rates from a physical N64 session, **not actual analog video FPS**.

Raw physical capture: `/Volumes/NVM/Tensor64-Private/working/neural-life-fixed-cells-v16-physical-20261021/`.
- ROM SHA-256: `5cf3adf7b396c4e508a5b9a63b80161e3b3bb36c47458508ba2ea512aad17426`.
- Raw `usb_log.txt` SHA-256: `0a581fdeda9e0bcc7131d5d16144946a4a85cb68fb8c3b15fc127b16d047837f`.
- 48 monotonic frame markers, 120.7 s first-to-last USB interval, bounded 125-s physical run, metadata `captured`, verified idle park and lock/reservation release after capture.
- Ares 12-s functional ROM smoke: v16 build logged and 120 frames without reported crash; 14 scoped host tests passed.

### Build and reproduce

```sh
cd "/Volumes/NVM/AI Coding Projects/Tensor64/experiments/neural_life"
export N64_INST="$HOME/.local/share/n64-toolchain"
export PATH="$N64_INST/bin:$PATH"
make BUILD_DIR=build-cells-v16 ROM_NAME=neural_life_cells_v16 \
  LIFE_HIRES=1 LIFE_CPU_ART=1 LIFE_COMPACT_VIDEO=1 \
  LIFE_CPU_CACHED_FB=1 LIFE_MICRODOMAINS=1 LIFE_CLEAN_ART=1 \
  LIFE_SEPARATE_CADENCE=1 LIFE_MACRO_PERIOD=3 LIFE_MICRO_PERIOD=2 \
  LIFE_VERSION_TAG=16 LIFE_VERSION_CELLS=1 LIFE_FILAMENTS=0 \
  LIFE_CAPTURE_PIXELS=0
shasum -a 256 neural_life_cells_v16.z64
```

Version label is **opt-in** and ties to `LIFE_VERSION_TAG`. Future visually tested variants must set both `LIFE_VERSION_TAG=N` and `LIFE_VERSION_CELLS=1`, updating the N only for a new build. Old ROM binaries are not altered and will not magically display labels. The visual cell label is a compile-time constant, deliberately not a live progress status.

## Next experiment ideas (not yet qualified)

- Improve the coherent movement of fine domain edges instead of adding discontinuous 1-pixel highlights. Maintain v16's no-seams behavior.
- Seek larger subcellular spatial frequency by testing a 128x96 cyclic tissue but **retain 64x48 presentation** until the physical N64 performance/memory effects are measured.
- Keep owner-visible stable build labels and preserve v16 as a fast regression/rollback ROM. For any new physical run, obtain Lane H release, reserve, record USB evidence, then auto-park and release. Console lock/reservation were released after this v16 run; the codesign lead has its separate MoE job queued to use the shared console when available.

# Neural Life V15: version label and filaments on original N64 (2026-10-21)

The owner observed **V15** on their television. The corner label flickered noticeably; some boundaries between cellular tiles looked unnatural. Overall appearance was positive. The moving-background translucent label plate and deliberately discontinuous 1-pixel filaments are suspected, but not proven causes.

V15 added a 2x 5x7 pixel `LIFE V15` label over a translucent animated plate, 1-pixel excitable filaments across the 64x48 cellular grid, and a 3-frame macro / 2-frame micro update cadence. The **single cached 256x240x16 framebuffer** and no-depth policy remain unchanged.

**Real N64 telemetry:** 8.846 FPS, 48 independent monotonic USB frame markers, last frame 1152, no recorded crash. 130-second SC64 lock session ended with `captured` meta status, verified idle park and reservation release. ROM SHA-256 `fd980312a8c12d930b88921d1b66b883191c8602bf12faa68ec132a5e78a4e6e`. Private physical data `/Volumes/NVM/Tensor64-Private/working/neural-life-filaments-v15-physical-20261021/`, USB SHA-256 `5ca0b80ed5d0b563f53f0307ce452a57ce7d43aa2d0c67fc99978a00635b684f`. Separate Ares 12-second functional test and 14 scoped host tests passed.

Exact build flags: `LIFE_HIRES=1 LIFE_CPU_ART=1 LIFE_COMPACT_VIDEO=1 LIFE_CPU_CACHED_FB=1 LIFE_MICRODOMAINS=1 LIFE_CLEAN_ART=1 LIFE_SEPARATE_CADENCE=1 LIFE_MACRO_PERIOD=3 LIFE_MICRO_PERIOD=2 LIFE_VERSION_TAG=15 LIFE_FILAMENTS=1 LIFE_CAPTURE_PIXELS=0 BUILD_DIR=build-filaments-v15 ROM_NAME=neural_life_filaments_v15`.

**Next A/B:** draw `V16` as a few fixed-color 64x48 texture cells (not a per-pixel translucent plate), and disable the experimental subcell filaments. Compare TV result with V15 and user-preferred V13. Preserve historical ROM/exact source before modifying.

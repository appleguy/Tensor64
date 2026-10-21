# Neural Life v13: visible organic microdomains on original N64 (2026-10-21)

## Physical outcome and owner acceptance

**Owner-confirmed visible** on their actual TV after a physical N64 console Reset. The previous CPU-drawn v11 was also visible afterward, removing the rainbow header and progress bar was explicitly requested, and **the owner reported v13 significantly more visually interesting and performant** during the live run.

Both runs use one `256x240x16` framebuffer (122,880 bytes), no second display framebuffer, no Z buffer and no RDPQ submission, so the video and memory paths remain comparable. v13 adds a **64x48 texture** (versus v11 32x32), **768** moving motes (versus 256), a cyclic 16-phase 64x48 cellular microdomain update, and cached CPU writes with explicit framebuffer cache writeback. The original 32x32 eight-channel neural+Gray-Scott hybrid state still drives macrochemistry.

| Original N64 + Expansion Pak, SC64 physical USB frame markers | v11, post-reset | v13, fine domains |
| --- | ---: | ---: |
| Captured nominal run | 230 s | 120 s |
| Final guest frame observed | 1,032 | 1,008 |
| Neural simulation steps | 516 | 504 |
| Independently timestamped USB frame rate | **4.503 FPS** | **8.431 FPS** |
| Crashes reported | 0 | 0 |
| Owner television observation | Visible | Visible, preferred |
| Display buffer + separate depth | 120 KiB + 0 | 120 KiB + 0 |

**Speedup measured on original console:** 1.872x (+87.2%). This is USB-submission cadence, not HDMI output timing. The two runs were not exactly the same duration; no matched-seed aesthetics score is claimed. Relative FPS changes reflect the bundle of cached stores, integer upscaling, new texture resolution and microdomain work together, not one individually isolated optimization.

### Reproducible frozen build

`experiments/neural_life/neural_life_micro_v13.z64`, SHA-256:
`86b8ad83f4375a00c753d430db37fcd1d1e955e60b23615f0b4e8b238c8394c7`.

```sh
cd "/Volumes/NVM/AI Coding Projects/Tensor64/experiments/neural_life"
export N64_INST="$HOME/.local/share/n64-toolchain"
export PATH="$N64_INST/bin:$PATH"
make BUILD_DIR=build-micro-v13 ROM_NAME=neural_life_micro_v13 \
  LIFE_HIRES=1 LIFE_CPU_ART=1 LIFE_COMPACT_VIDEO=1 \
  LIFE_CPU_CACHED_FB=1 LIFE_MICRODOMAINS=1 \
  LIFE_CLEAN_ART=1 LIFE_CAPTURE_PIXELS=0
```

`experiments/neural_life/run_physical.py` now permits up to 900 seconds and recognizes captured CPU-video frames using monotonic `LIFE,CPU_ART_FRAME` progress markers; it always parks and releases SC64. The **original v13 run's meta.json says `incomplete`**, because the pre-fix runner incorrectly required a filename containing `visible`. Raw frame records independently establish the complete 120-second test; do not rewrite historical meta.json.

### Evidence

- Original v13 physical console raw USB + meta: `/Volumes/NVM/Tensor64-Private/working/neural-life-microdomains-v13-physical-20261021/`
- V13 USB log SHA-256: `0f063bb49c0e50673b2ff6b7e862af79b2912d1c781df76906d93c14a91b22b6`
- Original v11 post-reset physical USB + meta: `/Volumes/NVM/Tensor64-Private/working/neural-life-after-reset-visible-v11-20261021-1546/`
- V11 USB log SHA-256: `07290a8b6992526256620be9820c3d1b28c6b5c4bf948f6b45fb0e0ae2f2207f`
- Separate Ares v13 smoke: `/Volumes/NVM/Tensor64-Private/working/neural-life-micro-v13-ares/` (168 frames, no reported guest crash). Emulator is not a physical FPS authority.
- 14/14 host unit tests pass.
- N64 session ended by guaranteed idle park and the SC64 lock/reservation released.

## Next step

Preserve and avoid altering v13 physical source/protocol until its exact commit is retained. Add an **optional** independent fine-domain animation cadence so the neural macrochemistry can be updated less often while smaller cells still evolve. Repeat the same 256x240/16bpp CPU cached presentation and profile against the 8.431 FPS v13 physical baseline. The user wants finer structures and novel alien-life motion, not neural architectural demonstrations.

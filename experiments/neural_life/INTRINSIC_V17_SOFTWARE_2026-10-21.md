# Neural Life v17 software-only: intrinsic fine tissue and time-sliced display (Oct 21, 2026)

## Status, goals, scope

**Compiled, host-tested, Ares-tested, NOT run on a physical N64, and NOT TV-visibility or physical-FPS qualified.** The co-design lead holds the real SC64 for independent ML benchmark work. No SC64 upload/lock, unrelated code change, microcode deployment or hardware reservation was made here. **The owner-approved V16 256x240 ROM is unchanged and remains the aesthetic/performance rollback baseline.**

The owner explicitly redirected development away from blurring enlarged pixels toward finer intrinsic dynamics, organic filaments, incremental screen refresh, hardware-resource scheduling and CPU/RSP/cache utilization.

V17 makes one conservative CPU-native step on that roadmap:

- **128x120 living fine tissue, 15,360 independently simulated phase cells** rather than V16's 64x48, 3,072 phase cells. That is **5x as many phase cells** (not 4x; dimensions are 2x and 2.5x, respectively). Each cell maps exactly to a 2x2 pixel square of the unchanged 256x240 16-bit VI framebuffer. The 32x32, eight-channel hybrid neural/Gray-Scott macrochemistry remains intact.
- Each intrinsic cell has a **persistent 8-bit excitation/afterglow value**. Cyclic competition uses eight neighbors, local activator-driven spontaneous nucleation and phase wavefronts. Filament-like behavior is carried by the *simulation field*, not discontinuous one-pixel graphics overlays. This is a procedural high-resolution tissue coupled to the small learned macroscopic model; **no additional NCA neural weights have been trained**.
- Compute the fine state in **two deterministic horizontal bands** by default, 60 tissue rows / 120 screen lines each frame. Separate old/new phase arrays hold stable source snapshots until all bands complete, then swap. A 32x32 macro-driver/light snapshot freezes large-scale excitation within the same sweep. Host native-C reference verifies that independently updated bands match a one-shot whole-world update for the same input. Optional `LIFE_FINE_BANDS=4` tests four 30-row passes.
- **Incremental VI scanout:** Only dirty band pixels are repainted using 32-bit paired RGB5551 stores; only that contiguous band's CPU D-cache lines are written back for VI to scan. At two bands, **61,440 framebuffer bytes flushed/frame** versus V16's **122,880 bytes/frame**; four bands flush 30,720 B/frame. This is a software allocation/operation count, not a measured RDRAM bus throughput improvement.
- Avoid an intentional 55-ms frame delay (`LIFE_WAIT_MS=0` in opt-in V17); use `TICKS_READ()` around macro, phase, CI8 texture generation, and paint/writeback. Every 48 frames a `LIFE,PROFILE` row reports per-frame raw ticks, alongside the `LIFE,FINE` allocation and engine contract. Frame markers are still emitted every 24 frames. No extra display framebuffer, Z buffer or visual bar is allocated. `V17` stays a fixed cell-grid label.

**Resource usage, actual implementation:** CPU does the macro NCA, fine CA, visualization and VI cache flush; **RSP=0, RDP=0** in this mode, explicitly logged. CPU and RSP cannot yet be claimed to run concurrently, and no RSP throughput or VI cost improvement has been established from emulator data alone.

## ROM builds and evidence

The source uses `experiments/neural_life/main.c`, `fine_world.h`, and a `Makefile` opt-in flag group. The native V16 compatibility path (`LIFE_FINE_WORLD=0` with V16 flags) was also recompiled successfully, while the original **owner-approved, exact V16 physical ROM binary** remains untouched. Run from `experiments/neural_life` with `N64_INST` set to the local pinned libdragon toolchain.

```sh
make BUILD_DIR=build-fine-bands-v17-b2 ROM_NAME=neural_life_intrinsic_v17_b2 \
  LIFE_HIRES=1 LIFE_CPU_ART=1 LIFE_COMPACT_VIDEO=1 LIFE_CPU_CACHED_FB=1 \
  LIFE_MICRODOMAINS=1 LIFE_CLEAN_ART=1 LIFE_SEPARATE_CADENCE=1 \
  LIFE_MACRO_PERIOD=3 LIFE_MICRO_PERIOD=2 LIFE_VERSION_TAG=17 \
  LIFE_VERSION_CELLS=1 LIFE_FILAMENTS=0 LIFE_FINE_WORLD=1 \
  LIFE_FINE_BANDS=2 LIFE_WAIT_MS=0 LIFE_PROFILE=1 LIFE_CAPTURE_PIXELS=0
```

Final band-2 ROM SHA-256 **`b664ce15eb4c871c35d13302d00a60f418abfc06f55459be10ec6302f8ad4cd9`**. Final four-band ROM SHA-256 **`82aa95a27ff880cd3a3fb95cb8434341575ad8582309091a0c9ebcf8c11d8aaa`**, built with `LIFE_FINE_BANDS=4`, `BUILD_DIR=build-fine-bands-v17-b4` and `ROM_NAME=neural_life_intrinsic_v17_b4`; the other flags are identical. Both use the same V17 on-screen marker and frozen macro driver/light snapshots per sweep. Both are built, tested in Ares, and are not physically qualified.

**Tests:** 15/15 scoped host tests, including `test_fine_world.py`, which compiles and executes the *same* `fine_world.h` C functions to compare 1-, 2- and 4-band full-field states and afterglow buffers, verify guards/canary bytes, paint-region bounds and fixed version colors. No test justifies physical real-time FPS or visual-quality claims.

**Ares emulation, separate clean runs:**
- Early V17 two-band, 12s host viewing window, 336 guest frames, 112 macro steps, no guest exception. Private raw log and exact ROM hash: `/Volumes/NVM/Tensor64-Private/working/neural-life-intrinsic-v17-bands-ares-20261021/bands-2/`.
- Early V17 four-band, 12s host viewing window, 504 guest frames, 168 macro steps, no guest exception. This yields more *display frames* but fewer full fine-state generations per display frame. Private `.../bands-4/`.
- **Final two-band** after snapshot coherence + paired stores, 10s host viewing window, 288 guest frames, 96 macro steps, no exception, exact `LIFE,FINE` contract and `LIFE,PROFILE` rows. `/Volumes/NVM/Tensor64-Private/working/neural-life-v17-final-b2-ares-20261021/`.
- **Final four-band** after the same fixes, 10s host viewing window, 408 guest frames, 136 macro steps, no exception, 30,720-byte dirty writeback band and RSP=0. `/Volumes/NVM/Tensor64-Private/working/neural-life-v17-final-b4-ares-20261021/`. These are not CPU-cycle calibrated emulator benchmarks or independent visible video captures.
- Ares frame counts and raw timer ticks are **emulator behavior, not physically measured RDRAM, CPU, VI or DMA performance**. The owner has *not* seen v17's actual appearance on the TV. V16 remains the known visible art baseline.

### Resource and memory implications

The compiler reports BSS ~**170,008 bytes** for V17 band-2 versus ~**89,104 bytes** for V16; +80.9 KiB is a meaningful cost of higher intrinsic resolution. The fixed video allocation remains 122,880 bytes. Important components: two 15,360-byte fine phase planes, a 15,360-byte excitation field, a 15,360-byte texture, 2x15,360-byte particle density/trail arrays, a 15,360-byte static-version cell mask and two 1,024-byte snapshots. A fine update and display pass work on contiguous rows; much less area of the 8 KiB CPU D-cache is simultaneously needed, but the *working set exceeds D-cache* and so traffic/cache behavior must be measured on the physical CPU. Extra memory further constrains future LM/graphics coexistence; do not assume it fits in current CDB3 peak guard.

### RSP offload next, with a concrete qualification gate

RSP remains inactive in V17. To **actually** utilize the RSP usefully, build a **real excitable-tissue update microcode** rather than a dummy compute task, and validate against the shared C oracle. Proposed first unit: **64x8 phase tile** with 1-cell halo, circa 660 input bytes, 512 output bytes, 512 excitation bytes and up to 64 macro-driver bytes, plus alignment/scratch. This fits in 4 KiB DMEM with room for control, unlike staging the entire 128x120 field. Schedule:

1. CPU prepares tile + wrapped halo, writes back CPU producer cache lines, then initiates SP DMA to DMEM.
2. RSP vector lanes execute the exact 16-phase cyclic update and afterglow recurrence. CPU can simultaneously prepare a subsequent tile, update the macrochemistry, or paint previously completed bands. Do not assume overlap or bus isolation.
3. SP DMA writes phase/energy results back to RDRAM; CPU waits on the documented completion primitive and invalidates the DMA-written cache lines before using them. Record each DMA, wait, and cache operation against libdragon/runtime and pinned RSP microcode revisions.
4. Verify every numerical byte for at least 16 seeded whole-world generations, band 2/4 equivalence, wrapping, activity, guard bytes and simultaneous CPU/VI traffic. **Only promote if real-N64 total end-to-end FPS, visible behavior and contention win**; a faster isolated RSP kernel alone is insufficient.

A separate graphics path could eventually use tiled CI8 RDP uploads/RSPQ to offload rendering, but 128x120 CI8 exceeds RDP TMEM. It needs explicit tile-by-tile budget, correct detach/VI scans, and renewed physical visibility testing after the earlier black-screen/reset issue. There is **no safe automatic assumption that installing Tiny3D or invoking RSPQ means neural simulation runs on the RSP**.

## Next physical owner-choice experiment

When Lane H releases the SC64: first upload the exact final V17 two-band ROM with a bounded 2–3 minute session, watch the fixed `V17` label, evaluate whether intrinsic tendrils and large-scale ecosystem evolution improve over V16, and capture its `LIFE,PROFILE` counters, USB timestamps, crash telemetry and actual viewer feedback. Then test a rebuilt four-band variant only if the extra visual update rate is worth slower fine-generation turnover. Auto-park and release the console after evidence, without waiting for owner replies or occupying other lanes.

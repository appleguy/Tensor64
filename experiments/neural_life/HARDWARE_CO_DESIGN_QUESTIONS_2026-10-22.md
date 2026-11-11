# Neural Life hardware co-design: VI, CPU/RSP/RDP concurrency, cache and 64-bit options

**Date:** 2026-10-22. **Source:** owner asked whether N64 can display higher resolutions; requested maximum CPU/RSP concurrency, creative uses of RDP configurable color mathematics, VR4300 cache/64-bit techniques, documentation, systematic investigation, implementation, and corresponding improvements to `n64-research` skills. **Status:** research and experiments in isolated feature checkout, not canonical Tensor64 integration. Last owner TV-approved variant: V16. V20 256×240 CPU/RSP numerics and Ares benchmarks are in [V20 results](V20_VECTOR_256X240_RESULTS_2026-10-22.md). No new physical-console results unless individually noted.

## Executive engineering findings (evidence labeled)

1. **Higher VI resolution is supported** [PINNED LIBDRAGON SOURCE]. `display.h` provides 256×240, 320×240, **512×240 and 640×240 progressive**, 512×480 and **640×480 interlaced**, 16-bit or 32-bit. Custom resolution is possible subject to SDK/VI constraints. Source `/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/source/{trunk-e356bf3f56f7,preview-39d0d6096130}/include/display.h` and `src/display.c`. Do not equate a larger framebuffer with more independent simulation cells; a VI horizontal scaler can scale a smaller buffer without adding biological detail. Original N64 video DAC/modern display adapter must accept the selected video mode. Owner has previously observed black-TV issues from console state despite USB guest execution. Real TV confirmation required.
2. **One-framebuffer 16-bit footprint** [ARITHMETIC]: 256×240 = **122,880 B**; 320×240 = **153,600 B**; 512×240 = **245,760 B**; 640×240 = **307,200 B**; 512×480 = **491,520 B**; 640×480 = **614,400 B**. 32-bit formats double these amounts. All are within Expansion Pak RDRAM in isolation, but **total live model + simulation + renderer + buffers** is the real capacity constraint. Higher VI fetch bandwidth and interlace motion artifacts require physical test; high resolutions need not run at 60 fully simulated generations per second.
3. **CPU/RSP overlap can be real** [SOURCE + ARES]: `rsp_fine_vec2.c` explicitly dispatches a queued SP DMA/vector task, then `main.c` packs the next 64×8 tile on the CPU before waiting on the RSPQ syncpoint. This is a *concurrent schedule*, not proven simultaneous busy cycles throughout a frame. The macro NCA uses CPU; RSP handles the eight-neighbor excitable tissue. RDP currently **unused** in CPU-art mode. V20 scalar-to-vector probe: **3.00× fewer Ares tile ticks**; complete 256×240 V20 vector run vs CPU: **28.6% more display progress** in the matched 14-second emulator window. Physical crossover not measured.
4. **RDP color combiner is fixed-function per-fragment arithmetic** [SGI RDP COMMAND SUMMARY + PINNED LIBDRAGON]. In one/two-cycle modes the RGB and alpha combiners implement forms of **(A − B) × C + D**, with selected texture/colors/alpha/shade/environment sources, and an independent blender for incoming vs framebuffer color. It can implement **palette-index texturing, multi-source color grading, density overlays, heat/pulse glows, color diffusion-like *visual filtering* via filtered texture sampling, two-source pigments and quantized feedback**. It is **not a general random-access cellular automaton processor**: lacks per-cell neighbor gather/scatter/branching, arbitrary reduction and useful readback path. Do not claim the learned NCA or eight-neighbor update was offloaded by configuring a color combiner.
5. **Palette/TMEM opportunity** [PINNED LIBDRAGON SOURCE]: RDP has 4 KiB TMEM total, and **CI8 TLUT mode reserves the upper 2 KiB**, leaving about **2 KiB texture space per staged CI8 tile**, e.g. 64×32 = 2,048 bytes. `rdpq_mode_tlut(TLUT_RGBA16)`, `rdpq_tex_upload_tlut(palette,0,256)`, `rdpq_tex_upload_sub` and `rdpq_texture_rectangle` are pinned API leads. Native 256×240 CI8 is 61,440 bytes, 512×240 is 122,880 bytes, so tile uploads are mandatory. Texture palette must be cache-written-back and RSPQ operations must be synchronized before CPU reuses/upload buffers. A 512×240 RGB16 destination remains **245,760 B**. RDP color conversion may cut CPU pixel loops, but staging, RSP overlay context switches, TMEM updates and DP/VI contention can erase the benefit.
6. **VR4300 8 KiB D-cache, 16 B lines, direct-mapped** [VENDOR MANUAL/AGENT SKILL]. `CACHE 0x0D` can create a dirty exclusive cache line without an RDRAM line-fill **if all 16 bytes are fully overwritten before use**. `CACHE 0x11` hit-invalidate discards dirty lines without writeback. `CACHE 0x15` writeback+invalidate and `0x19` writeback preserve DMA visibility. These are potent for **small private scratch tiles only**; they do **not** make all of a 122 Ki-cell world remain cached. Conflicts occur on index `VA[12:4]`; moving/aligning input/output arrays to disjoint cache sets can reduce read thrash. Never issue `CACHE` to uncached KSEG1, invalidate dirty framebuffer before VI/RSP DMA, or assume that `Create_Dirty_Exclusive` never evicts a dirty victim.
7. **64-bit CPU operations** [VR4300 ISA]. `LD/SD`, `DADDU`, shifts and bitwise operations allow packing multiple small cells into a 64-bit word. However **branchy eight-neighbor cyclic compare** is naturally suited to the eight-lane RSP vector unit. CPU bit-slicing may help e.g. 8 or 16 4-bit phases per 64-bit word, eight-direction equality masks and population counts emulated with SWAR, but shifts across row/halo boundaries and lack of a fast scalar popcount may make it worse than simple byte loops. Propose compile-and-measure variants, not assumed speedups. Compiler `-O3`, unrolling, no-alias and 64-bit stores should be tested with inspected assembly and physical CP0 Count.
8. **Concurrency ceiling:** active RSPQ microcode occupies the RSP. RDP rasterization can proceed on the separate DP after commands have been submitted, **but an RSPQ frontend command for the next RDP tile may contend/synchronize with Neural Life microcode**. RSP instruction overlap with CPU computation is real in concept; full **CPU + RSP + RDP** pipelining requires explicit queue ownership, framebuffer handoff fences, VI scan timing and DMA/cache coherence. Avoid automatic overlay registration/interleaving until it is safe to swap tasks.

## Systematic experiment queue: controlled independent variables

| Experiment | Single change | Correctness proof | Timing/acceptance gate | Current |
| --- | --- | --- | --- | --- |
| VI-A | 256×240 → **512×240 progressive**, same 256×240 cellular world, 2× horizontal presentation | Framebuffer pixel hashes, exact mode/display dimensions, owner TV visible | VI frame pacing/scanline traffic and visual quality; may regress | Planned |
| VI-B | Actual **512×240 intrinsic cells**, native progressive, versus 256×240 | Whole-world/10-band equality; edge/wrap, cursor/label guards; RSP 16/16 + first two full generations | Full generations/s, true filament detail, 240 KiB VI buffer, memory high-water | **Implementation underway** |
| VI-C | 640×480 interlaced, smaller simulation texture first | Alternating field state, TV sync, framebuffer stability | Owner motion preference, adapter compatibility, field flicker | Investigate only; not automatic default |
| CPU-RSP-A | RSP tiling/vector SIMD vs CPU-only, identical 512×240 world and band cadence | Oracle all bytes, render hash, bounded RSPQ wait | **Physical full generations/s**, CPU/RSP stage ticks | 256×240 Ares pass; physical blocked |
| CPU-RSP-B | Alternate one-tile vs multi-tile RSPQ submission and CPU packing overlap | Immutable old buffers, output sync/invalidate, unchanged samples | SP busy/idle + CPU busy/idle timeline and end-to-end improvement | Planned |
| CACHE-A | Standard malloc/cache vs KSEG0 aligned **Create_Dirty_Exclusive** for fully overwritten private tile outputs | 16-byte guard/init coverage, byte-exact output after SP DMA, no alias corruption | Physical CP0 Count pack/submit time, CPU/PI/SP concurrent load | Planned, no speculative hardware write |
| CACHE-B | Page-color/offset spacing to avoid `(VA&0x1ff0)` conflicts among tile/texture/stack | Same seeds, identical tile output | Cold/warm cache misses & full-gen cadence | Planned |
| RDP-A | CPU RGB5551 palette expansion vs **RDP CI8 + TLUT** tiled copy to same 256/512 VI size | Compare all framebuffer pixels against independent CPU oracle before owner TV viewing | RDP queue/tile upload, DP busy and CPU freed, VI throughput; no assumed speedup | Planned |
| RDP-B | Fixed-function two-source tint and glow vs CPU per-pixel pigment/light | Per-pixel tolerances (RDP rounds/clamps), documented combiner words, image diff | Concurrent CPU/RSP stage progress + owner visual evaluation | Research |
| ISA-A | 64-bit packed field-compare/halo pack and `LD/SD` vs C byte loops | 20+ seeded generations exact including wraps | Physical Count + cache stalls and compiled instructions | Research |
| GRAPHICS-A | Update 1/10 scanout bands vs rolling RDP/CPU strips with independent VI field time | Deterministic multi-band output and complete generation stamps | Latency, tearing, temporal coherence and actual owner visual fun | Planned |

## Current pipeline and proposed concurrency advance

```text
Current V20 per 64×8 tile
 CPU:  pack tile N+1 while   [wait] [scatter N] pack tile N+2 ...
 RSP: [SP DMA + eight-lane SIMD N]      [SP DMA + SIMD N+1] ...
 RDP: idle (CPU writes RGB5551 display lines)
 VI:  scans most recently flushed single framebuffer asynchronously

Potential triple-engine plan
 CPU: prepare tile N+1 / macro NCA / control / TX light snapshot
 RSP: vector tile N, 8× parallel phase+afterglow
 RDP: rasterize CI8/palette tiles from prior completed update band
 VI:  scan last fully committed framebuffer rows
 Boundaries: CPU producer cache writeback -> SP read; SP result DMA complete
 -> CPU invalidate -> CPU texture writes/writeback -> RSPQ RDP queue
 -> RDP finish before modifying CI8 staging; DP color write -> VI display.
```

Primary authority: private local `n64-research` source notes for RSP, video timing, RDP combiner/display lists, VR4300 cache/core, and libdragon pinned tree. Compare emulator outputs separately. Raw physical evidence previously generated for V18 resides outside this checkout; do not extrapolate hardware speed from Ares.

## Promotion rule

V16 is the owner-approved TV art baseline. Do not label V21, 512×240, RDP rendering, or novel cache ops as production-ready until the physical console explicitly releases a bounded slot, exact ROM/hash exists, numerical buffer/guard tests pass, no RSPQ deadlocks appear, physical full-generation performance improves at matched resolution, and the owner sees visibly richer living structures. Free the console immediately after evidence.

# Neural Life V21: 512×240, RSP/RDP cooperation and VR4300 cache exploration

**2026-10-22; owner-directed co-design.** This is an **isolated local development branch**, not canonical Tensor64 main. **Ares and native host results only. No V21 original-N64 or owner-TV viewing test.** Latest owner-approved appearance: V16. Co-design/SOL10 controls SC64, and no upload/reservation was attempted. Read [the question/experiment inventory](HARDWARE_CO_DESIGN_QUESTIONS_2026-10-22.md) and [V20 numerical baseline](V20_VECTOR_256X240_RESULTS_2026-10-22.md).

## 1. Genuine higher progressive resolution

The pinned libdragon source supports `RESOLUTION_512x240` progressive (and higher/interlaced modes). V21 adds explicit `LIFE_FINE_WIDE=1` to enable **512×240 independent phase cells, 122,880 cell updates per generation**, a direct one-cell-per-visible-pixel image with **one 245,760-byte RGB5551 framebuffer**. Relative to V20 256×240: **2× real tissue resolution**; relative to V16 64×48: **40× cell count**. The CI8 texture and persistent afterglow each add another 122,880 B; the two phase planes use 245,760 B. RSP-variant ELF BSS ~822,548 bytes, **not an 8 KiB cache-resident working set**.

Controller coordinates and cursor clipping now adapt to 512 pixels, and version-cell glyphs remain static. At ten 24-row bands per generation, each intermediate display update covers 24,576 output bytes rather than all 245,760 bytes.

**Correctness:** 21/21 native host tests, including `test_wide_vi.py` for independent 512×240 whole-world vs 10-band equality, true pixel output, label/cursor/canary/wrap; `test_rsp_vec2.py` independently checks four exact generations at **128×120, 256×240, and 512×240**. The 512×240 integrated RSP ROM with `LIFE_RSP_VALIDATE=1` independently checked **240 tiles ×512 cells ×2 full generations = 245,760 pairs of phase+energy cell outputs**, zero mismatches; no Ares crash. ROM SHA-256 `8f6e73388f5d0066819f061f87b9fb2fb0fcef8eb84f4be361478570cb204b4f`. Raw private Ares `/Volumes/NVM/Tensor64-Private/working/neural-life-v21-wide-checked-ares-20261022/`.

## 2. CPU versus eight-lane RSP in identical 512×240 Ares simulation

Two separate 12s Ares emulator trials, same native tissue size, 10 bands, macro cadence, `V21` badge and controller idle. No intentional wait or oracle validation in the timed ROMs.

| Metric | CPU-only | RSP vector | Inference |
| --- | ---: | ---: | --- |
| Final display iterations | 288 | 288 | **No demonstrated overall frame-rate gain** |
| Full fine-world generations | 28 | 28 | Equal ecological turnover |
| Median fine-step CP0 Count ticks per display iteration | 1,449,269.5 | **653,371.5** | **2.22× fine-stage throughput; 54.9% less stage time** |
| Crashes | 0 | 0 | Emulator result only |

CPU-ROM SHA `f404d189222e597ad4233b95c97a21f36cbcf93c8ab165c54143aed146f91a56`, RSP SHA `0bb929bef5d332dbf545a19eb51394934dc89852d4028830ea5964cb87d0fe41`. Raw `/Volumes/NVM/Tensor64-Private/working/neural-life-v21-wide-matched-ares-20261022/{cpu,rsp}/`. At this resolution, CPU macrochemistry, CI8 generation, VI/scanout, submission, and synchronizations can dominate full-frame throughput; no physical bottleneck attribution is established.

## 3. Standalone RDP palette and color-combiner work (all Ares)

The RDP can accelerate **appearance mathematics**, not general CA/neural neighborhood updates. The RDPQ overlay shares the RSP with the V20/V21 vector microcode; the DP is a separate raster engine. Use the pinned libdragon `rdpq` CI8+TLUT APIs, 4 KiB TMEM with 2 KiB effectively available for CI8 when TLUT is active, requiring 64×32=2,048-byte staged tiles.

- **64×32 CI8→RGB5551**: an initial ROM crashed/asserted because the color framebuffer was not **64-byte aligned** (`src/rdpq/rdpq.c:1018`). Using `malloc_uncached_aligned(64,...)` fixed it: all 2,048 pixels exactly matched an independent CPU palette expansion in Ares. Raw failure: `/Volumes/NVM/Tensor64-Private/working/neural-life-rdp-ci8-probe-ares-20261022/`; aligned pass: `/Volumes/NVM/Tensor64-Private/working/neural-life-rdp-ci8-probe-aligned-ares-20261022/`.
- **Complete 512×240 off-screen CI8→RGB5551**: **64 RDP texture tiles, 122,880 output pixels checked, zero mismatches**, no crash. The self-contained probe separately times CPU cached+writeback, CPU uncached, and RDP TMEM upload+color raster+sync. Final aligned ROM SHA `2bd1ced4fb788fd67cf810d4cef150ccfc62b72944978e2f62963f5a648cce96`. Raw `/Volumes/NVM/Tensor64-Private/working/neural-life-rdp-ci8-wide-cache-ares-20261022/`:

| Standalone CI8 palette expansion, 512×240 | Ares guest Count ticks |
| --- | ---: |
| RDP, including 64 uploads, queue and completion wait | **79,572** |
| CPU uncached direct palette stores | 798,747 |
| CPU cached palette stores **plus writeback** | 1,554,047 |

The approximately **19.5× RDP-vs-cached+writeback** speed difference is for this **isolated test**, not a Neural Life or physical N64 FPS gain. It can differ on real hardware due to DP/VI bus contention, RSPQ overlay switching and cache emulation.
- **Configurable color multiplication:** `RDPQ_COMBINER_TEX_FLAT` with `PRIM=(192,160,224,255)` modulated 64×32 CI8 palette pixels. Independently computed RGB5551 colors agreed **within 1/31 intensity level per color channel** for every pixel; **zero mismatches outside that tolerance**, no crash. This provides a color grading/glow primitive but does not implement neighboring CA dynamics. ROM SHA `d0efa8063affa710062576f4fa44a8d94fd1e9c1ab840740743bc65b083f4749`. Raw `/Volumes/NVM/Tensor64-Private/working/neural-life-rdp-tint-ares-20261022/`.

Sources: `rdp_palette_probe.c` and `rdp_palette_probe.mk`. Do **not** describe approximate RDP combiner rounding as byte-exact tint equality.

## 4. Integrated CPU and RDP, then CPU + RSP + RDP

Opt-in `LIFE_RDP_PALETTE=1` replaces the CPU RGB5551 band expansion with RDP CI8/TLUT texture loads. It synchronizes DP completion and invalidates the RDP-written CPU cache region. The fixed-color `V21` glyph is CPU-reapplied after the RDP band (the CI8 texture itself has no static badge signal); only the glyph lines are written back. Ares 12s CPU-only fine tissue + RDP presentation got **312 display iterations**, no crash. Previous CPU-only V21 had **288** in a separate run, but this is not a stable physical or exhaustive matched multi-seed benchmark. ROM for the **pre-glyph-fix test** SHA `1c73d7603bd40d01e35f8988f6a9441da7db1b67daa52e9fe944fba3f6e708f5`; the subsequent glyph fix is built, **not externally visually confirmed**.

`LIFE_RDP_SHARED_EXPERIMENT=1` deliberately allows both vector-RSP and RDPQ overlays in the same CPU-art ROM. Pinned libdragon `rspq_init()` is idempotent, and RDPQ command ordering is preserved; **the RSP itself is shared**, so this is not simultaneous RSP microcode execution. The safe variant waits for each RDP group to complete before reusing framebuffer rows.

An early VU+RDP art run with `LIFE_RSP_VALIDATE=1` reached only **168 frames** in 12s but passed two full 512×240 CPU-oracle generations; comparing it to unvalidated VU runs was a **confounded comparison**, not evidence that RSPQ overlay switching alone caused slowdown. To isolate the presentation cadence, built **four `LIFE_RDP_GROUP_BANDS` variants** with identical code/settings and `LIFE_RSP_VALIDATE=0`:

| 11-second Ares trial, CPU + vector RSP + RDP | G=1 | G=2 | G=5 | G=10 |
| --- | ---: | ---: | ---: | ---: |
| Final display iterations | **288** | **288** | **288** | **288** |
| Complete fine generations | 28 | 28 | 28 | 28 |
| Median paint stage Count ticks per displayed iteration | 21,728 | **18,831** | 14,089 | 12,738 |
| Crashes | 0 | 0 | 0 | 0 |

Reduction in paint-stage median does **not** produce a demonstrated end-to-end gain here. G=10 displays only once per full biological generation, harming interactivity; **G=2 is the preferred next TV experiment** for responsive partial display updates. ROM hashes G1 `47aac4a912ae7abee684ffc19697ed768913deae970a5acb42fe24e9b4602b14`, G2 `5fe552e966eb9d8f84e226cfc99b5d95b804d96cc72378c5fd3d746f3e683681`, G5 `0d464ed998b5df817851a70783d3fd37ca3b82af15e0406ab35f8b428744aaf4`, G10 `a5ad0ab4a5a4c4b15a2281f49e18ee6577caeac9df7f4aea5c2d2ca4e14301c9`. Raw Ares receipts: `/Volumes/NVM/Tensor64-Private/working/neural-life-v21-triple-groups-ares-20261022/g{1,2,5,10}/`.

All these V21 video tests are Ares functional progress. They do **not** establish TV-visible output, VI field timing, actual RDP/VI cache coherency under physical memory contention, or a physically faster multi-engine pipeline.

## 5. VR4300 Create_Dirty_Exclusive and native 64-bit stores

New standalone `cache_probe_main.c`/`cache_probe.mk` exercise 2,048 bytes of **KSEG0, 16-byte-aligned**, fully overwritten scratch, comparing plain 64-bit `SD` stores and `cache 0x0d; sd; sd` per full line, both followed by CPU writeback and independently verified **KSEG1 uncached** result and guard bytes. Nine repetitions each. **Ares numerical PASS** (no corruption or crashes):

| Ares guest Count median ticks, 2,048 B | Ordinary 64-bit stores + writeback | 64-bit stores preceded by CDE |
| --- | ---: | ---: |
| Count ticks | 5,906 | **3,345** |

CDE reduced isolated measured time **43.4%** (throughput ×1.77) under Ares cache emulation. Probe ROM SHA `e9e5998ac1dc9e6e9d253ca0481fd11ec4e8c55b2a4a4d4abd998f2ec1e4b751`; raw `/Volumes/NVM/Tensor64-Private/working/neural-life-cde-cache-probe-ares-20261022/`. **Not physically verified**. Before touching production DMA tile packets, prove all 16 bytes of each line are written before interrupts/eviction/aliases can consume them; partial lines and KSEG1 targets are unsuitable. The 512×240 state is vastly larger than 8 KiB CPU D-cache. Physical CDE/ordinary comparisons and cache-index conflict experiments remain open.

## 6. CPU/RSP overlap profiler: precise next bottleneck

Added `LIFE_PIPELINE_PROFILE=1` to measure **per-tile CPU submit + SP DMA kick, CPU useful preparation of next tile while RSP runs, residual wait after prep, and completed output scatter** separately. Counters are logged only once per 480 tiles, no per-tile USB traffic in the hot region. Ares vector-only 512×240 runs give representative averages:

| Per 64×8 vector tile, guest Count ticks | Baseline producer | Opt-in `LIFE_VEC2_FAST_PACK=1` |
| --- | ---: | ---: |
| RSPQ submission and producer/DMA cache operations | ~2,984 | ~3,004 |
| **CPU pack next tile while prior RSP runs** | **~15,721** | **~14,326** |
| Residual CPU wait for RSP completion | ~673 | ~612 |
| CPU scatter output | ~6,220 | ~6,190 |

The fast packer is **8.9% faster at CPU packet preparation in this Ares test**, but end-to-end generation throughput has not been independently improved. Tiny post-preparation wait suggests CPU packet construction (halo conversion plus seed metadata) limits keeping the VU fed; **it is not a direct independently sampled SP busy-counter measurement**. This makes better packing/seed precomputation and cache-line-safe scratch a more promising next increment than deeper RSP arithmetic changes. Normal profiler SHA `1344b4bd7a28a0c97d5b9a33cc5940e63287f9be609fcbe447fafe32e9250747`, fast producer SHA `ec27798777fae994b56a8ad942bb0622d073cb49f6413441159cab552e68d064`. Raw `/Volumes/NVM/Tensor64-Private/working/neural-life-v21-overlap-profiler-{fast-,}ares-20261022/` (see actual separate directory names in the run receipts).

## 7. Unresolved engineering sequence and exact promotion gates

1. **Physical VI mode gate:** Get explicit SC64 lane release. Run 512×240 progressive V21 numerics and viewer TV check with exact ROM hashes, compare 256×240 control, then display adapter compatibility. 640×480 interlaced is supported by API but not tested and may introduce flicker. Do not replace accepted V16 blindly.
2. **RDP/CPU/RSP physical gate:** 16/16 RSP vector isolated numeric, 2-generation whole-world oracle, and independent 64-tile RDP palette probe first; then matched CPU-only, VU-only, CPU/RDP, VU/RDP G=2 full generations/s, engine busy/idle counters, VI/hardware video. Release console promptly after each bounded run.
3. **RSP packet producer optimization:** Current CPU prep ~14–16K Ares ticks/tile. Candidate precompute seed/afterglow metadata once per 512×240 generation and memcpy 64 contiguous halfwords per tile; test copy/pack/D-cache/traffic tradeoffs. More aggressive RSP DMA reshape might need a smaller-tile or alternate packed-byte layout to fit 4 KiB DMEM.
4. **Three-way scheduling beyond simple barriers:** Preserve SP/RDP overlay correctness, submit DP work asynchronously, let CPU prepare next band while DP renders prior CI8 tiles, and fence only before reusing source/destination rows. Currently safe RDP groups wait, so no demonstrated simultaneous CPU+RSP+DP occupancy.
5. **CDE on DMA scratch:** Write whole 16-byte lines before any possible use or interrupt, place packet/output buffers to minimize 8 KiB cache index conflict, obey SP DMA writeback/invalidate protocol, compare output every byte. Only promote after physical timed win and interrupt/VI stability. Keep speculative `CACHE 0x0d` disabled in default art builds.
6. **MIPS III 64-bit SWAR:** Explore four/eight-packed-cell phase comparisons and halo conversion with inspected generated `LD/SD/DADDU`, byte-equality reduction and wrap handling; no fast scalar popcount. Native host correctness and measured physical CPU/PI/RSP contention are prerequisites for adoption.
7. **RDP color and aesthetics:** Owner visual feedback on pigment/hotspot tint and pseudo-diffusion is required. The combiner is fixed-function and should never be advertised as executing the learned NCA/CA update.

Source-proven evidence is in local `/Volumes/NVM/n64-research` skills for VI, RSP/SP DMA, RDP combiner, and VR4300 cache, revised locally in commit `fcbf2d5` on 2026-10-22. SDK pinned libdragon trunk `e356bf3f56f7` and preview `39d0d6096130`. Every speed number above is **emulator Count/wall evidence unless expressly labeled physical**; none of these V21 speedups has yet been measured on a real N64.

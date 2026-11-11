# Neural Life V22: 480i, cached framebuffer alias and RSP dual issue

**Date:** October 22, 2026. **Standalone isolated local checkout** at
`/Volumes/NVM/Tensor64-Private/working/neural-life-v19-parallel-checkout-20261022`.
No canonical Tensor64 files, SC64 console sessions or unrelated lanes were touched.
Keep V16 as the last owner-TV-approved visual fallback.

## Actual 480i display mode

V22 selects **RESOLUTION_512x480**, a 512×480 **interlaced** VI framebuffer
in 16-bit RGB5551: **491,520 bytes**, one framebuffer, no Z.
Biology remains native **512×240 = 122,880 independent cells**; each cell paints
two vertical output scanlines, with ten 24-cell bands per generation.
This first 480i experiment isolates display mode from model topology.
The VI mode is interlaced; pixel doubling is **not** 245,760 independent
simulation cells. It preserves the controller, static `V22` cell-label and
edge-clipped cursor, with coordinates scaled to 480 output rows.

`LIFE_FINE_WIDE=1 LIFE_VIDEO_480I=1 LIFE_RSP_VEC2=1 LIFE_RDP_PALETTE=0`.
The first 480i Ares ROM SHA-256 was
`fe716569165a8b302ee95986e25bd9bcdbba7d3c97c071b9bd5458bf11b478a5`.
It passed the two-generation 240-tiles-per-generation oracle and no crash,
but Ares printed warnings about CPU cache operations against KSEG1.

## High-value KSEG1/KSEG0 bug: fixed

Pinned libdragon `src/surface.c:surface_alloc()` returns
`malloc_uncached_aligned(64,...)`. Therefore `display_get()->buffer` and
`tex.buffer` are **KSEG1 uncached aliases**. Previous supposed
`LIFE_CPU_CACHED_FB=1` paint paths wrote via KSEG1 and called `CACHE` on KSEG1,
which the VR4300 vendor reference does not define and Ares reports as unusual.
This affected the historical V18/V20/V21 timing interpretation. It is not a
RSP numerical error, but the old "cached" path was incorrectly labeled.

V22 explicitly uses **`CachedAddr(visible->buffer)`** for all CPU painting,
cursor restore/draw and CPU framebuffer flushes. The physical uncached display
pointer remains what VI/RDP receive. RDP-written frame rows now invalidate the
KSEG0 alias; CI8 `surface_alloc()` texture uploads **do not** issue CACHE on
their KSEG1 source. The initial `graphics_fill_screen` uses the uncached
alias and does not need a spurious KSEG0 cache writeback.

After-fix ROM SHA-256:
`ba130bda94e3201193b5f7b84556781ad528a8a406506a50b3508912af2b3460`.
Raw Ares: `/Volumes/NVM/Tensor64-Private/working/neural-life-v22-480i-cachefix-ares-20261022/`.
The prior Ares run: `.../neural-life-v22-512x480i-ares-20261022/`.
Both completed independent two-generation exact RSP numerics and ran without
logged guest crashes.

**Single 10-second Ares run, 480i, same simulation and numerics:**
- Before cache alias correction: last display iteration **192** and
  **257 KSEG1 CACHE warnings** in raw Ares log.
- After correction: last display iteration **360**, no corresponding
  KSEG1 CACHE warnings.
- **87.5% greater Ares display progress**. IMPORTANT: this wall-clock
  comparison is potentially confounded by thousands of emulator log messages,
  cache model behavior and host load. It is **not a calibrated physical
  performance win** and does not establish analog/HDMI 480i visibility.

## RSP SU/VU dual issue

Per SGI RSP Programmer's Guide rev. 1.0, the RSP can issue **one SU and
one VU computational instruction** per cycle if dependency-free; it is in-order.
Eight SIMD lanes are a separate feature. The current 64×8 tile algorithm uses
eight vector lanes but does **not** demonstrate 100% dual-issue occupancy.

A first aggressive `rsp_fine_vec2_dual.S` construction inserted next-neighbor
LQV/LRV operations between VEQ/VMRG/VADD instructions. Ares reported **474
mismatched bytes** on tile 0 and FAIL; **rejected**. Failure ROM and raw log
persist at `/Volumes/NVM/Tensor64-Private/working/neural-life-v22-dual-issue-ares-20261022/`.

The **conservative validated replacement** retains original neighbor-loop
ordering and places independent SU pointer increments between VU instructions
later in the loop. Original RSP2 and conservative variant both passed
**16/16 independent 512-cell probes**, zero mismatches and no crashes.

| Ares isolated tile median Count | Original V20 | Conservative V22 |
| --- | ---: | ---: |
| Count ticks | 14,426 | **14,217** |
| Speedup | baseline | **1.0147×** (1.47%) |

Dual safe ROM SHA-256
`3f0c612da2c91773bcdbdf104599091bb26903354e043c0e60e1b167d9a81116`.
Raw `/Volumes/NVM/Tensor64-Private/working/neural-life-v22-dual-safe-ares-20261022/`.
The alternative overlay is **probe-only** until its release is integrated into a
new full-art ROM, tested there and physically measured. No claim of saturated
scalar/vector pipelines or real-console speedup.

## Validation and physical gate

- **22/22 Neural Life host tests**, including new `test_video_480i.py`
  which checks both fields, edge/cursor/label restoration and 491,520-byte
  framebuffer guards; **3/3 Desktop Commander transport tests**.
- Neither V22 480i ROM nor V22 RSP dual variant has been run on physical N64.
  The shared console remains leased to co-design during these experiments.
  The owner is seated beside it, but a lease must not be preempted.
- When SC64 is released: run strict SHA-gated 512×480i numeric+visual baseline,
  verify video adapter accepts interlaced output, check static version label,
  controller and color; save a bounded USB capture and **park immediately**.
  For dual issue, run scalar-vs-safe exact 16 cases and full 480i renderer once
  integrated; compare physical ticks and full fine generations/second.

## Compact Desktop Commander text transport

Host helper and tests are preserved in `tools/dcx.py` and `tools/test_dcx.py`.
It sends xz/base64-compressed UTF-8 JSON with atomic scoped file writes,
SHA256/CAS protection, traversal/symlink rejection and fixed command recipes:
`status`, `diff-check`, `tests`. No arbitrary shell command in packets.
**3/3 tests pass**; see `tools/DESKTOP_COMMANDER_TRANSPORT.md`.
A local host utility can reduce quoting bugs and repeated large literal text,
but does not improve remote application transport latency or N64 throughput.

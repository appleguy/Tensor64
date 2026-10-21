# Neural Life / Tensor64 graphics-memory coexistence (2026-10-21)

## Canonical cross-lane answer

Confirmed directly with t64-codesign (its authoritative
`docs/research_notes/2026-10-19_codesign_lead_cursor.md` section
"RDRAM MAP ANSWER (14:3x)"). The current physically measured
**CDB3 g5l2 + real Engram x5 v6** language-model high-water is
**8,117,872 B out of 8,388,608 B** Expansion Pak RDRAM.
Physical slack **270,736 B**, and margin below the runtime's
**8,357,228 B stretch gate is only 239,356 B**.
The older 7,597,480 B "strict" tier is a policy/older-workload boundary,
not the 8 MiB hardware limit. The recent physical model exceeds it
by 520,392 B, and this is not an unsound allocation by itself.

The model's current measured 8,117,872 B peak is **headless**:
all physical LM ROMs disable VI and allocate **zero graphics framebuffers**.
A video-enabled model has not been physically tested yet.
The model includes **147,456 B test-only event tracing** and
**98,304 B steady-logit capture**, both absent or reducible in a
production release subject to model owner verification.
Engram K/V asset added 185,568 B; 3 PI-streamed layer ring slots,
KV cache/norms/step rows, SD buffers and code/heap/stack remain.
An updated precise component-by-component CDB3 floorplan is still
**open and assigned to the co-design lead**; the 2026-10-16
`codesign/include/rdram_memory_map.h` is for an earlier model and is
not the current runtime allocation authority.

Data provenance:
- `docs/research_notes/2026-10-21_sol11_engram_real_physical_results_v1.md` (~line 99):
  8,117,872 B measured peak and 951 ms/token with ~933 ms/token streamed weights.
- `docs/research_notes/2026-10-21_heldout_x5_v6_build_receipt_v1.md`
  (~lines 77-89): stretch limit and ring-buffer sizes.
- `docs/research_notes/2026-10-21_x5v6_physical_results_v1.md`
  (~line 53): trace and logits buffers.
- `benchmarks/n64/heldout_x5_v6/x5v6_main.c`: allocation owner.

## Strict graphics allocation

The **new Neural Life default (v10 source)** is:
- `display_init(LIFE_RESOLUTION, DEPTH_16_BPP, 1, ...)`
- Progressive **256×240**, single **122,880 B / 120 KiB** framebuffer.
- `rdpq_attach_clear(fb, NULL)` with depth tests already disabled.
- **Zero** secondary video buffers, **zero** Z/depth surfaces.
- 32×32 CI8 (1,024 B) texture and 256-color RGBA5551 palette (512 B);
  neural state has two 32×32×8×float32 arrays (65,536 B total), but
  that is **simulation ping-pong**, not duplicated display buffers.
- No change to the **3-slot PI weight ring**: its DMA staging enables
  overlapping cartridge reads and RSP work and must not be disabled
  simply because framebuffer duplication is unwanted.

### Conditional coexistence budget, not physical coexistence evidence

| Allocation | Bytes | RAM left to 8 MiB | Left below stretch gate |
| --- | ---: | ---: | ---: |
| Headless CDB3 measured | 0 | 270,736 | 239,356 |
| One 256×240×16 framebuffer | 122,880 | 147,856 | 116,476 |
| Three 320×240×16 plus Z | 614,400 | -343,664 | -375,044 |
| Three 512×480×16 plus Z | 1,966,080 | -1,695,344 | -1,726,724 |

Savings in Neural Life relative to 320×240 triple+Z are
**491,520 B / 480 KiB**. Relative to 512×480 triple+Z, savings
**1,843,200 B / 1,800 KiB**. Neither saving can be subtracted from
the current *headless model* because it never held those visual buffers.
The old Q1 double-320×240 framebuffer (307,200 B) would save
**184,320 B / 180 KiB** with the new compact display.

Removing the test trace would theoretically make a 120 KiB framebuffer
fit with **263,932 B margin to the stretch limit**, before screen
refresh interference and new alignment/runtime overhead. This is
arithmetic, not a full requalified measured combined high-water.

The 8 MiB Expansion Pak is essential to the CDB3 configuration; there
is no comparable 4 MiB model ROM. Model throughput is **PI-streaming
bound** rather than simply RDRAM-capacity-bound. Co-design lead notes
that active wide-format VI scanout can slow CPU/RSP/PI resources;
its coexistence modeling is pending and will require actual
256×240 single-buffer console testing.

## Video issue still open

The previous Neural Life 512×480 interlaced graphics ROM ran 2,400
frames with no logged guest crash, but the owner reported **nothing
visible on the television**. That physical observation overrides
unverified assumptions about the VI signal from framebuffer dumps.
Valid RDP framebuffer bytes do **not** prove HDMI/composite visible
output. The v10 CPU-only SOL5-style single-framebuffer test is
source-isolated from the RDPQ visualizer; its Ares smoke ran for
360 frames with no logged crashes and printed
`LIFE,VIDEO_ALLOC,framebuffers=1,depth_bytes=0,...`.
Neither that emulator smoke nor any USB log proves the owner can
actually see it. The hardware slot remains subject to explicit Lane H
ownership and a real-world screen observation.

# CDB3 (g5l2 + real Engram, x5 v6) RDRAM map v1 (2026-10-21 14:5x PDT)

Owner ask 14:3x 10-21 (relayed by Neural Life): the current LM memory map, and whether one 256x240 16-bit framebuffer instead of
triple-buffer+Z opens significant memory. Machine-readable: `2026-10-21_cdb3_rdram_map_v1.json` (calculator kept at
`/Volumes/NVM/AI Agent Runtime/tmp/t64-codesign/cdb3_map_calc.py`).

Labels: totals MEASURED-PHYS (`X5_FINAL,rdram_highwater_bytes=8117872,heap_peak_used_bytes=7129400,heap_total_bytes=7400136`,
capture `heldout_x5_v6/captures_sol11_g5l2/20261021-131408_s1_real_g5l2/telemetry.txt`, same value in all CDB3 captures);
components from the ELF (`build_sol11_r2_g5l2/real/g5l2/x5v6_g5l2.elf`, `mips64-elf-size -A` / `nm -S`) and allocation sites
(`benchmarks/n64/heldout_x5_v6/x5v6_main.c:840-905,1162-1197`, `sol5_pipeline_v1/sol5_video.h:28`). High-water = memory size -
heap total + heap used (`x5v6_main.c:145-152`), sampled after every token.

## Correction to the 14:3x answer

The 14:3x cursor answer said LM physical runs blank the VI and allocate no framebuffer. **That is wrong for x5 v6 / CDB3.** Every x5 v6
ROM calls `sol5_video_init()` (`x5v6_main.c:1142`): `display_init(RESOLUTION_256x240, DEPTH_16_BPP, 1 buffer)`, text, a 1 Hz timer
IRQ that redraws an 8x8 indicator, and per-case progress text. Telemetry confirms it (`SOL5_VIDEO,width=256,height=240,
framebuffer_bytes=122880,beats=254`). So a single 256x240 16-bit framebuffer **already coexists** with the LM, is inside the
8,117,872 B high-water, and its VI scanout traffic is inside the measured 950.99 ms/token. VI blanking applies to the RDRAM timing
probes (R-P3), not to the LM ROMs.

## Map (bytes; 8 MiB = 8,388,608)

| Region | Bytes | Notes |
|---|---:|---|
| PI weight ring (3 slots x 1,378,688) | 4,136,064 | cart-streamed layer weights, one slot per layer load in flight |
| Resident weights (`x5_resident.bin`) | 2,148,416 | INT4 tied embedding/LM head 8192x512 + scales + final norm |
| KV cache (INT8 codes + FP32 scales, 10 layers x 2 KV heads x 128 ctx) | 348,160 | 2,720 B per context position |
| Engram fused K/V table + norms | 272,384 | 264,192 + 8,192 |
| Activations / scratch / logits (rest of `e_state`) | 107,168 | logits + q6 = 65,536 of it |
| Model struct (norms, RoPE, step embeds, matrix descriptors) | 117,904 | |
| Other .bss (Engram scratch, SD buffers 2 x 4 KiB, hw log 32 KiB) | 102,240 | |
| RSP dot buffer + guards | 65,664 | |
| Code + rodata + data (+ 1 KiB low vectors) | 247,464 | |
| Stack | 65,536 | derived (memory - heap total - image) |
| **Framebuffer 256x240 16-bit, single** | **122,880** | already present (SOL5 status screen) |
| Measurement only: trace ring | 147,456 | droppable in a product ROM |
| Measurement only: steady-state logits x3 | 98,304 | droppable |
| libdragon (rspq, USB, DFS), libcart, malloc overhead, prompts | 138,232 | remainder of heap peak |
| **High-water (MEASURED-PHYS)** | **8,117,872** | |
| Free below 8 MiB | 270,736 | 516,496 without the two measurement-only buffers |

8 MiB Expansion Pak is required; there is no 4 MiB configuration (the ring plus resident weights alone are 6.28 MB).

## Framebuffer options, measured against CDB3

| Graphics allocation | Extra vs today's single FB | Margin below 8 MiB | Without measurement buffers |
|---|---:|---:|---:|
| 256x240 16-bit single (today) | 0 | 270,736 | 516,496 |
| 320x240 16-bit triple + Z (600 KiB) | +491,520 | -220,784 (does not fit) | 24,976 (fits, no headroom) |
| 1,920 KiB | +1,843,200 | -1,572,464 | -1,326,704 |

So yes: single-FB-no-Z versus triple+Z is worth 491,520 B, which is the difference between fitting and not fitting next to
CDB3. In model terms that is ~180 extra context positions of KV (2,720 B each), about 1.9x the Engram table, or 36% of one ring slot.

## Binding constraints (unchanged)

- Time: PI-bound token (~933 of 951 ms are the 10 layer loads, MEASURED-PHYS). VI scanout of the 256x240 single FB is already paid
  inside that number; a bigger or double-buffered FB, RDP fills or a higher resolution add RDRAM traffic that is not yet measured on
  this token (B-P2 640-wide VI deltas: +2% CPU uncached, +3% fills, +5% SP DMA) -> t64_20 SIM module + a graphics contention probe.
- Space: RDRAM bounds the ring slot size (largest layer), KV length, Engram table and any FB.

# V30 RSP dual-issue plan

Telemetry: `neural-life-v29-group4-tv-20261111T201357Z/usb_telemetry_reset.txt`, 93 PROFILE/CPU_SPLIT pairs. Steady values: macro 1,178,759; fine 529,316; texture 940,452; paint 443,482 Count ticks/frame (46.875 MHz).
Per frame total 3,092,009 ticks = 65.96 ms = 15.16 display iterations/s. Shares: CPU macro 38.1%, texture 30.4%, paint 14.3%, RSP fine 17.1%, neural residual inside macro (2,928,920 per macro update, update every 3 frames) 976,307/frame = 31.6%.
**Critical path is CPU, not RSP.** Per generation (10 frames): CPU ~25.6M ticks, RSP ~5.3M ticks.

## RSP hot loop (default v29 `rsp_fine_vec2.S`, 512 cells/tile)
Per 8-cell group: ~67 VU and ~13 SU instructions; 64 groups/tile -> ~4,300 VU slots/tile. Longest chains are the eight `veq -> vmrg -> vadd` neighbour chains plus the tail `vmudn/vmudm -> vor -> sqv` chain; VU result latency is the stall source, not slot shortage. Locators: SGI RSP Programmer's Guide rev 1.0 pp. 39-40 (in-order SU/VU issue) and pp. 43-45 (scalar-side vector memory/register hazards), as cited in `rsp_fine_vec2_v30.S`.

## Why dual issue alone cannot pay
SU slots (~13) already fit inside the ~67 VU cycles, so `rsp_fine_vec2_v30.S` mainly removes address-setup and latency stalls. The RSP is idle 83% of the frame. The large win is moving CPU neural work to RSP: first layer is 256 routed cells x 18x40 = 184,320 MACs per macro update (V29 note). Batch it per macro update into a dedicated DMEM tile (~4 KiB cannot coexist with the 3,488 B fine tile, so overlay-switch or shrink the fine tile first). Keep exact int32 first-layer results, float bias/ReLU and second layer on CPU; validate against the C oracle. Second-order: overlap SP DMA in/out with compute using double-buffered DMEM, which is the remaining dual-issue/DMA item.

## V31 neural-on-RSP DMEM overlay design (lead-approved pivot 16:53 PT)
Scope: first layer only, exact int32 results returned to CPU; bias/ReLU, 40x8 second layer, chemistry stay CPU float. Gate: bit-exact int32 vs C oracle in a `*_checked` variant before any timing claim.
**Overlay, not coexistence.** Fine tile uses ~4,040/4,096 B DMEM, so neural runs as its own RSP task (separate IMEM+DMEM image, `rsp_neural_l1.S`), run once per macro update (every 3 frames) after the fine tiles are idle; no per-tile switching. Switch cost (code load + DMEM reload) is paid once per macro update, to be measured on the console.
**DMEM map (batch of 8 routed cells, 3,104 B of 4,096):**
- W1 int16 sign-extended, j-major, 18 rows x 40 = 1,440 B (loaded once per macro update; CPU expands from the int8 `life_w1`).
- inputs: 8 cells x 24 int16 (18 Q7 padded to 24) = 384 B per batch.
- outputs: 8 cells x 40 int32 = 1,280 B per batch (written as hi/lo 16-bit halves from `vsar`, CPU recombines).
- Batch 16 would need 4,768 B: does not fit. 32 batches/macro update.
**Kernel:** lane = hidden neuron (5 vectors of 8 lanes per row); per cell, per block, 18 `vmudh/vmadh` with element-broadcast of the input scalar, then `vsar` MD+HI and 2 `sqv`. Inputs are int16 (not Q7): max |acc| = 18*32767*127 = 74,905,362 < 2^31, fits int32 and the 48-bit accumulator (vmadh result sits at bits 16..47).
**Slot count:** 256 cells x 5 blocks x 18 = 23,040 vmadh + 2,560 vsar + 2,560 sv = 28,160 slots, ~21,120 Count ticks at 1 slot/cycle vs ~976,307 CPU ticks/frame (2,928,920 per macro update); DMA 53 KB per macro update (32 x 1,664 B) is the unmeasured cost. Expected upper-bound saving ~30% of frame if DMA overlaps with compute (double-buffer inputs only if DMEM allows: 2 x 384 + 2 x 1,280 + 1,440 = 4,768 B no; overlap via 4-cell half-batches instead).
**Open:** SP DMA + cache flush/invalidate cost, CPU int32 recombine cost, overlay switch cost; all console measurements.
Locators for pairing/hazards: same SGI RSP Programmer's Guide rev 1.0 pp. 39-45 as above.

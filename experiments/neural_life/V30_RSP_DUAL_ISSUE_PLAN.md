# V30 RSP dual-issue plan

Telemetry: `neural-life-v29-group4-tv-20261111T201357Z/usb_telemetry_reset.txt`, 93 PROFILE/CPU_SPLIT pairs. Steady values: macro 1,178,759; fine 529,316; texture 940,452; paint 443,482 Count ticks/frame (46.875 MHz).
Per frame total 3,092,009 ticks = 65.96 ms = 15.16 display iterations/s. Shares: CPU macro 38.1%, texture 30.4%, paint 14.3%, RSP fine 17.1%, neural residual inside macro (2,928,920 per macro update, update every 3 frames) 976,307/frame = 31.6%.
**Critical path is CPU, not RSP.** Per generation (10 frames): CPU ~25.6M ticks, RSP ~5.3M ticks.

## RSP hot loop (default v29 `rsp_fine_vec2.S`, 512 cells/tile)
Per 8-cell group: ~67 VU and ~13 SU instructions; 64 groups/tile -> ~4,300 VU slots/tile. Longest chains are the eight `veq -> vmrg -> vadd` neighbour chains plus the tail `vmudn/vmudm -> vor -> sqv` chain; VU result latency is the stall source, not slot shortage. Locators: SGI RSP Programmer's Guide rev 1.0 pp. 39-40 (in-order SU/VU issue) and pp. 43-45 (scalar-side vector memory/register hazards), as cited in `rsp_fine_vec2_v30.S`.

## Why dual issue alone cannot pay
SU slots (~13) already fit inside the ~67 VU cycles, so `rsp_fine_vec2_v30.S` mainly removes address-setup and latency stalls. The RSP is idle 83% of the frame. The large win is moving CPU neural work to RSP: first layer is 256 routed cells x 18x40 = 184,320 MACs per macro update (V29 note). Batch it per macro update into a dedicated DMEM tile (~4 KiB cannot coexist with the 3,488 B fine tile, so overlay-switch or shrink the fine tile first). Keep exact int32 first-layer results, float bias/ReLU and second layer on CPU; validate against the C oracle. Second-order: overlap SP DMA in/out with compute using double-buffered DMEM, which is the remaining dual-issue/DMA item.

# Astra expert-pair kernel on the console (ML request 12:30 PM, Dec 17 2026)
ROM-only, PWD0 (profile 0x28,0 on NORMAL window), no flashing. Harness `pairk.c`; vectors from Astra's interpreter via `gen_vec.py`
(8 cases: 4 real-capsule / 4 random weights, prior and no-prior, two experts of 41,280 B each, expert data in ROM at 2 MiB + 128 KiB*i).
Raw logs on mac.local `~/T64-build/i16-sc64-pairk/run-{12,13,15-muse}/guest_usb.log`.

| kernel | alone, first pair | alone, rest (mean of 7) | with PWD0 streaming (rest) | PI 41,280 B under kernel | bit-exact |
|---|---|---|---|---|---|
| Astra n64.bin (3,052 B) | 956.7 us | 949.8 us | 960.7 us (+1.1%) | 836.3 us (49.4 MB/s) | 8/8 alone, 8/8 loaded |
| Muse n64.bin (3,080 B) | 925.7 us | 925.8 us | 936.0 us (+1.1%) | 838.6 us | 8/8, 8/8 |

- Planner 917 us/pair: hardware is +3.6% (Astra) / +0.9% (Muse). Interpreter says 860-872 us @62.5 MHz, so hardware is ~9-10% over the clock model (RDRAM/DMA stalls).
- First pair costs the same as later pairs. Muse saves 24 us (2.5%), matching the 1,400-cycle claim; output identical to the interpreter's.
- Streaming: PI read 0 bad words in 8 records (head fix applied); streaming runs under the kernel with a 41,280 B record per pair.
- Timer starts right before `rsp_run_async` (all CPU prep done before); cartridge idle = the "alone" column.
- Porting needed: none to the kernel. Load `n64.bin` raw with `rsp_load_code` (IMEM 0), `SP_PC=0` before each run, zero DMEM then load 56 B args at DMEM 4032, uncached buffers. Layout matches the interpreter (x,y,us,LUT,out,expert A/B,scratch); the interpreter shows addresses are position-independent.
- Pitfalls hit: an early layout gave wrong output and memory corruption; the final working harness inits the display first and keeps total heap lower (cause not isolated, possibly my buffer layout/heap pressure; not the kernel).
- Not done: dloop one-group re-timing with the new timer position (ML optional ask).

Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

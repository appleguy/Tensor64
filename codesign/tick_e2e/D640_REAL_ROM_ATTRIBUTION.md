# D640 8K real-weights ROM: ms/token attribution toward 750 (b-ecz.3)

Source: Tensor64-Private/working/b-ecz4/run1_out/raw-1 (ROM 14e12b4a, real ckpt_step_17172 bank, exact 128/128). CP0 tick 46,875,000 Hz. Written by t64-hw-sonnet 2026-11-16.

## Measured (128 per-token receipts, mean)
| Bucket | ms/token |
|---|---:|
| Total | 1154.3 |
| Model stages | 148.6 |
| Engram | 7.8 |
| SD job (Engram rows) | 7.3 (PI wait 0) |
| Other (chain PI waits plus uninstrumented) | 990.6 |

Weights do not change speed: synthetic bank (pass 9) 1152.5. Older 16K D512 trained ROM: 928.6 (TRAINED_ROM_GAP.md); D640 E10 split ring is +226 slower.

## Inside "other" (X5P generation window, passes 96-112)
- PI bytes per token 14,757,760 (5 groups, ~2.95 MB per group); constant across passes.
- PI wait 553 ms/token (X5P pi_wait_ticks), i.e. ~48% of the token. Remaining other = 990.6 - 553 = ~438 ms uninstrumented (chain CPU/issue work, DMA setup, cache and sync; not split by the current counters).
- Raw PI service at the fast-timing slope (2.407765 ticks/byte, from TRAINED_ROM_GAP.md): 14.76 MB x 2.4078 / 46.875 MHz = 758 ms/token. Service exceeds wait by ~205 ms, so about that much PI traffic already overlaps compute. PI is on (X5_PI_FAST scope=timed_decode_tokens, DOM1 5,4,15,0).

## What 750 needs (-404 ms/token)
- Floor: 750 minus fixed model/Engram/SD (163.7) leaves 586 ms for chain; with perfect PI/compute overlap this is a byte budget of ~11.4 MB/token at the current slope (-23% bytes), and perfect overlap does not exist (chain currently waits 553 on top of 148.6 compute). Realistic target: bytes cut and overlap together.
- Levers, ranked by measured leverage per ms: (1) bytes per token: INT3 bitpack -25% bytes (b-7bk.24: wins only if unpack <=63 ticks/group; lossless codec as built is 28,919 ms/tok, not viable); expert/dense placement so fewer bytes stream per group (2 loops re-stream the group core, check reuse across loops); (2) instrument the 438 ms uninstrumented residual first (add chain CPU/issue counters; b-7bk.8.20 stamped trace) so the real bound is known; (3) PI timing already fast; (4) model stages 148.6 are only 13% of the token, low leverage.
- Not measured here: per-loop byte split (dense vs expert), request counts (setup 57.967 ticks per request), overlap by group.

## Integration
Next: Tick (b-7bk.12.2/12.3) takes the 14.76 MB/token and 553/438 ms split as calibration targets; trace instrumentation request to b-7bk.8.20 owner.

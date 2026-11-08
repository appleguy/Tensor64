# Conditional FFN-A candidate — not owner-approved

`architecture_ffnA.json` differs from frozen e86cfa93 only in shared FFN 704→448 and expert FFN 640→384. Both widths are multiples of 64 and satisfy the trainer's 8×64 INT4 tile alignment; no rounding is needed. The frozen architecture and its bundles are unchanged. The candidate does not grant permission to train or change PREREG.

Using t64-stream-runtime's accounting (each of two physical blocks fetched once per group and retained across two loops, five groups; 8×64 INT4 tiles each 256 code bytes plus 2 Q15 scale bytes):

| Streamed weight bytes per group | Frozen | FFN-A |
|---|---:|---:|
| Attention | 660,480 | 660,480 |
| Shared FFN, 2 × 3 × 512 × width × 258/512 | 1,089,792 | 693,504 |
| One selected expert per block, same formula | 990,720 | 594,432 |
| Norms / step embeddings | 16,384 | 16,384 |
| Five-group total per token | 13,786,880 | 9,824,000 |

Reduction is 3,962,880 bytes/token (28.74385%). Following the runtime ledger this excludes 272 input bytes/token, 4,096 Engram SD bytes/token, resident router/head, and physical overhead; it is **not** a measured token rate. Separate widths for the two selected experts in a group are counted even if their IDs differ.

The actual model parameter counts, including all ten experts at each of ten physical layers and all prime-sized Engram tables, are 932,138,496 frozen and 888,884,736 FFN-A: −43,253,760 (−3,932,160 shared, −39,321,600 experts). Widths change compute/quality and need new training and runtime support; no extrapolated quality or hardware performance is claimed.

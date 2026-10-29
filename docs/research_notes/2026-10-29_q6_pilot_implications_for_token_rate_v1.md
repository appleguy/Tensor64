# What the Q6 overlap pilot implies for the token rate (ANALYTIC bound from measured terms)

**ANALYTIC arithmetic on PHYS pilot medians and HOST fixture counts; UNCLEAN; no independent review.** Written by the Tensor64 Lead on 2026-10-29. This is a lower bound on step time under stated assumptions, not a measured tokens per second, and not a speed claim. Inputs: the three-boot pilot in `2026-10-29_q6_overlap_pilot_physical_result_v1.md` (fast-PI boot, ROM `5741a427`, A path) and the N2 shadow-decoder fixture counts (SCO-174, `novel_n2_shadow_decoder/results/summary.json`, context 256, one step of M positions).

## Inputs

- One 32 x 512 INT4 block is 8,192 weight bytes and 16,384 MACs per position.
- Measured at the fast cartridge setting (PI DOM1 5,4,15,0), median Count ticks, nominal 46.875 MHz: one block of PI P = 20,130 (19.1 MB/s); one block of SP DMA plus vector work, A path, R(M) = 12,394 / 21,069 / 38,310 / 72,796 for M = 1 / 2 / 4 / 8; cost above max(P, R) when they overlap, about 1,400 ticks per overlapped block.
- N2 fixture, context 256, M = 1: 19,748,624 PI bytes per step (14,795,024 without the second-loop expert reload) and 55,771,136 MACs. For M = 2 / 4 / 8 the PI bytes and MACs are in the N2 summary; the fixture's expert union grows with M (up to a distinct expert per position in its fixed-route mode).
- Block counts: PI blocks = PI bytes / 8,192; compute blocks = MACs / (16,384 x M).

## A cost model that fits the pilot to within 26 ticks

The four one-block vector-unit medians (A path) fit R(M) = a + b x M with a = 3,794 and b = 8,626 ticks (residuals -26, +22, +12, -8; least squares on M = 1, 2, 4, 8). The default-timing boot gives a = 3,807 and b = 8,630, so the fit repeats. The S path (single-position schedule repeated M times) fits a = 2,264 and b = 10,182. Read it as: about 3.8 thousand ticks per block that do not depend on M (the 8 KiB weight transfer into the vector unit's memory, which is roughly 1.0 to 1.3 thousand at the measured 306 to 376 MB/s, plus command and drain overhead), and 8.6 thousand ticks of vector work per position per block. That is 16,384 MACs in 8,626 ticks, 1.9 MACs per Count tick or about 89 million MACs per second, against a naive ceiling of 8 lane-MACs per RSP cycle (at 62.5 MHz that would be about 1,500 ticks per position-block). The distance between those two is the unpacking and scheduling cost of the INT4 path, and it is the largest single term at M = 1 (8.6 of 12.4 thousand ticks). This is arithmetic on measured medians; the breakdown inside the 8.6 thousand is not measured.

## Bound

Step time >= max(PI blocks x P, compute blocks x R(M)) + min(PI blocks, compute blocks) x 1,400 ticks. This assumes perfect packing of the resident-weight compute into the vector unit's idle gaps. A simpler schedule that does not pack resident work is slower (1.37 s per step at M = 1 with the reload).

| Case (context 256) | PI MB / step | PI time | compute time | larger | step >= | outputs per step | outputs per second <= |
|---|---|---|---|---|---|---|---|
| M=1, with reload | 19.75 | 1.035 s | 0.900 s | PI | 1.107 s | 1 | **0.90** |
| M=1, no reload | 14.80 | 0.776 s | 0.900 s | vector unit | 0.954 s | 1 | **1.05** |
| M=2, all accepted | 29.66 | 1.555 s | 1.530 s | PI | 1.656 s | 2 | 1.21 |
| M=4, all accepted (causal routes) | 39.56 | 2.074 s | 2.782 s | vector unit | 2.884 s | 4 | 1.39 |
| M=8, all accepted (causal routes) | 49.47 | 2.593 s | 5.286 s | vector unit | 5.388 s | 8 | 1.48 |
| M=4, nothing accepted | 29.66 | 1.555 s | 2.782 s | vector unit | 2.884 s | 1 | 0.35 |
| M=8, nothing accepted | 49.47 | 2.593 s | 5.286 s | vector unit | 5.388 s | 1 | 0.19 |

(The "all accepted" rows use the fixture's best case, in which every draft position is committed. A trained student's acceptance is unmeasured. At M = 4 and 8 the vector unit sets the pace in both the causal-route and the fixed-route fixtures, so the bound is the same for both even though the fixed-route fixture streams more bytes.)

## What it says

1. **At M = 1 the bar of 1 token per second is on the edge even before anything is left out of the model.** With the second-loop reload the cartridge sets the pace and the ceiling is about 0.9 per second. Removing the 4.95 MB reload moves the limit to the vector unit: 42 million ticks of Q6 compute per token (about 62 million MACs per second at the measured kernel rate) gives 0.95 s, a ceiling of about 1.05 per second.
2. **So the kernel, not the cartridge, is the next wall at the fast setting.** The cartridge needs only 0.78 s per token without the reload; the Q6 kernel needs 0.90 s. A faster M=1 kernel (the block costs 12,394 ticks, of which the 8 KiB SP transfer is roughly 1,000 to 1,300 and the rest is command and vector time) or fewer MACs per token would help as much as more cartridge bandwidth.
3. **Speculative steps (M >= 2) only help if acceptance is high.** At M = 2 the two terms are balanced (1.56 s against 1.53 s), and the ceiling is 1.2 outputs per second only if both positions are committed; with one accepted it is 0.6. At M >= 4 the vector unit dominates.
4. **The reload is worth about 0.15 s per token** (0.95 s against 1.11 s) and avoiding it would need roughly a second expert staging bank (the fixture reserves one of 495,360 bytes) in RDRAM, against a strict-tier fit that is already over by 20,976 bytes at best (369,136 with a 256-token hot KV). The byte lever and the speed lever pull in opposite directions.

## What is not in the bound (so the true time is longer)

Attention scores, softmax, RoPE, norms and K/V reads (the fixture counts only matrix MACs here), Engram sector reads beyond 4,096 SD bytes, the router, the embedding fetch, CPU scheduling and the expert gather, per-node overlay transfers (the fixture charges 4,096 bytes per node), the second RSP DMA direction beyond what the kernel includes, VI and SD. The pilot used resident scales and a known next block, one console, eight repetitions, an uncalibrated Count clock, and no CPU load; the real expert routing is not priced. The fast cartridge setting is an owner/hardware decision.

## Reproduce

```
CLK=46.875e6; P=20130; EXC=1400; R={1:12394, 2:21069, 4:38310, 8:72796}
Npi = pi_bytes/8192; Nmac = macs/(16384*M)
T = (max(Npi*P, Nmac*R[M]) + min(Npi, Nmac)*EXC) / CLK
```

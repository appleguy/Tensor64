# W6 answer C

Tags: [M] = MEASURED (brief), [D] = DERIVED (arithmetic shown inline), [H] = HYPOTHESIS. Chunk sizes and counts are design choices, not claims.

## Q1

**Top 3**
1. **(d) Lookup memories.** An SD-resident Engram costs ≤9.8 ms/token [D: 440.1−430.3] at any row count. Each row step so far bought 0.017–0.018 NLL [M]. Facts live in rows, not FLOPs. That gives ≈7x the NLL per ms of resident widening [H: (0.025/9.8)/(0.023/65.1), Q2 points].
2. **(b) Streamed unique cores/FFNs.** The PI is the only idle resource, and using it costs the RSP nothing (×1.00 [M]). A 1000 ms token can carry 29.5M streamed INT4 params [D: 14.76 MB × 2/B]. That is 20x the 1.47M params RDRAM leaves for (a) [D: 29.5/1.47], and unique params are what knowledge MC needs.
3. **(g) RSP kernel redesign.** After overlap, GEMV+head (246.2 ms [D: 211.8+34.4]) is ~2/3 of the critical path [H: 246.2/365]. Each −0.05 cycles/MAC cut from unpack (0.19) or unattributed (0.084) [M] returns 23.8 ms [D: 0.05/0.518 × 246.2]. It is quality-neutral; reinvest the time in (b).

**4th: (a) resident dense.** It is RDRAM-capped. C4's 1.47M params [D: 9×512×320] cost 65.1 ms [D: 495.4−430.3]. Extra loops add FLOPs, not facts.

**Drop**
- **(h) Speculative verify.** An extra column still costs 1/(160 MMAC/s) [M, read as marginal rate], and CPU stages and dots repeat per token.
  - A 2-token verify costs 818 ms [D: 211.8 + 25.6M/160 + 34.4 + 4.2M/160 + 2×168.8 + 2×24.2], which is 1.86x one token.
  - Break-even needs 0.86 accepted drafts per step [D].
- **(c) MoE.** At 1.0B it beat dense by only 0.026 NLL [D: 3.460−3.434], while Engram beat it by 0.264 [D: 3.434−3.170]. Streamed experts cost 62–92 ms over same-build CTRL [D: 504.6 or 534.8 − 442.4].
- **(f) CPU GEMV share.** Its ceiling is +3.0% [D: 3.6/120.7], below its sync and contention cost (P3 +13 ms [H]).
- **(e) INT2/ternary.** INT2 unpack is slower than INT4 [M]. It only saves RDRAM, which SD/PI capacity already bypasses.

## Q2

| Δ vs L255 at 2.8B (all [H]) | ΔNLL | 80% | ΔMC600 acc_norm | 80% |
|---|---|---|---|---|
| C1 rows 4x | −0.025 | [−0.038, −0.012] | +0.004 | [−0.017, +0.025] |
| C1 rows 12x | −0.035 | [−0.060, −0.014] | +0.006 | [−0.016, +0.028] |
| C2a top-1 of 8 | −0.012 | [−0.030, +0.006] | +0.001 | [−0.020, +0.022] |
| C2b top-1 of 32 | −0.018 | [−0.042, +0.006] | +0.002 | [−0.020, +0.024] |
| C3 ping-pong | −0.042 | [−0.065, −0.020] | +0.007 | [−0.015, +0.029] |
| C4 FFN 1344 | −0.023 | [−0.035, −0.012] | −0.005 | [−0.026, +0.016] |
| C5 6 loops | −0.018 | [−0.033, −0.005] | +0.002 | [−0.019, +0.023] |

| Proxy budget | P(first to match 2.8B order) [H] | Expected misorder [H] |
|---|---|---|
| 50M | 0.05 | C1/C2 last (rows/experts undertrained); C4, C5 inflated |
| 200M | 0.15 | C1 12x still below C4 |
| **650M ← point answer** | 0.40 | middle (C1 4x, C2b, C4, C5) within seed spread 0.006 [M] |
| none | 0.40 | — |

## Q3

**Schedule.** Bit-exact; only consumer work moves. Per pass:
1. **Down GEMV in 4×128-row chunks.** Under chunk k+1, the CPU runs chunk k's epilogue, residual add, next step-embedding add and Σx² partial, keeping CTRL's summation order. Exposed: the normalize-quantize sweep.
2. **Q GEMV in 2×256-row chunks.** Epilogue+RoPE of chunk 0 runs under chunk 1; loop 1 also hides the K/V epilogues, RoPE and KV store. Query quantization (one scale) stays exposed.
3. **Attention per head (P1).** Softmax h runs while the RSP does keys h+1 and values h−1.
4. **Output quantization (exposed), then O GEMV in 2 chunks.** Epilogue+residual+Σx² run under chunk 1; the norm sweep stays exposed.
5. **Gate/up in 8×128-row chunks with epilogue+SwiGLU.**
   - P2 uses 4 chunks; 8 halves the exposed tail (~6 ms [H]) for 1.9 ms of extra commands [D: 96×20 µs].
   - The down-quant absmax accumulates per chunk, which is order-free and bit-exact; the quantize sweep stays exposed.
6. **Head in 8×1024-row chunks.** Epilogue and running argmax run under the next chunk.

**CPU during a GEMV.** It only has the previous chunk's elementwise work. That is ~66 ms against 246.2 ms of non-dot RSP time [H: 168.8 − ~102 exposed], so the CPU idles ~73% of it. A decode step has no independent CPU work, and taking GEMV rows loses time (P3).

**Limits**
- **Dependencies.** Five one-scale quantize sweeps per pass stay serial, ~38 ms [D: 18.9 + 8.1 + ½×21.8; the ½ is H]. Softmax is 2.1x the dots it hides [D: 50.3/24.2], so the RSP idles through attention.
- **Command overhead.** 20 µs [D: ~0.95k ticks / 46.875 MHz] is 1.8% of a 131k-MAC chunk [D: 20 µs × 120.7 MMAC/s / 131,072]. It is 14% of one head's dots [D: 20/139 µs; 139 µs = 8,192 MAC at 59 MMAC/s = 786k MAC/13.3 ms], tolerable only because the RSP has slack there.
- **RDRAM contention.** Decoder CPU stages are FP/expf-bound, so contention should be ≤3% [H]. Never put uncached CPU streams under SP DMA; they serialize [M].
- **8 KiB D-cache.** A 128-row gate+up chunk touches ~2.5 KiB [H: INT32 accumulators, FP32 scales and outputs]. 512-row chunks would thrash.
- **Cache maintenance.** Maintain only per-chunk KiB ranges, never full-range (36.3 + 36.3 ms [M]).

**Bounds**
- Dependency floor: 296.5 ms [D: 270.4 − 24.2 + 50.3]. Reaching it needs K-split GEMVs.
- This schedule's floor: 336.6 ms [D: 246.2 + 50.3 + 37.9 + 2.1].
- Expected: ≈365 ms, 80% [350, 392] [H]. That is the floor plus ~28 ms of chunk tails, dot slivers and command/contention overhead.

## Q4

**PI: yes, when the design is PI-bound.**
- Every idle PI millisecond forfeits 14.76 KB of weights [D]. RING idled 32.4 ms/token [D: 492.4 − 460]. P5 recovers that at little cost elsewhere: RSP ×1.00, CPU compute +0.27%, CPU streaming +3.3–3.8% [M].
- **Wrong (1): SD lookups share the bus.** SD reads and PI DMAs serialize [M]. An in-flight 64 KiB chunk delays an Engram read by up to 4.44 ms [D: 65,536 B / 14.76 MB/s]. While lookups are pending, use ≤16 KiB chunks (1.11 ms [D]) and let reads preempt.
- **Wrong (2): the design is compute-bound.** Running the PI further ahead only buys 1.13 MB ring slots. Each costs 14.9% of usable RDRAM [D: 1.13/7.597], which resident params would use better.

**RDRAM: no.**
- Bandwidth is not a constraint. The GEMV pulls 64.7 MB/s [D: 0.5 B/MAC × 129.4 MMAC/s], about 20% of SP DMA capacity [D: 64.7/~315, from 304–327 [M]].
- The thing to keep busy is the RSP vector unit. Treat RDRAM traffic as a cost to schedule off its critical path. Background traffic is fine while the RSP's DMA is double-buffered (×1.00 under PI [M]).
- **Wrong whenever:**
  - CPU traffic streams under SP DMA in an RSP-critical phase. They serialize [M]; P4's Cm is predicted at 83% of its rate alone [H].
  - Commands are too small to hide their DMA. Single 32×64 tiles run at 28–29 MMAC/s [M].
  - Ring slots share a bank with RSP-hot data (×1.06 vs ×1.04 [M]). Put slots on a different die from the KV cache.

## Q5

| Run (all [H]) | Median ms/token | 80% | Δ vs own CTRL |
|---|---|---|---|
| CTRL | 434 | [428, 444] | — |
| P1 | 417 | [409, 430] | −17 |
| P2 | 404 | [392, 419] | −30 |
| P3 | 447 | [438, 461] | +13 |
| P5 | 464 | [458, 478] | −28 vs RING 492.4 [M] |
| P6 | 388 | [374, 405] | −46 |

| P4 (all [H]) | % of rate alone | 80% |
|---|---|---|
| R with Cm | 96 | [86, 100] |
| R with P | 100 | [98, 100] |
| R with Cm+P | 95 | [84, 100] |
| Cm with R | 83 | [72, 95] |
| Cm with R+P | 80 | [68, 92] |
| P with R+Cm | 99 | [95, 100] |

## Q6

**Gains most: Engram-on-SD 14x (SIM 454.5).**
- It is compute-bound, its PI is idle and its RDRAM is unchanged. Q3's ≈70 ms saving [H] lands in full, giving ≈385 ms [H].
- FFN 1408 + Engram saves similar ms but is RDRAM-full.
- The 1000 ms ring picks gain ~0 ms because they already sit on their PI floor (689 ms [D: 9 × 1.13 MB / 14.76 MB/s]).

**Spend the time on more streamed bytes.**
- Replace the 3 resident blocks with the measured 3-slot RING layout: 6 unique blocks, still 12 passes. It is RDRAM-neutral [D: 3 × 1.13 = 3.39 MB of slots vs 6.69M × 0.5 B = 3.35 MB].
- Not C3's 2×3 grouping. With 3 slots, nothing frees until pass 4 of each group, giving ≈595 ms/token [D: 2 × (3×76.6 + 2×33.8); 76.6 = 1.13/14.76; 33.8 = (439.8 − 34.4)/12]. C3 needs a 4th slot that RDRAM lacks.
- The token then sits on a 467 ms floor [D: 460 + 8 × 0.889 ms of serialized SD reads [M]]. That is +12.5 ms over the SIM pick for 2x unique core params.
- That leaves ≈72 ms of compute slack under the floor [H: 467 − 385 − 10.5; 10.5 = (492.4 − 51.6) − 430.3, D]. Fill it with +2 passes (~28 ms each, overlapped [H]) at zero ms cost.
- Not a wider resident FFN or a larger head: both need RDRAM that isn't there.

## Q7

**Missing probe: P5 plus the Engram access pattern.**
- Issue 8 random 512 B SD reads per token at token start while the chained PI stays saturated.
- Run it at 64 KiB and at 16 KiB PI chunks.
- Report ms/token, and when the Engram rows arrive relative to the first pass that consumes them.

**Why it matters:** this is the product configuration of my top two families and of the Q6 design. Its one untested interaction is the cart bus. SD reads and PI DMAs serialize [M], but head-of-line waits under continuous streaming have never been measured.

**Number it settles:** the marginal ms/token of Engram lookups under a saturated PI.
- Floor: 7.1 ms [D: 8 × 0.889].
- My prediction: 10 ms [H].
- Above ~25 ms [H], (b) and (d) don't stack. They would need a hot-row cache in the 64 MiB SDRAM, or SD reads placed in ring gaps.

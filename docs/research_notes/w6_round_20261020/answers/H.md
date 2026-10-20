# W6 answer H

## Q1 — Ranking by quality gain per ms/token at 1.0 tok/s (budget 1000 ms; CTRL 439.8 MEASURED, headroom ~560 ms)

**Top 3:**
1. **(d) Lookup memories.** Only lever with replicated scaling evidence: 0.5x→1x and 1x→1.5x rows both ≈ −0.017 NLL (MEASURED), and SD cost is near-free: 8 reads × 0.889 ms = 7.1 ms p50 (DERIVED), serializing with PI but tiny. 12x rows costs ~9 ms/token on a 1000 ms budget (HYPOTHESIS).
2. **(c) MoE with streamed experts + shared.** Compute-matched, PI overlaps RSP at ×1.00 (MEASURED), and the shared expert stabilizes routing. History delta −0.038 NLL at 1B tokens un-matched (MEASURED) is the second-largest replicated lever.
3. **(h) Multi-token verify.** Batch-k is the only MEASURED superlinear kernel gain: +~160 MMAC/s per extra column → 4-column verify ≈ 601 MMAC/s (DERIVED), i.e., ~4 tokens in ~0.8x single-token GEMV time. Converts throughput into capacity.

**Drop:** (e) INT2/ternary — unpack slower than INT4 (MEASURED). (f) CPU concurrent GEMV — CPU scalar INT4 3.6 MMAC/s vs RSP 120.7 = 33x slower (DERIVED); even 1/32 of body GEMV costs ~222 ms CPU (DERIVED: 0.8M MAC / 3.6 MMAC/s) against ~205 ms RSP saved. (a) wider resident dense alone — L257 shows NLL −0.068 but MC600 −0.030 and 9.0–9.3 MB doesn't fit (MEASURED/SIM). (g) kernel redesign — per-row-scale INT4 gained nothing, INT2 regressed (MEASURED); diminsihing.

## Q2 — Pre-registration (deltas vs L255: NLL 3.0917, MC600 .308, MEASURED)

| Cand | NLL Δ (80% int) | MC600 Δ (80% int) | Basis |
|---|---|---|---|
| C1 4x | −0.030 [−0.050, −0.012] | +0.004 [−0.006, +0.018] | extrapolate −0.017/doubling (MEASURED), SD cost +7.1 ms (DERIVED) |
| C1 12x | −0.045 [−0.075, −0.015] | +0.006 [−0.010, +0.025] | diminishing returns, HYPOTHESIS |
| C2a top-1/8 | −0.005 [−0.045, +0.035] | +0.003 [−0.015, +0.025] | MoE hist −0.038 un-matched (MEASURED), prev-token routing penalty |
| C2b top-1/32 | −0.015 [−0.055, +0.025] | +0.006 [−0.012, +0.030] | HYPOTHESIS |
| C3 ping-pong | −0.075 [−0.115, −0.040] | −0.005 [−0.030, +0.015] | 2x core params; L257 slope (MEASURED) |
| C4 FFN 1344 | −0.030 [−0.050, −0.012] | −0.010 [−0.028, +0.003] | L257 scaled 1/3 (MEASURED anchor) |
| C5 6 loops | −0.025 [−0.050, −0.005] | +0.004 [−0.010, +0.020] | HYPOTHESIS; cost ~1.45x, 439.8→~640 (DERIVED) |

**Proxy budget:** 650M tokens is where C1–C5 first match the 2.8B ranking (HYPOTHESIS). At 50M, MoE routing and 12x Engram mis-rank (routing under-trained, table under-filled); at 200M partial; 200M/650M→2.8B transfer is unvalidated (MEASURED caveat).

## Q3 — CPU/RSP concurrency schedule

**Yes, conditionally.** Evidence: PI overlaps RSP at ×1.00 and CPU scalar GEMV at +0.27% (MEASURED), so the bus is not saturated by RSP GEMV; but CPU uncached streaming + SP DMA serialize to ≤5% overlap (MEASURED) — the CPU must stay cache-resident, not streaming. Decoder vectors are d512 FP32 = 2 KiB (DERIVED), fitting the 8 KiB data cache ~3x over; all elementwise stages (softmax, SwiGLU, norms, RoPE, quant) can run cache-resident against RSP-written DMEM buffers.

**Schedule:** chunk every RSP GEMV (head-parallel as P1, row-chunked as P2, extended to K/V and the output head). CPU does, during RSP chunk k+1: epilogue, RoPE, query quant for head h+1; softmax/quant for head h; SwiGLU + per-chunk FFN epilogues; residual and RMSNorm on cached vectors. One submit per chunk; results fenced via the 0.9–1.0k-tick round trip (~20 µs MEASURED); ~60 commands/token ≈ 1.2 ms overhead (DERIVED). Buffers double-buffered in RDRAM; CPU reads via read-range maintenance at 5.34 ms/MB × ~0.3 MB/token ≈ 1.6 ms (DERIVED), or better, RSP DMEM→CPU via cached 16 B fills.

**Limits:** (i) strict producer-consumer chain — each GEMV needs its quantized input, forcing one sync per stage; (ii) command overhead 20 µs (MEASURED) bounds minimum chunk count; (iii) RDRAM contention — SP DMA bursts at 304–327 MB/s (MEASURED) vs CPU cold 34.6 MB/s (MEASURED): a 10:1 ratio means any CPU uncached streaming is a net loss (P4 will quantify); (iv) 8 KiB cache: working set per stage ≤ ~2 KiB, exceeded by FFN 1024 intermediates (4 KiB each for gate/up) — must process in halves.

**Lower bound:** RSP-bound 270.4 + sync/maintenance ~4 = ~275 ms (DERIVED). **Expected: 315 ms [285, 350]** (HYPOTHESIS): hides ~125 of 168.8 CPU ms under 270.4 RSP ms; unhidden tail (embed, finalize, KV store ~5.2, MEASURED) plus ~10% RSP slowdown from CPU contention.

## Q4 — "Keep RDRAM and PI always running"

**PI: yes, as a principle.** PI transfers cost the RSP ×1.00 and SP DMA ×1.003 (MEASURED) — prefetching is essentially free concurrency. **Wrong when** the prefetched bytes are evicted or re-read before use (slot reuse distance < transfer time — see RING's 51.6 ms exposed wait, MEASURED), or when the SD read serializes with PI (times add, MEASURED). The principle is "keep PI delivering *consumed* bytes," not "keep PI busy."

**RDRAM: no, not as a principle.** RDRAM is a shared fine-grained medium, not a pipeline stage. Keeping it ~always running maximizes contention: CPU+SP DMA serialize (MEASURED). The right invariant is "keep RSP vector slots and PI scheduled"; RDRAM utilization is a cost. **Wrong when** CPU streaming work is counted as free overlap — it steals bandwidth at 34.6 vs 304–327 MB/s (MEASURED), ~10:1 against the SP.

## Q5 — Pre-registration, ms/token (median, 3 sessions), point + 80% interval

| Probe | ms/token |
|---|---|
| CTRL | 439.8 [427, 452] (MEASURED 430.3–442.4 build spread) |
| P1 | 419 [411, 427] (save ≈ dots 24.2 − cmd 3.4, DERIVED) |
| P2 | 392 [381, 403] (hide ~47 of SwiGLU 43.1 + epilogues under ~104 ms gate/up, DERIVED) |
| P3 | 435 [412, 458] (CPU +222 ms vs RSP −205, DERIVED; concurrency partial, HYPOTHESIS) |
| P5 | 465 [460, 476] (floor 460 ANALYTIC, exposed wait 51.6 MEASURED) |
| P6 | 370 [358, 383] (P1+P2 savings ~68, DERIVED; joint contention HYPOTHESIS) |

**P4, % of component's alone rate** (point + 80% interval, HYPOTHESIS; anchored on MEASURED pairs R+PI ×1.00, CPU+PI +0.27%/+3.3–3.8%, CPU-uncached+SP-DMA ≤5% overlap):

| Pair | R | Cm | P |
|---|---|---|---|
| R w/ Cm | 88 [78, 95] | 70 [55, 85] | — |
| R w/ P | 99 [97, 100] | — | 100 [99, 100] |
| R w/ Cm+P | 85 [73, 94] | — | — |
| Cm w/ R | (above) | — | — |
| Cm w/ R+P | — | — | 95 [88, 99] (as P share) |
| P w/ R+Cm | — | — | 94 [87, 99] |

(Cm w/ R = 70 [55, 85]; Cm w/ R+P = 65 [48, 80].)

## Q6 — Capacity pick and time budget

The **MoE 32×512 + shared 512 + Engram 6x pick (487.7, 487.3M/31.5M active, SIM)** gains most: its expert PI streams overlap RSP at ×1.00 (MEASURED) *and* its larger RSP GEMV share gives more windows to hide CPU work (Q3), compounding both savings. With ~125 ms saved (Q3): 534.8 → ~410, 482.7 → ~360. Spend the freed time on **wider resident FFN (toward 1536) plus Engram rows on SD**: FFN width is the largest replicated NLL lever (−0.068 at +100%, MEASURED) and SD-row lookups cost ~7.1 ms/8 reads (DERIVED) — the MC600 dip from width alone argues for pairing FFN growth with Engram rows, not loops alone. The 870 ms stretch pick becomes viable (~745, HYPOTHESIS) with its 6.5% RDRAM overage (~0.6 MB, DERIVED) recovered by trimming Engram rows.

## Q7 — Missing probe

**P7: CPU cache-resident elementwise work concurrent with RSP GEMV (no PI), measuring both rates.** P4's Cm (64 KiB, cache-missing) models the *wrong* CPU pattern: decoder stages are elementwise over 512–1024 floats (2–4 KiB), cache-resident at 41.6 MB/s (MEASURED) vs cold 34.6. The number it settles: RSP GEMV slowdown % and CPU elementwise slowdown % when both run — i.e., whether the 168.8 ms of CPU work hides under 270.4 ms of RSP at <5% mutual cost, which is the entire premise of the Q3 schedule and the ~125 ms claimed saving. If CPU-resident work costs the RSP >10%, the Q3 floor rises from ~315 to ~380+ and P1/P2/P6 predictions shift accordingly.

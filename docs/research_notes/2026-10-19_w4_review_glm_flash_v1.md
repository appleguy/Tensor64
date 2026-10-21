Reviewer: GLM-5.3 Flash (Colibri int4-g64, WRX80 RTX 3090 Vulkan, upstream e0db083c; --think --effort high); W4 request 0898b3e (messages_sha256 17fb8070de2d3773e824549dcb8a107bbdac9ff073304b686e726ae67f08b890). Started 21:34:50 PDT 2026-10-19, done 22:42:14 PDT, 3,382 prompt + 8,205 completion tokens (2,884 visible), finish stop, decode 2.3 tok/s. Local inference, no paid spend. Verbatim copy of strategic-review/t64-jit-runs/w4-flash-wrx3090-e0db083c-r2/answer.md (sha256 971062a01d993f4245d386e9c921dddbabce1bb95e1e0c9281edf2c254b55558); everything below this header is unedited.

## Q1 — Ranking of families by quality gain per ms/token

**Top 3:**

1. **(g) RSP kernel redesign.** RSP GEMV is 211.8 ms of 439.8 ms/token (MEASURED-PHYS), i.e. the single largest stage at 24% of peak (MEASURED-PHYS). Any MMAC/s gain converts ~1:1 into latency headroom that every candidate spends. Zero quality risk, benefits all paths.
2. **(f) CPU+RSP concurrent GEMV.** Today CPU waits through 270 ms of RSP wall time while owing 169 ms of its own work (MEASURED-PHYS). Even partial overlap (HYPOTHESIS: 60–120 ms recoverable) plus (g) could put L255 at ~300 ms (DERIVED: 439.8 − ~140), pulling C4/C5 comfortably inside the 1.0 tok/s budget.
3. **(d) Lookup memories (C1, per-layer embeddings later).** The only family with replicated quality deltas at this scale: Engram 0.5x→1x −0.018, 1x→1.5x −0.017 NLL (MEASURED-GPU), and C1 costs ~0 ms (455.1 vs 447.5, SIM). Best quality-per-ms of any candidate in the table.

**Drop:**

- **(c) MoE (C2).** History: top-1 MoE 3.422 vs dense 3.460 at 1B (MEASURED-GPU) — a 0.04 edge, unproven compute-matched — while C2 sims show it CPU-bound at 535 ms and RDRAM-marginal (7.76 MB, saved only by an unvalidated slot-reuse scheme). Worst risk-adjusted value.
- **(b) Streamed core groups (C3).** A streamed weight costs ~2.2× its RSP MAC time (MEASURED-PHYS) and C3 already shows 66 ms exposed PI wait (SIM). You pay the worst per-MAC rate in the fleet to double core params whose marginal value (per L257) is dubious.
- **(h) Speculative decoding.** No draft model exists; it buys tok/s, not quality, and L255 already meets the 667–1000 ms budget (DERIVED).

## Q2 — Pre-registration (table only)

| Cand | Δ val NLL (80%) | Δ MC600 acc_norm (80%) |
|---|---|---|
| C1 (4x) | −0.020 [−0.036, +0.001] | +0.008 [−0.008, +0.022] |
| C2 | +0.005 [−0.035, +0.045] | +0.000 [−0.025, +0.025] |
| C3 | −0.035 [−0.065, −0.005] | +0.005 [−0.015, +0.025] |
| C4 | −0.022 [−0.042, −0.005] | −0.010 [−0.030, +0.010] |
| C5 | −0.045 [−0.075, −0.015] | +0.005 [−0.015, +0.025] |

All HYPOTHESIS. Basis: Engram replication slopes (−0.018, −0.017 per step, diminishing → ~−0.020 total at 4x); L257 width slope (−0.068 at 2x width) scaled to C4's 1.3x; C5 ≈ depth analog of L257's effect; C2 anchored on the 1B MoE-vs-dense gap of +0.04 against MoE.

**Ranking-match budget:** first matches the 2.8B ranking at **200M tokens** (HYPOTHESIS). At 50M, lookup-size effects (C1) and depth effects (C5) are underweighted and will misorder. The C2-vs-others boundary may not stabilize until 650M given its near-zero prior.

## Q3 — What L257 implies

L257 bought −0.068 NLL but left MC600 at −0.030 [−0.060, +0.002] and only converted to IF (+0.025) after SFT (MEASURED-GPU). Implication: dense FFN width buys likelihood/fluency, not multiple-choice knowledge — the MC signal is at best flat, and possibly a calibration/format artifact of wider models. Capacity should therefore go where MC-type knowledge demonstrably lives: **lookup memory first (d)**, then **depth**, then width only as a residual.

**Single discriminating experiment:** the C5 (L258, 6-loop) run at 2.8B, paired against L255 and L257 with a shared seed protocol and the same SFT. It adds 50% compute with zero new params. Three outcomes separate the explanations: (i) L258 NLL ↓ and MC600 ≥ L255 → depth converts capacity to knowledge; width specifically doesn't → route capacity to depth/lookup; (ii) L258 NLL ↓ but MC600 also flat → neither width nor depth moves MC; capacity should go to Engram rows (C1) — a lookup-saturation ceiling; (iii) L258 NLL flat → the L257 NLL gain came from width×something interactions, and all dense scaling here is low-yield. It reuses an already-configured run, so it is the cheapest experiment that touches all three hypotheses at once. Add a per-option length-normalization audit of L257's MC600 items (ANALYTIC on existing logits) as a free calibration check.

## Q4 — GEMV kernel predictions

Current 120.7 MMAC/s = 24% of issue peak means roughly 3 extra overhead cycles per MAC (DERIVED: 1/0.24 − 1), i.e. unpack/issue overhead dominates, not MAC issue itself. Predictions (all HYPOTHESIS until the frozen measurements land):

- **Per-row-scale symmetric INT4:** 132 [120, 148] MMAC/s. Removes only a few scalar ops per row; the per-element unpack path is untouched.
- **Batch-4 GEMM:** 185 [140, 235]. Unpack cost amortized over 4 activation columns; if unpack is ~half the overhead the ceiling approaches ~2x, but register pressure and strided loads on the RSP likely cap it below that.
- **INT2:** 195 [145, 245]. Half the weight bytes halve load/unpack traffic, but the multiply-accumulate chain itself (and 2-bit shift/extract) keeps it under 2x.

**Pareto winner: batch-4 INT4.** It raises throughput with **zero quality cost** and no training change — the existing INT4 QAT checkpoints carry over; the only requirement is an activation layout holding 4 columns and weights staged so one unpack feeds 4 MACs. INT2's comparable speedup would require INT2 QAT (HYPOTHESIS: +0.03–0.08 NLL regression) plus a quality-risk re-quantization, so it only wins if batch-4 physically under-delivers. Note batch-4 needs ≥4 activation columns resident, which is natural only in GEMM form, not strict GEMV — a kernel-shape change to verify on hardware.

## Q5 — Streaming and SDRAM

**(a) Routing source.** Previous-token routing. A per-expert fetch is 0.42 MB ≈ 28.5 ms at 14.76 MB/s (DERIVED: 0.42/14.76), and the usable prefetch window is ~100 ms (MEASURED-PHYS context), so the route must be known one layer early. Previous-token routing gives a full layer of lookahead and the history already shows it costs nothing: 3.434 vs 3.422 at-layer (MEASURED-GPU). At-layer routing would expose PI wait mid-layer; token-hash avoids a router but has no evidence and discards learned routing; early-layer routing works but adds a dependency for no demonstrated gain over prev-token.

**(b) SDRAM split (≈56 MiB).** Engram 1x = 35.65 MB (ANALYTIC) + C2a experts ≈ 9.45 MB INT4 (DERIVED: 18.9M × 0.5 B) ≈ 46 MB, leaving ~10 MB scratch. Reject Engram 1.5x (53.5 MB, ANALYTIC): it evicts experts and forces 8 random SD reads/token (+7.6 ms contended, MEASURED-PHYS) plus serialization risk against PI. Holding −0.017 NLL (replicated) is a better trade than a fragile memory layout.

**(c) Pre-registration.** P(top-1 MoE + shared expert beats equal-active-MAC dense at 2.8B) ≈ **0.40** (HYPOTHESIS). The 1B history shows only +0.04 NLL vs dense, uncompute-matched, without Engram; the dense control gets the same Engram and can spend its budget on width/depth instead.

## Q6 — SD card use

Build **prompt-time staged banks**, not per-token tables. Per-token C1 lookups hit the measured failure mode directly: 512 B random reads at 793 µs p50, 8/token (MEASURED-PHYS), and an SD read issued during a PI DMA serializes (MEASURED-PHYS) — so C1 cannot be combined with C2/C3 streaming without an unbounded stall (MEASURED). Staging at prompt time amortizes one bulk read at 22.2 MB/s (MEASURED-PHYS) and overlaps with the user reading the prompt.

Main failure mode: **table drift/staleness and budget** — a bank staged from the first tokens may be wrong for where the conversation goes, and a large staged bank collides with the ~56 MiB SDRAM budget. Cheap test: pre-register a staged-bank run where the bank is selected from a 128-token prefix and score NLL vs a full-context oracle bank; the gap (HYPOTHESIS: <0.01 NLL if prefix selection suffices) decides whether staging is safe. Fallback: none — C1-on-SD is only worth ~−0.020 NLL (Q2) for +8 ms/token and a new failure surface.

## Q7 — Two highest-value physical experiments

1. **C2a end-to-end on hardware.** It simultaneously exercises three untested simulator terms: the MoE stage model (extrapolation), expert prefetch/PI overlap (extrapolation), and the CPU-bound-at-535 ms prediction with the slot-reuse fix that keeps RDRAM at 6.5 MB. C2 is the only candidate already at the RDRAM limit (7.76 vs 7.597 MB rule) under a sim whose MoE term has never seen a physical point; one run either rescues or kills the family.
2. **C3 streamed-cores run.** The streamed-FFN term was fitted only on 1.59–6.34 MB banks (MEASURED-PHYS); C3 predicts 7.11 MB/token and 66 ms exposed PI wait — 3.4× beyond the largest calibrated point on a different access pattern. It tests whether the "2.2× RSP time" rule extrapolates, which gates every future streaming design, not just C3.

Skip physical runs of C1/C5 first: they change lookup size and loop count, both inside the well-calibrated regime (the one held-out shape scored +2.9% time / +32 B; MEASURED-SIM), so their sims are decision-grade already.

## Q8 — Most likely missing pieces

1. **Distillation.** Nothing in the recipe moves knowledge from a bigger teacher into the 11.4M footprint; at this scale KD typically outperforms scaled-up lookup augmentation per FLOP. Test: distill a 200M-token L255 from the L257 checkpoint under the proxy ladder and compare val NLL/MC vs the matched-budget from-scratch run.
2. **Fact-saturation in the data mix.** 16% facts and 6% simplewiki (MEASURED-GPU) is thin for MC-style recall, and MC is exactly where L257's capacity failed to help. Test: 200M-token rank run with facts upsampled 2× against a matched-token control; look for MC600 movement without NLL regression.
3. **Decoding/EOS calibration.** Clean-EOS .957 failed the .98 guard (MEASURED-GPU), which caps product quality regardless of NLL. Test: re-SFT L255 with EOS-token loss weighting and sweep greedy vs temperature on prompt-strict/clean-EOS; this is a CPU-hours fix on an existing checkpoint.
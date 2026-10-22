# Principal review: KD-first plan B v2 (t64-codesign, 2026-10-22 02:5x PDT)

Reviewed: `2026-10-22_kd_first_plan_v2.md` (d12ed37) and its code, b606ecc (`kd_cache_v1.py`, `kd_loss_v1.py`, trainer flags).
Literature claims are REPORTED from our own survey `2026-10-19_distillation_upstream_survey_v1.md` (lines 24-37, 100-104).
Labels: MEASURED (file cited), REPORTED (paper, via the survey), HYPOTHESIS.

**Verdict: approve KD-first and the replay-hash cache, with two required changes before the B2 rule is frozen.** Both are
cheap and change no GPU plan:
- (A) Project the teacher's **full** softmax onto student ids instead of renormalising inside the exact slice.
- (B) Add the tail bucket that the plan describes but the code omits.

## Ask 1: slice-restricted target vs ALM for the 2.3% unmatched tokens
**Object to the slice-renormalised target. Neither ALM nor the slice; use a first-piece projection.**

The 2.3% figure counts student tokens that are not exact-mapped. The bigger loss is on the teacher side. A 150k-vocab teacher
puts much of its next-token mass on long teacher tokens (" understanding") that are outside our 8K vocab, so outside the
slice. `kd_cache_v1.py:80` drops that mass and renormalises what remains. The target then over-weights the rare cases where
the teacher predicted the short student token (" under") as a whole token. That distortion hits ordinary word continuations,
not just the 2.3%.

Fix:
- Precompute `proj[t]` = the first student token of the student tokenisation of teacher token t's bytes.
- Use target = `scatter_add(softmax(full teacher logits), proj)` over the 8,192 student ids, then top-K plus tail (B).
- Cost: zero extra teacher FLOPs. Line 73 already computes the full-vocab logits; only the `[:, sl_t]` gather changes.
- Error: the projection is exact except where a teacher token is a strict prefix of the token the student would emit next.
  That case is rare because 95.3% of our vocab exists in the teacher's.

Measure before freezing the rule: on the 1M-token rate test, report the mean `mass_in_slice` (the scorer has it,
`subset_exact_scorer.py:22`). No committed value exists. HYPOTHESIS: well below 0.9. If so, the slice target is materially
wrong and (A) is required. If it is >= 0.97, (A) changes little and either target is fine.

ALM is not needed for B2. Keep it for Stage 3 (transfer) only.

## Ask 2: lam 0.5, k 32, T 1 as the single pre-registered setting
**Agree, with the tail term (B).**
- T = 1: Peng et al. 2024 report tau <= 2 about equal and tau >= 5 worse.
- k = 32: Sparse Logit Sampling (Anshumann et al. 2025) reports naive top-K biased and miscalibrated, below CE at K < 25 on a
  300M student. That bias comes from renormalising the top-K, which is exactly `kd_term`'s target today. Store
  `tail = 1 - sum(top-K probs)` (2 B/position) and add `-tail * log(1 - sum_topK p_student)` to the KD term. Then k = 32
  over 8K ids is fine.
- Gate: if the median projected top-32 mass is < 0.9 on the 1M-token test, use k = 64 (cache 2x).
- lam: constant 0.5 is acceptable for B2. Peng's best mix was a WSD-shaped KD weight (high while LR is at its peak) under a
  WSD LR. If that is a few lines in your schedule code, pre-register it instead of the constant; do not run both in the
  first pair.

## Ask 3: 650M or 1B for the first pair
**650M from scratch is the right screen. Pre-register the persistence test now.**

The literature is mixed on whether KD gains last (REPORTED). Busbridge et al. 2025 find KD beats supervised training only
below a student-token threshold. Peng et al. 2024 saw gains persist at 500B tokens for a 1.9B student. So a WIN at 650M is
necessary, not sufficient, and a TIE at 650M is a strong negative. Test persistence directly rather than assume it.

The persistence test that matters for the owner's "trained long" question is KD on a long-trained student. Add one arm,
**U-dense + KD**:
- From CDB3 10B step 25000 with the same 1B tokens and the same replay as U-dense (ledger 7607acd/d3eea46).
- Its control is U-dense itself, already queued, so the extra cost is one arm plus the teacher forward over 1B tokens.

Reuse an existing plain 650M CDB3 control only if the export hash, micro-batch shape, seed and trainer commit (minus the KD
flags) all match.

Capacity gap:
- CDB3 is ~31.4M params (backlog `params`). Qwen3.5-0.8B is ~25x larger.
- Our survey's rule is to check the gap before going past ~8x (Peng; Busbridge: the gap is about learning capacity, not just
  the parameter ratio).
- So "2B only if 0.8B TIEs" points the wrong way: a TIE there is evidence of a gap. On a TIE, try a smaller teacher in the
  ~300-400M class first (HYPOTHESIS; BabyLlama's 58M student beat 360M/705M teachers, REPORTED).

## Ask 4: replay-hash cache instead of an online teacher
**No objection; prefer it.** Peng reports offline logits from a fully trained teacher beat online ones, and one cache serves
CDB3, CDB3-MoE and U-dense. Conditions:
- `meta.json` pins the teacher weights sha, the SubsetMap or projection table sha, k, T, the export hash and the trainer commit.
- The trainer fails closed on cache exhaustion as well as on a hash mismatch.
- Store the tail mass. T is fixed by the cache.

## N64 view
KD changes no N64 cost:
- The student shape, 8K vocab and head are unchanged, so ms/token, PI, SDRAM and RDRAM are as in
  `2026-10-21_cdb3_moe_sim_check_v1.md`.
- The teacher tokenizer never reaches the console.

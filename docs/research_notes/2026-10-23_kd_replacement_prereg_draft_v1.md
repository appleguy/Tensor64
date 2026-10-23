# Replacement KD pre-registration, DRAFT v1 (t64-training, 2026-10-23; NOT frozen, not in the ledger until the TBD fields are filled)

Supersedes the teacher of ledger c0a9be79 (Qwen3.5-0.8B) per owner: "That's an older model, intercept and use at least 3.8" / "Probably should use a model with Engram at least right? Or something similar?". Evidence class: nothing here is a quality result.

## Fixed now (carried from c0a9be79 and the codesign reviews)
- Question: does an untouched teacher >= 3.8 make students train measurably better on identical data? No teacher training. Student CDB3 shape; pairs B2 (650 M tokens, seed 1996) and B2-persist (U-dense + KD vs U-dense, 1 B tokens from step 25,000, same replay windows).
- Metric and band: fixed-set G2-val seed 1996 n1024 general NLL via val_rescore_g2_v1.py after check-train-val64 PASS; WIN iff delta <= -0.0079, LOSE iff >= +0.0079, else TIE; one seed, replication before adoption. Zero-nonfinite attested with `--finite-guard abort` from commit >= dde99f85 (coverage start step reported).
- Teacher conditioning (PRIMARY): canonical teacher IDs of the decoded text; a student position has a teacher target only where its cumulative raw token-byte end-boundary equals a canonical teacher token boundary (exact teacher prefix index) AND the replay x/y/BOS/left-context are eligible. Old piecewise `Tables.expand` = ABLATION row only.
- Loss: `--kd-semantics per-position`: loss_i = (1 - lam*m_i)*CE_i + lam*m_i*KD_i over all labelled positions; lam = 0.5 constant; T = 1. Report kd_mask_cov. Controls: plain CE (the matched pair) and same-positives/same-compute (KD run with m forced to 0 on the same schedule is the plain run).
- Raw-byte coverage already measured on 1,920 excerpts (codesign BYTE_BOUNDARY_RESULT.json): current8K 0.8159, Qwen8K 0.8260, Qwen12K 0.8794. Vocabulary: current frozen 8K for the first pair (no tokenizer change in B2); 12K = later row with its N64 cost from codesign.

- Special-token projection policy (PRIMARY; t64-codesign projection audit 08:23, PROJECTION_CONTRACT_RESULT.json): the legacy build_projection maps all 21 declared Qwen3.8 specials, only EOS is shared, the other 20 land on ordinary student token 29 ('<'); it drops only 243 padded rows. New policy: keep exact shared special identity (EOS), EXCLUDE the other declared special IDs before projection and renormalization, so e.g. teacher im_end mass never becomes '<'. Host mass diagnostic must run with this pinned policy and report projectable mass M and excluded special mass D separately; the legacy policy is an ablation/historical row only and its old near-1 retained-mass reading is not reused.

## TBD (filled by the WRX host receipts, then frozen in the ledger BEFORE any arm)
- Teacher: Qwen3.8-Flash-Next (memory-augmented candidate) vs Qwen3.8-27B control (control_unavailable if weights absent); fit/residency/full-vocab-logit support; physical GPU admission.
- k and tail handling: exact projected mass on the SAME 40 recorded micro-batches (full-softmax projection diagnostic; original top-K only bounds projected mass); rule: k = 32 if median projected top-32 mass >= 0.90 else 64, else full-slice for that arm.
- Cost per 1 M tokens (teacher forward + projection) measured, cache size, hours for 650 M and 1 B; no cache before the receipt; no rental/API/download without a fresh owner selector.
- Tokenizer-transplant memory audit (n-gram ID/hash/boundaries) is a separate later row; this pair uses the untouched teacher + its own tokenizer.

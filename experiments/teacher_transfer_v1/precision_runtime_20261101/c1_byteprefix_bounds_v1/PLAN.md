# Frozen C1 byte-prefix probability bounds study

**Experiment:** `tensor64-c1-prefix-bounds-v1`, November 2, 2026. Research-scoped original LFM2.5 posttrained 660×128,000 native full-logprob rows on WRX80 CPU only. Original tokenizer, trained Ultra checkpoint, EOS/PAD, GPU leases, source roles and raw logits unchanged.

**Question:** For the 24 documented direct teacher-gold-to-Ultra-gold first-hop ID mismatches, how much of the exact *decoded-byte-prefix event* is already represented by the native teacher's first-token distribution, rather than by the approximate first-hop single-Ultra-ID mapping? This is NOT the probability of the canonical student BPE token: sampling a byte prefix is a different event from emitting that exact student token.

## Predeclared cohort and comparisons

1. Use the existing frozen `strict_byte_target_mask.u8` (660 rows, exactly 606 qualified); the 24 mismatches are selected deterministically from the source-pinned first-hop mapping.
2. Preselect **eight direct-matching qualified rows per source family** as comparison controls, lowest original row index in each source family (six families, 48 controls). No score-dependent selection.
3. For each of 72 contexts, and independently for original BF16, official Q8_0, and Unsloth Q8_K_XL, normalize all **128,000** native teacher output classes, including specials and orphan/unknown mass.
4. Let `u` be the raw ByteLevel bytes of the Ultra gold piece at a verified common decoded-byte prefix. The *lower bound* on `P(next decoded visible bytes begin with u)` is the mass of emitted **ordinary** teacher tokens with decoded bytes starting with `u` (including equal and teacher-longer tokens). The *uncertain* term is the mass of ordinary teacher tokens that are nonempty strict prefixes of `u`, plus native specials and missing/orphan tokens that might emit zero or unspecified visible bytes. `upper = lower + uncertain`, capped at 1. No assumed multi-token completion, no continuation logit cache.
5. Compare these unconditional bounds with the original unconditional first-hop gold-ID probability `P_approx = conditional_gold_prob × (1 − residual)`. Record the per-row discrepancy and exact teacher-gold probability. Do not claim `P_approx` is a bound or that this estimates KD quality.
6. Publish only aggregate mean/median/p95/max, family/whitespace-start strata, and counts. Write source-scoped private numeric per-row records with SHA256, preserve all original source hashes. Model logprob mass absolute error ≤5e-5; event partition closure ≤2e-8; stable, deterministic readback. Verify 24/582 match counts and original 49 zero-inbound Ultra IDs. Fail closed on role, source, special, mask, row identity or model mismatch.

**Important semantics:** A special or unknown class is conservative *uncertain* mass, not automatically EOS; LFM EOT=124900 is not Ultra EOS0 training authorization. A teacher token strictly longer than `u` contributes to its byte-prefix event even if the source-to-Ultra first-hop ID differs. The upper bound says nothing about pretokenizer-induced canonical student token identities without a proper automaton. No C1 training or lockbox access. Historic source-role and rights residuals remain UNCLEAN. This is a small, exploratory, source-qualified scoring test, NOT a model-quality evaluation.

**Do not run if** originals are not byte-identical to committed C1 audit pins; if source-gold metadata isn't present; if output already exists; or if a prior independent audit cannot validate the source identity. Distinct copy-once private output folder: `F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\CPU_C1_BYTE_PREFIX_BOUNDS_20261102_01`. Preserve artifacts through at least November 30, 2026.

Owner: Tensor64 tokenizer/adapter research, integrated into SCO-413 and SCO-396. Does not dispatch GPU work or alter a running SCO-414 experiment.

# Factual-likelihood eval v1: seven 1B-token models (2026-10-14)

Status: results MEASURED-TRAIN (WRX80, CUDA, single run per model, no seeds repeated); interpretation marked HYP.
Scorer: `experiments/t64_quality/eval_factual_likelihood_v1.py` (schema `t64-factual-likelihood-v1`). Result JSONs: `T:\z-scratch\t64q1\factual_likelihood_v1_20261014\` (one per model; checkpoint SHA-256 and items SHA-256 are recorded inside each).

## Items and contamination

- 600 multiple-choice items (100 per category: science, geography, history, everyday, language, arithmetic) plus 100 free-form items. Chance accuracy (mean 1/n_choices) = 0.2452; everyday is 0.221 because it has some 5-choice items, other categories 0.25.
- Candidates 1186 (science 260, geography 212, history 175, everyday 260, language 100, arithmetic 179), then contamination-screened and 100 kept per category. Language kept all 100 candidates.
- Contamination screen (`screen_factual_items_contamination_v1.py`, frozen 8K tokenizer): scanned 1.257B refined_v2 tokens and 0.279B sft_v5 tokens. Final rule dropped **9** items (7 hit refined_v2, 5 hit sft_v5, some both; 0 hit the locked 48 prompts): science 2, geography 2, history 3, everyday 1, arithmetic 1.
- Not dropped but noted: 144 items with some 8-gram window hit below the drop thresholds, and 29 short templated questions with an exact question match. An initial 8-word rule dropped 35 items and over-dropped templated language items; a 12-word floor was added and drops re-derived from recorded stats. The rule is post hoc, so residual leakage is possible.
- Caveat: the `items_sha256` / `freeform_sha256` stored in the result JSONs (f5bac606..., dffe38f4...) differ from the receipt/Mac file hashes (870e9253..., ab3f929a...). All seven results agree with each other, so they scored the same WRX80 files; the likely cause is line-ending conversion in the Windows checkout, but byte-identity with the Mac copy is NOT verified.

## Models

All checkpoints are final.pt of 7630 steps (1.0B tokens) except L90b (SFT v5 on L10, 2336 SFT steps). Parameters: L10 24.7M, L20 21.0M, L30 10.9M, L35 14.4M (INT3 QAT), L80 12.0M (head rank 128), L110 79.6M (L80-style resident core plus Engram v2 tables), L90b 24.7M.

## MC accuracy (acc_norm), n = 600, chance 0.2452

SE is sqrt(p(1-p)/n), about 0.018. "d" = acc minus chance. Margin = mean (correct minus best wrong) normalised log-likelihood margin.

| model | chat acc (SE) | chat d | chat margin | plain acc (SE) | plain d | plain margin |
|---|---|---|---|---|---|---|
| L10_g11 | 0.270 (0.018) | +0.025 | -1.20 | 0.290 (0.019) | +0.045 | -1.40 |
| L20_g3 | 0.278 (0.018) | +0.033 | -1.33 | 0.288 (0.018) | +0.043 | -1.46 |
| L30_resident_core | 0.263 (0.018) | +0.018 | -1.26 | 0.270 (0.018) | +0.025 | -1.38 |
| L35_resident_core_big_int3 | 0.273 (0.018) | +0.028 | -1.30 | 0.263 (0.018) | +0.018 | -1.41 |
| L80_resident_core_head128 | 0.260 (0.018) | +0.015 | -1.24 | 0.265 (0.018) | +0.020 | -1.48 |
| L110_resident_core_engram | 0.268 (0.018) | +0.023 | -1.35 | 0.268 (0.018) | +0.023 | -1.40 |
| L90b_sft_v5_on_L10 | 0.278 (0.018) | +0.033 | -1.74 | 0.283 (0.018) | +0.038 | -1.60 |

Per category acc_norm (chat / plain); each cell SE about 0.040-0.047 (n = 100), so single-category differences below about 0.09 are noise.

| model | science | geography | history | everyday | language | arithmetic |
|---|---|---|---|---|---|---|
| L10_g11 | 0.22 / 0.31 | 0.31 / 0.33 | 0.32 / 0.35 | 0.22 / 0.22 | 0.30 / 0.25 | 0.25 / 0.28 |
| L20_g3 | 0.26 / 0.27 | 0.34 / 0.38 | 0.32 / 0.34 | 0.24 / 0.22 | 0.26 / 0.26 | 0.25 / 0.26 |
| L30_resident_core | 0.27 / 0.26 | 0.28 / 0.32 | 0.30 / 0.30 | 0.24 / 0.26 | 0.22 / 0.23 | 0.27 / 0.25 |
| L35_resident_core_big_int3 | 0.28 / 0.27 | 0.28 / 0.29 | 0.28 / 0.30 | 0.23 / 0.24 | 0.22 / 0.20 | 0.35 / 0.28 |
| L80_resident_core_head128 | 0.30 / 0.28 | 0.28 / 0.28 | 0.29 / 0.32 | 0.21 / 0.22 | 0.24 / 0.24 | 0.24 / 0.25 |
| L110_resident_core_engram | 0.31 / 0.23 | 0.29 / 0.32 | 0.32 / 0.34 | 0.24 / 0.24 | 0.20 / 0.23 | 0.25 / 0.25 |
| L90b_sft_v5_on_L10 | 0.32 / 0.33 | 0.32 / 0.30 | 0.36 / 0.38 | 0.27 / 0.22 | 0.22 / 0.24 | 0.18 / 0.23 |

## Free-form reference NLL per token (n = 100; lower is better)

"beats" = fraction of pairs where the true reference has lower NLL than 3 answers borrowed from other questions (chance 0.5, 300 pairs).

| model | chat NLL | plain NLL | chat beats | plain beats |
|---|---|---|---|---|
| L10_g11 | 6.81 | 7.62 | 0.61 | 0.58 |
| L20_g3 | 6.94 | 7.74 | 0.59 | 0.56 |
| L30_resident_core | 6.87 | 7.55 | 0.58 | 0.55 |
| L35_resident_core_big_int3 | 7.23 | 8.02 | 0.56 | 0.56 |
| L80_resident_core_head128 | 6.76 | 7.89 | 0.56 | 0.54 |
| L110_resident_core_engram | 7.08 | 7.65 | 0.57 | 0.54 |
| L90b_sft_v5_on_L10 | 8.80 | 8.56 | 0.61 | 0.60 |

## Conclusions

1. MEASURED-TRAIN: every model scores 0.260-0.278 (chat) and 0.263-0.290 (plain) against chance 0.245, SE about 0.018. The spread between models (about 0.03) is under 2 SE, so the models are statistically indistinguishable from each other, and each is only about 1-2.5 SE above chance (d = +0.015 to +0.045). Category cells (n = 100) are noisier still; the only cells that look consistently above chance are history and geography (0.28-0.38), and language and arithmetic sit at or below chance for most models.
2. MEASURED-TRAIN: L110 (Engram v2, 79.6M parameters including Engram tables, versus 12.0M for the otherwise identical-core L80) shows no MC gain: chat 0.268 / plain 0.268 versus L30 0.263 / 0.270 and L80 0.260 / 0.265. The roughly -0.21 validation NLL that Engram bought did not move factual MC. HYP: the Engram gain is local fluency / n-gram pattern capture (bigram and trigram hashed rows), not stored knowledge.
3. MEASURED-TRAIN: SFT v5 on L10 (L90b) worsened free-form reference NLL: chat 6.81 -> 8.80, plain 7.62 -> 8.56, while MC accuracy stayed inside noise (0.270 -> 0.278 chat). The chat-framed free-form likelihood of factual answers got worse; the short-answer distribution moved away from the references.
4. MEASURED-TRAIN: free-form "reference beats borrowed answer" is 0.54-0.61 (chance 0.5, binomial SE about 0.029 on 300 pairs), a weak signal that agrees with the MC result. Chat and plain prompt styles give the same MC conclusion; chat framing lowers free-form NLL by about 0.6-0.9 nats for the pretrained models.
5. HYP (root cause): about 40 tokens per parameter (1.0B tokens over 25M parameters; 12-13 tokens per parameter counting L110's Engram tables) is far too few for these models to store facts at this scale; knowledge capacity needs many more exposures per fact than one pass over about 1B tokens gives. Not tested here: the evidence is the flat MC curve across architectures, not a token-count ablation.

## Decision

Run the lead architecture (L150_resident_core_engram_fullhead: L30 resident core, tied full 8192x512 head, Engram v2 as in L110) for **5.0B tokens** (38150 steps x 131072 tokens, 4.5 epochs of refined_v2 general) with per-1B checkpoint factual-likelihood evals at steps 7630, 15260, 22890, 30520 and final (38150), plus the 48x128 locked eval on the final. Queue job: `L200_lead_5b` (`queue_long_v2_append_wave8_L200_lead_5b.json`). A rising MC curve over checkpoints would support the token-count hypothesis; a flat one would point instead to model capacity or the corpus.


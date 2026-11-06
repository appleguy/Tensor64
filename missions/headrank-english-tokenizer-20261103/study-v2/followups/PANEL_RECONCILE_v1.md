# PANEL_RECONCILE_v1 (SCO-827): why the two panels disagree

Scope: CPU only, stored tokenizers, pinned inputs. No GPU, no training, no inference, no SC64, no network.
Code: `panel_reconcile_v1.py` (this directory). Tests: `test_panel_reconcile_v1.py` (24 pass). Private results:
`/Volumes/NVM/Tensor64-Private/working/overnight-sco574-qwen/SCO-827/run05/` (section 11).

Evidence labels. HOST = a CPU measurement on this Mac Pro: token, byte, word and n-gram counts from the pinned tokenizers
and inputs. ANALYTIC = arithmetic on those counts: ratios, additive decompositions, the seeded bootstrap, rank
correlations, direct standardisation. In every table, count, byte and bytes/token columns are HOST; percent, pp, CI
and rho columns are ANALYTIC. Sign convention: "native/X" is native16K bytes/token over X bytes/token minus 1, so
positive means native16K wins. All CIs are percentile 2.5/97.5 of a row bootstrap, 2,000 resamples, seed 827.

## 0. Verdict and recommendation

Question. Panel 1 (study-v2 dev split) has native16K ahead of Lightning by +11.74% and Mellum by +13.77% in bytes/token.
Panel 2 (SCO-637 curriculum panel) has Mellum +4.88% and Lightning +4.29% ahead of native16K. Same bytes, same
tokenizers. Does in-distribution bias explain the disagreement?

Verdict: EXPLAINS, but only at phrase level, and only an observational (standardisation) explanation, not an intervention.

- The two coarse overlap measures that were asked for do NOT explain it. Word types and byte 4-grams of both panels sit
  at 91 to 97% inside native16K's fit corpus (section 5), and re-weighting panel 2 to panel 1's 4-gram coverage mix
  leaves it at -4.70% (section 6). Taken alone they would say "does not explain".
- Word 3-gram coverage against the fit corpus does. Panel 1 has 30.5% of its word 3-grams in the fit corpus; panel 2 has
  7.2% (section 7). Binned by that coverage, the two panels agree: below 12% coverage native16K LOSES in both
  (panel 1 -7.6%, panel 2 -5.8%), and panel 1 itself climbs to +8.7%, +14.2%, +29.9% as coverage rises. Re-weighting panel 1
  to panel 2's coverage mix gives -4.85%, against panel 2's own -4.66%. A length control (section 7.3) leaves this intact.
- The literal reading "same sources" is false: dev and train sources are disjoint (section 1). The bias is family-level
  phrase proximity (SmolTalk-style assistant prose), not leakage.
- Mechanism that fits (section 8): native16K has no pre-tokenizer, so 41.7% of the bytes it emits on its own fit
  corpus sit in tokens that span a word boundary, against 33.4% on panel 1 and 16.9% on panel 2. Lightning and Mellum emit
  none. Those phrase tokens are where native16K's lead comes from, and they only fire on text whose phrases it has seen.

Recommendation.
1. Panel 1 must not drive the choice. Its +13.8% measures native16K on text whose phrases occur in its fit corpus (94.4% of
   panel 1 bytes are in units at or above 12% word 3-gram coverage; 18.9% of panel 2 bytes are).
2. Panel 2 should set the working direction for curriculum-register text: Mellum +4.88% and Lightning +4.29% over native16K,
   both CIs excluding zero (section 4). It is the panel that resembles what the student tokenizer will see, but it is small.
3. Neither panel is powered to gate. Gate on one combined held-out panel: drawn from the deployment text (the Tensor64
   curriculum registers), source-disjoint and fit-disjoint from every candidate's fit corpus, with at least about 300 rows
   (the 75-row bootstrap SD of 1.12 pp scales to about 0.56 pp, a CI of roughly +/-1.1 pp; ANALYTIC 1/sqrt(n) scaling),
   gating on the deployment-register stratum, and always reporting the table of section 7.2 (delta by word 3-gram
   coverage bin). A panel-wide pooled number is not a safe gate while coverage mixes differ this much.
4. Untested idea, not a result: native16K's recipe could be rematched by fitting on deployment-like text. Panel 1 says
   nothing about that, because it only measures the SmolTalk-fit variant.

## 1. Inputs and pins

| item | value |
|---|---|
| native16K | `english_ascii_16384_uncapped`, ByteLevel BPE, no regex pre-tokenizer, vocab 16384, sha256 dd5f27c2d4c0cc8bd44082f29f1658b554c0e505a8e32c444cfb5aef52ed0552 |
| Lightning | `teacher_subset_16384`, vocab 16384, sha256 b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98 |
| Mellum | Mellum2_OPTIMIZED_ASCII16K, vocab 16384, sha256 cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582 |
| study source corpus | `plain_ascii_core_CANDIDATE_ONLY.jsonl`, sha256 33047ee54a66c47bba9b574202de3a487f38eddf0e2227100c2bbd1414322c94 |
| panel 2 | SCO-637 `TENSOR64_UTF8_CURRICULUM_V1.jsonl` (read-only), sha256 a50eb914130170bc910bc90f6db9eae6def50449d37c1086bfd7557b08b595d3 |
| ABI | `candidate_abi_v1.json`, sha256 3ac45821afe671c4e5be15ce0ae337e8335724cc543ab6b4c7f786308dfd8750 |

Panel 1: dev assistant messages, 444 messages, 153,850 bytes (openhermes-50k, everyday-conversations,
explore-instruct-rewrite); a user-role supplement of 439 messages and 101,662 bytes is reported alongside.
Native fit corpus: 8,426 train assistant messages, 11,798,376 bytes (smol-magpie-ultra-short, smol-contraints).
Train and dev sources are disjoint; 0 exact train messages were removed against dev; the semantic near-duplicate audit
was NOT PERFORMED (recorded in `corpus_boundaries`). Panel 2: 75 of 96 rows admitted (21 rejected as non-ASCII),
11,451 bytes, prompt (4,333 B) and reference (7,118 B) measured separately, 12 families. Round-trip failures: 0 for
every candidate on every panel. All pins were checked before use by the script; a mismatch aborts.

## 2. Reproduction [HOST counts, ANALYTIC percentages]

Pooled bytes/token. Panel 2 matches SCO-637 to 6 decimals (asserted in the tests); panel 1 matches
`aggregate_results.json` exactly (tokens, bytes/token and per-source values, `match_exact` true).

| panel | bytes | native16K | Lightning | Mellum | native/Lightning | native/Mellum |
|---|---:|---:|---:|---:|---:|---:|
| panel 1 assistant (444 msgs) | 153,850 | 4.674161 | 4.183094 | 4.108473 | +11.74% | +13.77% |
| panel 1 user supplement (439 msgs) | 101,662 | 4.448713 | 4.268464 | 4.228165 | +4.22% | +5.22% |
| panel 2 pooled (75 rows) | 11,451 | 3.863360 | 4.029205 | 4.052017 | -4.12% | -4.66% |
| panel 2 prompts | 4,333 | 3.586921 | 3.810906 | 3.790901 | -5.88% | -5.38% |
| panel 2 references | 7,118 | 4.053531 | 4.174780 | 4.229352 | -2.90% | -4.16% |

Panel 2 token counts: native16K 2,964, Lightning 2,842, Mellum 2,826. Equivalent to the briefing figures: Mellum over
native16K +4.88%, Lightning over native16K +4.29%. Panel 1 tokens: 32,915 / 36,779 / 37,447.

## 3. Per-stratum decomposition [HOST counts, ANALYTIC contributions]

All candidates encode identical bytes, so the pooled delta is exactly additive over strata:
native/X = (sum T_X - sum T_native) / sum T_native, and a stratum contributes (T_X,s - T_native,s) / sum T_native in pp.
The residual of every decomposition is below 1e-13 pp.

Panel 1 assistant, by source (sorted by contribution):

| source | units | bytes | byte share % | native16K | Lightning | Mellum | native/Mellum % | contrib (pp) | native/Lightning % | contrib (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| openhermes-50k | 222 | 124,625 | 81.0 | 4.643 | 4.128 | 4.048 | +14.70 | +11.99 | +12.48 | +10.18 |
| everyday-conversations | 185 | 23,848 | 15.5 | 4.735 | 4.351 | 4.309 | +9.87 | +1.51 | +8.81 | +1.35 |
| explore-instruct-rewrite | 37 | 5,377 | 3.5 | 5.175 | 4.849 | 4.763 | +8.66 | +0.27 | +6.74 | +0.21 |
| sum | 444 | 153,850 | 100.0 | | | | +13.77 | +13.77 | +11.74 | +11.74 |

One source, openhermes-50k, supplies 11.99 of the 13.77 pp (87%) on 81% of the bytes.

Panel 2 pooled, by family (sorted by contribution vs Mellum):

| family | units | bytes | byte share % | native16K | Lightning | Mellum | native/Mellum % | contrib (pp) | native/Lightning % | contrib (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dma_memory | 7 | 1,130 | 9.9 | 3.883 | 4.431 | 4.363 | -11.00 | -1.08 | -12.37 | -1.21 |
| longform_conversations | 8 | 1,839 | 16.1 | 4.151 | 4.464 | 4.474 | -7.22 | -1.08 | -7.00 | -1.05 |
| distillation_tokenizers | 6 | 1,103 | 9.6 | 3.714 | 4.116 | 4.116 | -9.76 | -0.98 | -9.76 | -0.98 |
| programming_systems | 7 | 890 | 7.8 | 3.260 | 3.410 | 3.504 | -6.96 | -0.64 | -4.40 | -0.40 |
| engram_retrieval | 6 | 875 | 7.6 | 3.959 | 4.108 | 4.289 | -7.69 | -0.57 | -3.62 | -0.27 |
| n64_hardware | 8 | 1,404 | 12.3 | 3.591 | 3.666 | 3.744 | -4.09 | -0.54 | -2.05 | -0.27 |
| rsp_kernels | 5 | 759 | 6.6 | 3.995 | 4.217 | 4.362 | -8.42 | -0.54 | -5.26 | -0.34 |
| quant_training | 6 | 996 | 8.7 | 4.203 | 4.548 | 4.368 | -3.80 | -0.30 | -7.59 | -0.61 |
| instruction_following | 8 | 971 | 8.5 | 3.869 | 3.915 | 3.931 | -1.59 | -0.13 | -1.20 | -0.10 |
| unicode_technical | 1 | 118 | 1.0 | 3.278 | 3.471 | 3.576 | -8.33 | -0.10 | -5.56 | -0.07 |
| general_conversation | 7 | 822 | 7.2 | 5.043 | 4.670 | 4.670 | +7.98 | +0.44 | +7.98 | +0.44 |
| numeric_symbols | 6 | 544 | 4.8 | 3.181 | 2.819 | 2.761 | +15.20 | +0.88 | +12.87 | +0.74 |
| sum | 75 | 11,451 | 100.0 | | | | -4.66 | -4.66 | -4.12 | -4.12 |

Top 3 strata that push panel 2 negative: dma_memory, longform_conversations, distillation_tokenizers, together about
-3.1 pp of the -4.66 pp, on 35.6% of the bytes. They are the same three against Lightning (-3.2 pp of -4.12). Only two
families are positive, general_conversation and numeric_symbols (a different mechanism; 4.8% of bytes). Panel 1's user
supplement is positive in every source too (openhermes-50k +4.35%, everyday-conversations +9.51%,
explore-instruct-rewrite +10.28%), so panel 1's sign is not specific to the assistant role.

Strata are small (5 to 8 rows each in panel 2); read them as a ranking, not as per-family estimates.

## 4. Bootstrap [ANALYTIC on HOST counts; seed 827, 2,000 resamples, units are rows/messages]

| panel | native/Mellum point | 95% CI | native/Lightning point | 95% CI | stream |
|---|---:|---|---:|---|---:|
| panel 1 assistant | +13.77% | [+11.26, +16.31] | +11.74% | [+9.19, +14.36] | 1 |
| panel 1 user | +5.22% | [+3.52, +6.98] | +4.22% | [+2.43, +6.05] | 3 |
| panel 2 pooled | -4.66% | [-6.81, -2.54] | -4.12% | [-6.45, -1.76] | 2 |
| panel 2 prompts | -5.38% | [-8.31, -2.31] | -5.88% | [-8.76, -2.84] | 5 |
| panel 2 references | -4.16% | [-6.85, -0.96] | -2.90% | [-5.69, +0.30] | 4 |

Paired gap (same resample index, panel 1 minus panel 2): native/Mellum 18.42 pp [15.06, 21.59]; native/Lightning
15.86 pp [12.32, 19.21]. Panel 1 exceeded panel 2 in 100% of the 2,000 resamples. The disagreement is not sampling noise
in either panel. RNG: `numpy.random.default_rng(SeedSequence([seed, stream])).integers(0, n, (n_boot, n))`; the same seed
gives identical CIs (asserted in the tests, and `results.json` is byte-identical across two full runs, section 11).

## 5. Overlap with native16K's fit corpus [HOST counts, ANALYTIC shares]

Fit corpus: 8,426 messages, 29,875 lowercased word types, 109,532 distinct byte 4-grams (inside a message, never
across a boundary). A "type" share is the share of the panel's distinct words or grams found in the fit corpus; an
"occurrence" share weights by frequency.

| text | word types | in fit | word occ. | in fit | 4-gram types | in fit | 4-gram occ. | in fit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| panel 1 assistant | 4,935 | 90.8% | 24,588 | 97.16% | 23,982 | 86.4% | 152,518 | 96.53% |
| panel 1 user | 3,788 | 89.8% | 16,895 | 97.09% | 19,867 | 86.6% | 100,369 | 96.07% |
| panel 2 pooled | 722 | 91.8% | 1,846 | 92.63% | 4,789 | 91.6% | 11,001 | 94.81% |

Type shares depend on sample size (panel 2 is 13 times smaller). The size-matched row draws whole units from the larger
text until 11,451 bytes (200 draws, seeded; mean +/- SD):

| text at 11,451 B | word types | word occ. | 4-gram types | 4-gram occ. |
|---|---:|---:|---:|---:|
| panel 2 (observed) | 91.8% | 92.6% | 91.6% | 94.8% |
| panel 1 assistant | 95.5 +/- 1.1% | 97.2 +/- 0.9% | 95.1 +/- 1.6% | 96.7 +/- 1.2% |
| held-out slice of the fit corpus | 98.7 +/- 0.6% | 99.4 +/- 0.3% | 99.2 +/- 0.5% | 99.6 +/- 0.3% |

Reading: panel 2 is somewhat farther from the fit corpus than panel 1 (unseen words 7.4% of occurrences against 2.8%),
and panel 1 is farther than a held-out slice of the fit corpus itself (97.1% word types, 99.4% word occurrences for the
154 KB control). But the gaps are 2 to 5 pp on measures where every text sits above 91%. That is not a
big enough difference to produce an 18 pp swing in the lead. Section 6 tests this directly.

## 6. Does 4-gram coverage explain the flip? No [HOST counts, ANALYTIC deltas]

Units of both panels are binned by per-unit 4-gram occurrence coverage (quartile edges of the pooled units). Cells show
native/Mellum with its 95% bootstrap CI.

| 4-gram coverage bin | panel 1 | panel 2 |
|---|---|---|
| up to 0.945 | 106 u / 27,987 B: +8.7% [+2.6, +15.1] | 24 u / 3,178 B: -4.2% [-8.8, +1.2] |
| 0.945 to 0.983 | 102 u / 49,941 B: +15.2% [+11.3, +19.5] | 27 u / 4,379 B: -5.6% [-8.2, -3.0] |
| 0.983 to 1.000 | 76 u / 40,954 B: +16.3% [+12.0, +20.8] | 10 u / 1,866 B: -6.7% [-10.6, -2.4] |
| exactly 1.000 | 160 u / 34,968 B: +14.5% [+11.6, +17.2] | 14 u / 2,028 B: -1.1% [-6.6, +4.7] |

In every bin the panels have opposite signs. Direct standardisation (ANALYTIC): panel 2's per-bin values re-weighted
to panel 1's byte mix by 4-gram bin give native/Mellum -4.70% (native/Lightning -4.07%); panel 1 re-weighted to panel 2's
mix gives +12.99%. The 4-gram coverage mix moves the answer by 0.04 pp. Rank correlation across the 15 strata of both
panels between native/Mellum and 4-gram coverage is 0.21 (word coverage 0.48); across panel 2's 12 families it is -0.01
(word 0.25). Byte 4-grams are too short to see what native16K memorises.

## 7. Phrase-level overlap explains it [HOST counts, ANALYTIC shares, rank correlation, standardisation]

Because native16K has no pre-tokenizer, its merges can span words (section 8). The relevant proximity is therefore
phrase overlap: the share of a text's lowercased word 2-grams and 3-grams (inside a text, never across a boundary)
that occur in the fit corpus. The fit corpus holds 474,045 distinct word 2-grams and 1,138,281 distinct word 3-grams.

### 7.1 Panel level, and the ladder

| text | word 2-gram occ. in fit | word 3-gram occ. in fit | native/Mellum |
|---|---:|---:|---:|
| native fit corpus itself (in-sample, 11.8 MB) | 100% | 100% | +33.14% |
| panel 1 assistant | 68.7% (24,145 occ.) | 30.5% (23,702 occ.) | +13.77% |
| panel 1 user | 65.6% (16,456) | 24.8% (16,056) | +5.22% |
| panel 2 pooled | 41.9% (1,697) | 7.2% (1,549) | -4.66% |
| held-out slice of fit (154 KB, scored against the rest) | 82.1% | 48.3% | not encoded |

The in-sample row is native16K encoding its own fit corpus: native 5.957 bytes/token, Lightning 4.614, Mellum 4.474
(native/Lightning +29.10%). The lead falls monotonically with word 3-gram proximity: +33.1, +13.8, +5.2, -4.7.

### 7.2 Per-unit dose-response (coverage bins on word 3-gram coverage; pooled-unit quartile edges)

| word 3-gram coverage bin | panel 1 assistant | panel 2 pooled |
|---|---|---|
| below 0.120 | 69 u / 8,567 B: -7.6% [-10.8, -4.0] | 60 u / 9,283 B: -5.8% [-8.0, -3.4] |
| 0.120 to 0.266 | 119 u / 52,613 B: +8.7% [+5.4, +12.2] | 10 u / 1,544 B: -1.1% [-8.0, +8.3] |
| 0.266 to 0.389 | 124 u / 58,517 B: +14.2% [+11.9, +17.0] | 4 u / 498 B: +7.9% [+4.4, +14.8] |
| 0.389 and above | 130 u / 34,116 B: +29.9% [+24.7, +34.8] | 1 u / 126 B: +4.3% (single unit) |

(Two panel 1 units have fewer than 3 words and are excluded.) Where the panels overlap in coverage, they agree: the
lowest bin has both panels negative with overlapping CIs; bins 2 and 3 for panel 2 are consistent with panel 1's values
inside their wide CIs. Panel 1 is not a "native wins" panel; it is a panel in which 94.4% of the bytes are in units at
or above 12% coverage, against 18.9% for panel 2. Native/Lightning tells the same story (lowest bin: panel 1 -8.1%,
panel 2 -5.4%).

Direct standardisation (ANALYTIC), the quantity the verdict rests on:

| re-weighting | weights (4 bins, byte mix of the donor panel) | native/Mellum | native/Lightning |
|---|---|---:|---:|
| panel 1 at panel 2's coverage mix | 0.811, 0.135, 0.043, 0.011 | -4.85% | -5.61% |
| panel 2 at panel 1's coverage mix | 0.056, 0.342, 0.380, 0.222 | +3.09% | +3.72% |

The first row is robust (panel 2's mix is 81% in bin 1, where panel 1 has 69 units). The second row leans on panel 2
cells holding 10, 4 and 1 units and should be treated as a direction, not an estimate.

Across strata (rank correlation of native/Mellum with phrase coverage): 15 strata of both panels, rho 0.73 (2-gram) and
0.60 (3-gram); panel 2's 12 families alone, 0.62 and 0.29. No p-value computed. Stratum values:

| panel | stratum | units | bytes | 2-gram in fit % | 3-gram in fit % | native/Mellum % |
|---|---|---:|---:|---:|---:|---:|
| panel 1 | everyday-conversations | 185 | 23,848 | 67.8 | 33.0 | +9.9 |
| panel 1 | explore-instruct-rewrite | 37 | 5,377 | 72.9 | 31.5 | +8.7 |
| panel 1 | openhermes-50k | 222 | 124,625 | 68.7 | 29.9 | +14.7 |
| panel 2 | general_conversation | 7 | 822 | 71.5 | 25.9 | +8.0 |
| panel 2 | numeric_symbols | 6 | 544 | 44.3 | 16.7 | +15.2 |
| panel 2 | longform_conversations | 8 | 1,839 | 44.6 | 7.3 | -7.2 |
| panel 2 | distillation_tokenizers | 6 | 1,103 | 39.4 | 7.2 | -9.8 |
| panel 2 | unicode_technical | 1 | 118 | 35.3 | 6.7 | -8.3 |
| panel 2 | n64_hardware | 8 | 1,404 | 38.1 | 6.2 | -4.1 |
| panel 2 | rsp_kernels | 5 | 759 | 35.1 | 5.9 | -8.4 |
| panel 2 | engram_retrieval | 6 | 875 | 39.8 | 5.0 | -7.7 |
| panel 2 | instruction_following | 8 | 971 | 43.8 | 4.7 | -1.6 |
| panel 2 | quant_training | 6 | 996 | 38.0 | 4.6 | -3.8 |
| panel 2 | dma_memory | 7 | 1,130 | 34.5 | 1.9 | -11.0 |
| panel 2 | programming_systems | 7 | 890 | 34.9 | 1.8 | -7.0 |

Panel 2's general_conversation (the one slice that reads like panel 1) has 25.9% 3-gram coverage and +8.0%, the same
sign and size as panel 1. numeric_symbols is the exception: high lead, low coverage (digits and symbols merge for a
different reason, not tested here). A family name is a poor guide: longform_conversations sounds like chat but has
7.3% coverage and -7.2%.

### 7.3 Length control (the low-coverage units are short)

Low-coverage units are short in both panels (panel 1 bin 1: 124 B per unit; panel 2: 155 B), so length could be the
real driver. Cells split each panel by unit length and by the 0.120 coverage cut (native/Mellum, 95% CI):

| unit bytes | coverage | panel 1 | panel 2 |
|---|---|---|---|
| 0 to 150 | below 0.12 | 51 u / 4,106 B: -7.6% [-12.3, -2.7] | 26 u / 3,040 B: -4.8% [-8.7, -0.7] |
| 0 to 150 | 0.12 and above | 148 u / 11,271 B: +10.7% [+7.7, +13.9] | 10 u / 1,214 B: +8.4% [+0.7, +16.6] |
| 150 to 300 | below 0.12 | 13 u / 2,375 B: -5.4% [-9.8, -1.3] | 34 u / 6,243 B: -6.4% [-8.9, -3.5] |
| 150 to 300 | 0.12 and above | 102 u / 20,844 B: +10.3% [+7.7, +13.1] | 5 u / 954 B: -6.7% [-12.3, -0.9] |
| 300 and above | below 0.12 | 5 u / 2,086 B: -9.6% [-15.2, -1.5] | none |
| 300 and above | 0.12 and above | 123 u / 113,131 B: +17.0% [+13.8, +20.3] | none |

At equal length, low coverage is negative and high coverage positive in panel 1 in all three length bands, and panel 2's
low-coverage cells match panel 1's (-4.8 vs -7.6; -6.4 vs -5.4). Length alone does not produce the sign. The one
contradicting cell is panel 2's 5 units at 150 to 300 B with coverage at or above 0.12 (-6.7%): tiny, and noted.

## 8. Mechanism evidence [HOST]

Span profile: share of tokens, and of bytes, whose source span contains whitespace between non-space characters
(i.e. crosses a word boundary). Lightning and Mellum: 0 in every group. native16K:

| text | tokens crossing a word boundary | bytes in such tokens | native/Mellum |
|---|---:|---:|---:|
| native fit corpus | 562,427 of 1,980,595 (28.4%) | 41.7% | +33.14% |
| panel 1 assistant | 6,548 of 32,915 (19.9%) | 33.4% | +13.77% |
| panel 1 user | 4,057 of 22,852 (17.8%) | 29.8% | +5.22% |
| panel 2 pooled | 293 of 2,964 (9.9%) | 16.9% | -4.66% |

Isolated-word diagnostic (each word encoded alone, bucketed by its count in the fit corpus; mean pieces per word
occurrence, native16K / Mellum / Lightning):

| text | native16K | Mellum | Lightning | native vs Mellum by pieces |
|---|---:|---:|---:|---:|
| panel 1 assistant | 1.520 | 1.645 | 1.797 | +8.22% |
| panel 2 pooled | 1.618 | 1.724 | 1.937 | +6.56% |

Panel 2's own words are still cheaper for native16K in isolation (+6.56%; +9.72% if panel 2's bucket mix is
re-weighted to panel 1's). Its only loss is on words unseen in the fit corpus: 7.4% of panel 2 occurrences (2.8% in panel 1),
where native uses 3.21 pieces against Mellum's 2.51 (-21.7%). So the in-context deficit is not word-internal segmentation. It
sits in the cross-word and word-plus-punctuation merges that are present on phrase-heavy text and absent on text with
unfamiliar phrasing. This is a mechanism consistent with the data, not a proof; the isolated-word metric (pieces per
word) is a different quantity from bytes/token.

## 9. Register view of panel 2 (analyst-assigned groups) [HOST counts, ANALYTIC deltas]

The grouping is judgement (by family name), not a measured variable; section 7 shows coverage is the better predictor.

| group | families | units | bytes | share % | native/Mellum | 95% CI | native/Lightning | 95% CI |
|---|---|---:|---:|---:|---:|---|---:|---|
| chat_generic | general_conversation | 7 | 822 | 7.2 | +7.98% | [+2.4, +13.9] | +7.98% | [+1.9, +13.9] |
| tensor64_technical | n64_hardware, dma_memory, rsp_kernels, quant_training, distillation_tokenizers, engram_retrieval, programming_systems | 45 | 7,157 | 62.5 | -7.26% | [-9.6, -4.6] | -6.37% | [-9.1, -3.6] |
| mixed_other | instruction_following, longform_conversations, numeric_symbols, unicode_technical | 23 | 3,472 | 30.3 | -1.44% | [-5.4, +3.5] | -1.55% | [-6.0, +3.5] |

## 10. Caveats

- Observational. Standardisation and binning show that coverage mix reproduces the flip; they do not intervene on the
  text. Word 3-gram coverage also tracks register (boilerplate assistant prose against technical authored text); the data
  cannot separate "native memorised the phrases" from "native fits chat register", and does not need to for the decision:
  both mean "native16K's lead is conditional on text resembling its fit corpus".
- Thin high-coverage cells in panel 2 (10, 4 and 1 units) limit the panel-2-to-panel-1 direction (+3.09%). The
  panel-1-to-panel-2 direction (-4.85%) and the lowest-bin agreement carry the verdict.
- Panel 2 is small (75 rows, 11,451 B), authored, and 21 of 96 rows were rejected by the SCO-637 admission rule
  (`byte_not_in_abi_allowed_set`, i.e. non-ASCII; identical for every candidate), so it may not represent the UTF-8
  deployment text. Those 21 rows are not measured here.
- Fit-corpus exposure of Lightning and Mellum to the dev sources was not checked. Only native16K's fit corpus is used
  for coverage, so the coverage axis measures proximity to native16K and says nothing about the baselines' own
  proximity. The semantic near-duplicate audit between train and dev was not performed.
- Word and 3-gram coverage are lowercased `study.WORD` matches; per-unit coverage is noisy for short units.
- A token-class split (word pieces against punctuation and multiword pieces) was explored in scratch only and is not cited.

## 11. Reproduction and files

Run from the Tensor64 checkout (offline works; the note in SECOND_PANEL_v1.md section 7 that it does not is out of date):

```
uv run --offline --no-project --with numpy --with tokenizers python -B \
  missions/headrank-english-tokenizer-20261103/study-v2/followups/panel_reconcile_v1.py --out <NEW_DIR>
uv run --offline --no-project --with numpy --with tokenizers --with pytest python -B -m pytest -q -p no:cacheprovider \
  missions/headrank-english-tokenizer-20261103/study-v2/followups/test_panel_reconcile_v1.py
```

`--out` must not exist (write-once). Defaults: seed 827, 2,000 resamples. The script reads, never writes, the study
corpus, the three tokenizers and the panel file, and loads `study.py` and `second_panel_v1.py` without modifying them.
Bootstrap streams: 1 panel 1 assistant, 2 panel 2 pooled, 3 panel 1 user, 4 panel 2 references, 5 panel 2 prompts,
6 to 8 panel 2 register groups, 10 to 12 overlap controls, 30 to 37 4-gram bins, 50 to 57 word 3-gram bins, 70 to 81
length cells.

| output | sha256 |
|---|---|
| run05/results.json | fe3158b8034e19cb8a2341a5889bd3ada9847c47782e3631f3730cf260712c52 |
| run05/units.json (ids, bytes, tokens, coverage; no raw text) | d26ca93cd5d55dd1c22cf3dc4af3e609c4b9f93eec7b1b31bab10fad4c4c2ec8 |
| run05/run_meta.json | 65901211ece08349ff6e1959d5d3c645399f459765fe345859b38a9cb6e7f29b |
| run05/SHA256_MANIFEST.json | 8f52ac519a39af8375eef309d4a35f2745b81df4239d5e61cbd6c89fa8371bd2 |
| run05.log | d577d872b7cfa520a6e8936b0eae06f79bb6fefafa3fd27cb10816edd15aceae |
| determinism_check_run05.txt (second full run, same sha) | d042b4353dc969c97be1179fb749abc34ab1d622b2290abfaa3899d0196caf35 |
| pytest_final.log (24 passed) | c3365c0dfbebd85ae300e540a5d5564ac63cc6a3bab3299b3ea8b698a833bb8b |
| panel_reconcile_v1.py | 9ed64aa069458d89caaa921e9dbcfff47eadbe30c76d2f0273052ca334cfefc9 |
| test_panel_reconcile_v1.py | b20b851d8ba49383f65fbdb64a3d623818de05a054e8863421d770f10f60ae76 |

Private directory: `/Volumes/NVM/Tensor64-Private/working/overnight-sco574-qwen/SCO-827/`. `run01` to `run04` are earlier
runs of intermediate script versions (they lack later blocks) and are kept, unmodified, as history; `run05` is the
cited run and was produced by the script whose sha is listed (`run_meta.json` carries the same sha). Scratch
and probes are under `/Volumes/NVM/AI_Agent_Runtime/tmp/sco827/` (about 4 MB, deletable after the 7-day quarantine).

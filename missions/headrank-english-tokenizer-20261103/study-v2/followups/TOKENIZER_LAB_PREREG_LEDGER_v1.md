# Tokenizer Lab v1 — preregistration-vs-outcome ledger (v1)

Built 2026-11-03/04 (SCO-650, lane GLM, tag local-glm). One row per predeclared hypothesis or gate from the four tokenizer-lab preregs (11-02 and 11-03). All numbers are labeled by evidence class: **PHYS** (measured on N64), **SIM** (Tick), **HOST** (CPU measurement on Mac/WRX), **ANALYTIC** (arithmetic). **This lab produced zero PHYS numbers: every measurement is WRX/Mac host CPU or structural analysis; no N64 hardware timing or tokens/s exists anywhere in these artifacts.**

Prereg-SHA cross-check (each prereg file's SHA-256 matches the prereg SHA recorded inside its own outcome aggregate):

| Prereg | Prereg file SHA-256 (as read) | SHA recorded in outcome JSON | Match |
|---|---|---|---|
| Fast pretok | `73723b67c1e7632b7d327e2d91d9b10f6642765237252b18dff03dc26c3c23cf` | `MELLUM_FAST_PRETOKENIZER_AGGREGATE.json` `.predeclared_prereg_sha256` | yes |
| Merge challenger | `ed2c4e6b1619c2cfb31960b0d17b659a86afbe144ad1117521f6a6b51e8f0a66` | `MELLUM_MERGE_CHALLENGER_AGGREGATE.json` `.prereg_SHA256` | yes |
| Native max16 | `2251e5742bee7daa31a0db236eafc8374161618e497bfaa3011aa8b8513209af` | `MELLUM_NATIVE_MAX16_RESEARCH.json` `.preregistration_sha256` | yes |
| Studio | `afca851649ff9c6ec27de5e09cba536feecab11c5f999dcac150c808e3546f2c` | `MELLUM_MAX16_WRX_AGGREGATE.json` `.precommitted_prereg_sha256` | yes |

## Ledger

All `source` paths are relative to `experiments/teacher_transfer_v1/tokenizer_lab_v1/`.

| prereg file | gate id/quote (≤20 words) | predeclared threshold | observed value | source | evidence class | verdict |
|---|---|---|---|---|---|---|
| `STUDIO_PREREG.md` | "no substantive C_s regression >1 pp versus original" | C_s drop ≤ 1.0 pp vs original student | −0.0273 pp (89.21339% vs 89.24070%) | `MELLUM_MAX16_WRX_AGGREGATE.json` `.design_tune_comparison.candidate_minus_reference_C_s_percentage_points` | HOST | PASS |
| `STUDIO_PREREG.md` | "per-source token count inflation <=3%" | inflation ≤ 3% | +0.02925% (577,939 vs 577,770 tokens) | `MELLUM_MAX16_WRX_AGGREGATE.json` `.design_tune_comparison.candidate_token_inflation_fraction` | HOST | PASS |
| `STUDIO_PREREG.md` | "no increase in documents student<teacher" | docs student<teacher not above original's | 15 vs original 16 (of 2,331) | `MELLUM_MAX16_WRX_AGGREGATE.json` `.design_tune_comparison.candidate_fewer_than_teacher_docs` and `.original_fewer_than_teacher_docs` | HOST | PASS |
| `STUDIO_PREREG.md` | "If original maxlen <=16, fail 'no-change experiment'" | fail only if original already ≤16 bytes | original max 48 bytes → condition not triggered | `MELLUM_MAX16_WRX_AGGREGATE.json` `.original_max_token_length` | HOST | PASS |
| `STUDIO_PREREG.md` | "Byte level + 16K / ASCII merge / EOS/PAD + exact Unicode regression tests are hard" | all hard tests pass | `INDEPENDENT_WRX_TOKENIZER_STUDIO_OK`: exact frozen tuning counts, 16,384 IDs, ASCII learned-only merges, raw-byte reconstruction | `RESULTS.md` line 57 | HOST | PASS |
| `STUDIO_PREREG.md` | GPU reserved for "full 98K/131K/262K head posterior projection" (context statement, not a scored gate) | eventual full native-logit capture | no complete 98,304-class native logits captured; GPU2 CUDA blocked 11-02 by two unreviewed Event 153 records; 11-03 GPU1 run captured none | `RESULTS.md` line 61; `GPU2_CE_GPU1_MELLUM_REAL_EXECUTION_20261103.md` line 27 | HOST | NOT-RUN |
| `MELLUM_MERGE_CHALLENGER_PREREG.md` | "C_s >= V2 C_s - 0.5 pp and candidate token count <= V2 count * 1.06" — `frequency_closure` | ΔC_s ≥ −0.5 pp; tokens ≤ +6% | +0.6814 pp; +1.5612% → `structural_gate_pass` true | `MELLUM_MERGE_CHALLENGER_AGGREGATE.json` `.profile_results.frequency_closure.scores.delta_C_s_percentage_points` and `.candidate_token_inflation_vs_base` and `.structural_gate_pass` | HOST | PASS |
| `MELLUM_MERGE_CHALLENGER_PREREG.md` | same gate — `length_closure` | ΔC_s ≥ −0.5 pp; tokens ≤ +6% | +0.0399 pp; +2.2853% → `structural_gate_pass` true | `MELLUM_MERGE_CHALLENGER_AGGREGATE.json` `.profile_results.length_closure.scores.delta_C_s_percentage_points` and `.candidate_token_inflation_vs_base` and `.structural_gate_pass` | HOST | PASS |
| `MELLUM_MERGE_CHALLENGER_PREREG.md` | same gate — `rank_asc` | ΔC_s ≥ −0.5 pp; tokens ≤ +6% | −2.2517 pp (C_s gate fails); +5.0397% → `structural_gate_pass` false | `MELLUM_MERGE_CHALLENGER_AGGREGATE.json` `.profile_results.rank_asc.scores.delta_C_s_percentage_points` and `.candidate_token_inflation_vs_base` and `.structural_gate_pass` | HOST | FAIL |
| `MELLUM_MERGE_CHALLENGER_PREREG.md` | "Select profile maximizing C_s + 0.25 * (reference V2 student token count / candidate count - 1)" | winner = max selection score, tie-break C_s then tokens then order | `frequency_closure` (selection_score 0.895378 vs 0.887220 length, 0.857896 rank) | `MELLUM_MERGE_CHALLENGER_AGGREGATE.json` `.chosen_profile` and `.profile_results.*.scores.selection_score` | ANALYTIC | PASS |
| `MELLUM_MERGE_CHALLENGER_PREREG.md` | "Report boundary C_s, teacher boundary coverage C_t, student/teacher token ratio, total student tokens, ... max raw token length" | all metrics reported | C_s, tokens, ratios, student_fewer_teacher_docs, max raw lengths 48/128/79 reported; **C_t only derivable** (aligned/teacher counts), no explicit `C_t` key | `MELLUM_MERGE_CHALLENGER_AGGREGATE.json` `.profile_results.*.scores` and `.profile_results.*.structural` | HOST | AMBIGUOUS |
| `MELLUM_MERGE_CHALLENGER_PREREG.md` | "report native first-hop zero count eventually but do not select by that unweighted number" | reported, not a selection input | candidate no-first-hop IDs 0 vs baseline 537 | `MELLUM_MERGE_CHALLENGER_FIRSTHOP.json` `.result.candidate.student_no_onehop_ids` and `.result.baseline.student_no_onehop_ids` | HOST | PASS |
| `MELLUM_MERGE_CHALLENGER_PREREG.md` | "Diagnostic differences against existing V2 only, not a new confirmation" | diagnostic-only panels reported | web +0.7170 pp, Wikipedia +0.9619 pp; `source_role` REUSED_EXPLORATORY_NOT_FRESH; selection unchanged after diagnostics | `MELLUM_MERGE_CHALLENGER_DIAGNOSTICS.json` `.results.webdomain_diagnostic.candidate_minus_baseline_C_s_pp` and `.results.wikipedia_diagnostic.candidate_minus_baseline_C_s_pp` and `.candidate_selection_changed_after_diagnostics` | HOST | PASS |
| `MELLUM_NATIVE_MAX16_PREREG.md` | "retain C_s within 0.15 percentage points" vs uncapped frequency alternative | |ΔC_s| ≤ 0.15 pp | −0.0015 pp (0.8992062 vs 0.8992212) | `MELLUM_NATIVE_MAX16_RESEARCH.json` `.design_tune_metrics.capped_minus_uncapped_pp` | HOST | PASS |
| `MELLUM_NATIVE_MAX16_PREREG.md` | "add no more than 1.0% student tokens (per equal raw source bytes)" | ≤ +1.0% tokens | +0.002045% (586,802 vs 586,790 tokens) | `MELLUM_NATIVE_MAX16_RESEARCH.json` `.design_tune_metrics.student_inflation_over_uncapped` | HOST | PASS |
| `MELLUM_NATIVE_MAX16_PREREG.md` | "keep zero native first-hop missing ordinary student IDs" | 0 missing first-hop IDs | 0 without first-hop (16,382 of 16,382 with) | `MELLUM_NATIVE_MAX16_RESEARCH.json` `.firsthop_original_native_full_head.ordinary_student_ids_without_firsthop` | HOST | PASS |
| `MELLUM_NATIVE_MAX16_PREREG.md` | "all source ordinary residues remain explicit (not EOS/PAD)" | residues explicit and raw ASCII | `student_ordinary_raw_ASCII` true; 29 residual classes | `MELLUM_NATIVE_MAX16_RESEARCH.json` `.candidate_structural.student_ordinary_raw_ASCII` and `.firsthop_original_native_full_head.native_residual_class_count` | HOST | PASS |
| `MELLUM_NATIVE_MAX16_PREREG.md` | "max student raw ordinary token length <=16" | ≤ 16 bytes | 16 (831 source merges >16 filtered) | `MELLUM_NATIVE_MAX16_RESEARCH.json` `.candidate_structural.max_raw_token_length` and `.source_native_merge_length_filter.source_merge_longer_than_16` | HOST | PASS |
| `MELLUM_NATIVE_MAX16_PREREG.md` | "Report student-shorter-than-teacher document count and max byte length" | both reported | 0 docs; 16 bytes | `MELLUM_NATIVE_MAX16_RESEARCH.json` `.design_tune_metrics.capped_fewer_than_teacher_docs` and `.candidate_structural.max_raw_token_length` | HOST | PASS |
| `MELLUM_FAST_PRETOK_PREREG.md` | "byte-boundary C_s within minus 0.25 percentage points of original hybrid" | ΔC_s ≥ −0.25 pp | −0.05443 pp (0.8986619 vs 0.8992062) | `MELLUM_FAST_PRETOKENIZER_AGGREGATE.json` `.fast_minus_native_boundary_alignment_pp` | HOST | PASS |
| `MELLUM_FAST_PRETOK_PREREG.md` | "new student token count no greater than +1.0% over hybrid" | ≤ +1.0% tokens | +0.022836% (586,936 vs 586,802 tokens) | `MELLUM_FAST_PRETOKENIZER_AGGREGATE.json` `.fast_vs_native_extra_student_tokens_pct` | HOST | PASS |
| `MELLUM_FAST_PRETOK_PREREG.md` | "report student-fewer-than-teacher doc counts" | reported | fast 0, native 0 (of 2,331) | `MELLUM_FAST_PRETOKENIZER_AGGREGATE.json` `.source_groupblocked_design_tune.fast_shorter_teacher_docs` and `.native_shorter_teacher_docs` | HOST | PASS |
| `MELLUM_FAST_PRETOK_PREREG.md` | "Require EOS/PAD, ASCII learned merges, ByteLevel Unicode roundtrip, and independent proof of identical underlying ID/merge bytes" | all pass | vocab ID→byte mapping unchanged, merge graph unchanged, EOS/PAD kept; verifier passed all 2,331 rows and Unicode roundtrip | `MELLUM_FAST_PRETOKENIZER_AGGREGATE.json` `.student_vocab_ID_byte_mapping_unchanged` and `.source_native_merge_graph_unchanged`; `RESULTS.md` line 9 | HOST | PASS |
| `MELLUM_FAST_PRETOK_PREREG.md` | "Positive host-speed signal requires median raw MiB/s >=1.20x original" | ≥ 1.20× paired median | 1.8247× (no_regex 2.2223 vs native 1.2179 MiB/s) | `MELLUM_FAST_PRETOKENIZER_AGGREGATE.json` `.fast_over_native_host_speed_ratio` and `.host_cpu_profile` | HOST | PASS |

## NOT-RUN and AMBIGUOUS rows

1. **NOT-RUN — `STUDIO_PREREG.md` GPU head-posterior projection (context statement).** Missing artifact: a complete 98,304-class native-logit capture from the post-trained teacher. On 11-02 the GPU2 RTX3090 CUDA test was refused before CUDA init by two unreviewed nvlddmkm Event 153 level-2 records (record IDs 1310305, 1307116); the CPU mass-reference fallback ran but is synthetic. On 11-03 GPU1 ran a real Q8 one-shot generation, but "No source complete native 98,304-class logits were captured" and "fully per-tensor 24 GiB residency acceptance remains an inference, NOT proved" (`GPU2_CE_GPU1_MELLUM_REAL_EXECUTION_20261103.md` lines 27, 42). Exact prerequisite: admitted GPU step capturing full native probabilities (not top-K) over a bounded teacher prefix, plus residency proof of all 28 blocks, experts and output head.
2. **AMBIGUOUS — `MELLUM_MERGE_CHALLENGER_PREREG.md` teacher boundary coverage C_t.** The prereg required reporting C_t, but `MELLUM_MERGE_CHALLENGER_AGGREGATE.json` contains no explicit `C_t` key; it is only derivable as aligned/teacher counts (e.g. frequency_closure 527,654 / 527,926 ≈ 0.99948). Missing artifact: an explicit `C_t` field (or a stated derivation) in the aggregate. Non-blocking: every scored gate has explicit keys.
3. **Measurement-provenance note (not a verdict ambiguity) — `MELLUM_FAST_PRETOK_PREREG.md` speed baseline.** The prereg's context cites medians 1.654 MiB/s (hybrid) vs 2.908 MiB/s (no-regex); the paired ablation in the aggregate measured native median 1.2179 MiB/s vs no_regex 2.2223 MiB/s, and the separate four-way profile (`RESULTS.md` line 13) reports 1.654/1.667 MiB/s. The ≥1.20× gate passes under every one of these baselines (even 2.908/1.654 ≈ 1.758×), so the PASS verdict is robust, but the exact native baseline used for the paired ratio (1.2179 MiB/s) differs from the prereg's cited context number.

## Acceptance-check note

`rg -o '[A-Z_]+PREREG\.md'` cannot fully match `MELLUM_NATIVE_MAX16_PREREG.md` because the digits `16` are outside `[A-Z_]`; that file's rows match as bare `_PREREG.md` (same lines: ledger rows 33–38 and footer line 60). All four prereg files do appear in the table; the prereg filename itself is untouched (dirty file owned by another agent).

## Verdict summary

- **PASS:** 21 rows. **FAIL:** 1 row (`rank_asc` C_s gate — preserved as negative research per prereg). **NOT-RUN:** 1 row (GPU head-posterior projection). **AMBIGUOUS:** 1 row (C_t explicit reporting). No row is labeled PHYS.

## Input file SHA-256 (`shasum -a 256`, as read 2026-11-03/04)

```
73723b67c1e7632b7d327e2d91d9b10f6642765237252b18dff03dc26c3c23cf  MELLUM_FAST_PRETOK_PREREG.md
ed2c4e6b1619c2cfb31960b0d17b659a86afbe144ad1117521f6a6b51e8f0a66  MELLUM_MERGE_CHALLENGER_PREREG.md
2251e5742bee7daa31a0db236eafc8374161618e497bfaa3011aa8b8513209af  MELLUM_NATIVE_MAX16_PREREG.md
afca851649ff9c6ec27de5e09cba536feecab11c5f999dcac150c808e3546f2c  STUDIO_PREREG.md
1546d3209a8959f121445247788e931a39caba673f4365fe85da034412fe6289  RESULTS.md
35114af65127ad42fe72610da01d0f7c5279f4f8d6686a2fe77cdb6451882cb9  MELLUM_FAST_PRETOKENIZER_AGGREGATE.json
7ba84b7b512f333414d2fa95978a5cdbb707680f0f9d3054af1487fb6fcca613  MELLUM_MERGE_CHALLENGER_AGGREGATE.json
6d9f9f2cb38fe5efbb1fac95e3b8ed240cf2f7afb0f398f18868b8d079dccf1f  MELLUM_MERGE_CHALLENGER_DIAGNOSTICS.json
565ca0a227f330555e70a09bc6e1e7c14a64c1dafaedda24a93a7947f21ad931  MELLUM_MERGE_CHALLENGER_FIRSTHOP.json
e68011ead566aca77640e3a5ea10615b7a73175dd988bc3d10323cbfb02c6c2d  MELLUM_MAX16_WRX_AGGREGATE.json
719c2d33d1096211b9a7ab5de593dccbf576974e3ece933676dc4697f0356f5c  MELLUM_NATIVE_MAX16_RESEARCH.json
654609ccf514797c72010b821cac8deb7936df82c2d4ce56fda38ee16f7741d5  GEOMETRY_AGGREGATE.json
27ab70fe5a91536882c0aeb6a5f4393756c319ccb970f06a2dd7734db93bf35a  INDEPENDENT_AUDIT.json
064fde43100395f308f1a23be31ec1b590b81026c0680f451e29a59a5d0ebcb5  GPU2_CE_GPU1_MELLUM_REAL_EXECUTION_20261103.md
```

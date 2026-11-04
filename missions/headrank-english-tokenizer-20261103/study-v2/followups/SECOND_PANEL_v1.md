# SECOND_PANEL_v1 — SCO-637 second identical-bytes panel re-measurement

- Scope: SCO-637 (issue fca447c3-a642-49d6-9ff5-1995664df6f5), Paperclip run handle 8351375e9686f7fc54a86bb0afdb4227.
- Date: 2026-11-04 (HOST run).
- Evidence label: **HOST** (CPU-only, Mac Pro). No GPU, no lease, no SC64, no paid API, no training, no lockbox role.
- Panel labels: **AUTHORED** (assistant-authored, not fact-reviewed) · **eval-only diagnostic** (not training, not lockbox) · **small: 96 rows; 75 included after ABI admission**.

## 1. Inputs (source-pinned by SHA-256)

| Input | Path | SHA-256 |
|---|---|---|
| Panel (READ-ONLY) | `experiments/teacher_transfer_v1/tokenizer_lab_v1/TENSOR64_UTF8_CURRICULUM_V1.jsonl` | `a50eb914130170bc910bc90f6db9eae6def50449d37c1086bfd7557b08b595d3` |
| ABI (single source of truth for allowed bytes + reserved spellings) | `missions/.../study-v2/tokenizer/candidate_abi_v1.json` | `3ac45821afe671c4e5be15ce0ae337e8335724cc543ab6b4c7f786308dfd8750` |
| english_ascii_8192_uncapped | run01 `english_ascii_8192_uncapped.tokenizer.json` | `60745bf5d47253f3e977f7cff69ab96e4e21967f049dd1d2e904f76f9820e013` |
| english_ascii_12288_uncapped | run01 `english_ascii_12288_uncapped.tokenizer.json` | `76b5734f70f971e3cca847578f7c6850942bdca7b630bb30bc20633e15a889aa` |
| english_ascii_16384_uncapped | run01 `english_ascii_16384_uncapped.tokenizer.json` | `dd5f27c2d4c0cc8bd44082f29f1658b554c0e505a8e32c444cfb5aef52ed0552` |
| english_ascii_16384_cap48 | run01 `english_ascii_16384_cap48.tokenizer.json` | `b0f043b77618893a7e6975416a5ba00ea8f07aeffd9c164cbb97e506aa461a07` |
| english_ascii_24576_uncapped | run01 `english_ascii_24576_uncapped.tokenizer.json` | `3cbb782985d2f6e7401c5daebc57f12aa0bd2c9ecdbb8a2d28f89b5d4aa4fc5e` |
| english_ascii_32768_uncapped | run01 `english_ascii_32768_uncapped.tokenizer.json` | `935c488bb214891fd201adcfadc41391bd7aee55e56f78764b29c1155e364057` |
| teacher_subset_16384 (Lightning) | run01 `teacher_subset_16384.tokenizer.json` | `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98` |
| Mellum2_OPTIMIZED_ASCII16K | distillation `.../Mellum2_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json` | `cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582` |

Duplicate check: the 9th file `run01/english_ascii_16384_uncapped.replay.tokenizer.json` is byte-identical to `english_ascii_16384_uncapped` (SHA-256 `dd5f27c2…ed0552`). It is reported as a duplicate and not measured as a separate candidate; **8 unique candidates measured**.

Per-row `text_sha256` over `rendered_text` was re-checked for all 96 rows and matched. `prompt` and `illustrative_reference` were encoded **separately** per row; `rendered_text` was not used.

## 2. Admission (candidate-independent, fail-closed)

Policy: a row is rejected if either part contains a byte outside the ABI allowed set or a reserved `<|t64_NAME|>` spelling; identical exclusion for all candidates; **no normalization, no transliteration, no replacement**.

- Rows total: **96** · included: **75** · rejected: **21** (all reason `byte_not_in_abi_allowed_set`, i.e. non-ASCII; zero reserved-spelling hits).
- Included totals: prompt **717 words / 4,333 bytes** · reference **1,129 words / 7,118 bytes** · pooled **1,846 words / 11,451 bytes**.
- Included rows by family: instruction_following 8, longform_conversations 8, n64_hardware 8, general_conversation 7, dma_memory 7, programming_systems 7, distillation_tokenizers 6, engram_retrieval 6, numeric_symbols 6, quant_training 6, rsp_kernels 5, unicode_technical 1.

Rejected rows (21), by offending character:

| Row | Family | Part(s) | Offending chars |
|---|---|---|---|
| dma_memory-01 | dma_memory | prompt | → (U+2192) |
| rsp_kernels-01 | rsp_kernels | prompt | × (U+00D7) |
| rsp_kernels-03 | rsp_kernels | prompt | “ ” (U+201C/D) |
| rsp_kernels-05 | rsp_kernels | prompt | “ ” (U+201C/D) |
| distillation_tokenizers-03 | distillation_tokenizers | prompt | ñ (U+00F1), ✓ (U+2713) |
| distillation_tokenizers-05 | distillation_tokenizers | prompt | ≠ (U+2260) |
| quant_training-01 | quant_training | prompt | → (U+2192) |
| quant_training-04 | quant_training | prompt | ’ (U+2019) |
| engram_retrieval-02 | engram_retrieval | prompt | “ ” (U+201C/D) |
| engram_retrieval-07 | engram_retrieval | prompt | ’ (U+2019) |
| programming_systems-05 | programming_systems | prompt | ✓ (U+2713) |
| numeric_symbols-05 | numeric_symbols | prompt | Δ (U+0394), − (U+2212) |
| numeric_symbols-06 | numeric_symbols | prompt | ≥ (U+2265) |
| unicode_technical-02 | unicode_technical | prompt | ï é (×4) |
| unicode_technical-03 | unicode_technical | prompt+reference | “ ” — |
| unicode_technical-04 | unicode_technical | prompt | α β λ μ Δ |
| unicode_technical-05 | unicode_technical | prompt | µ (U+00B5) |
| unicode_technical-06 | unicode_technical | prompt+reference | π ≈ ² (×2) |
| unicode_technical-07 | unicode_technical | prompt | 日本語 한국어 中文 (CJK) |
| unicode_technical-08 | unicode_technical | prompt+reference | 🎮 (U+1F3AE), “ ” |
| general_conversation-04 | general_conversation | prompt | ’ (U+2019) |

## 3. Per-candidate results (75 rows, 11,451 bytes)

Overall, by part (bytes/token; higher = more compression):

| Candidate | Vocab | Prompt b/tok | Reference b/tok | Pooled b/tok | Tokens/word (pooled) | p95 pieces/word (pooled) | Tokens (pooled) |
|---|---:|---:|---:|---:|---:|---:|---:|
| english_ascii_32768_uncapped | 32,768 | 3.931942 | 4.391117 | 4.205288 | 1.4751 | 3.0 | 2,723 |
| Mellum2_OPTIMIZED_ASCII16K | 16,384 | 3.790901 | 4.229352 | 4.052017 | 1.5309 | 3.0 | 2,826 |
| english_ascii_24576_uncapped | 24,576 | 3.745030 | 4.224332 | 4.029205 | 1.5395 | 3.0 | 2,842 |
| teacher_subset_16384 (Lightning) | 16,384 | 3.810906 | 4.174780 | 4.029205 | 1.5395 | 4.0 | 2,842 |
| english_ascii_16384_cap48 | 16,384 | 3.586921 | 4.053531 | 3.863360 | 1.6056 | 3.0 | 2,964 |
| english_ascii_16384_uncapped | 16,384 | 3.586921 | 4.053531 | 3.863360 | 1.6056 | 3.0 | 2,964 |
| english_ascii_12288_uncapped | 12,288 | 3.401099 | 3.902412 | 3.696256 | 1.6782 | 3.0 | 3,098 |
| english_ascii_8192_uncapped | 8,192 | 3.207254 | 3.618709 | 3.451175 | 1.7974 | 3.0 | 3,318 |

Note: `english_ascii_16384_cap48` and `english_ascii_16384_uncapped` produce **identical** token counts and per-family values on this panel (the 48-byte cap changed nothing for these 11,451 bytes; on the first panel they differed at the 4th decimal).

Word stats by part (pooled tokens/word; p95 isolated pieces/word):

| Candidate | Prompt t/w | Ref t/w | Prompt p95 | Ref p95 |
|---|---:|---:|---:|---:|
| english_ascii_8192_uncapped | 1.8842 | 1.7422 | 4.0 | 3.0 |
| english_ascii_12288_uncapped | 1.7768 | 1.6156 | 3.2 | 3.0 |
| english_ascii_16384_cap48 | 1.6848 | 1.5554 | 3.0 | 3.0 |
| english_ascii_16384_uncapped | 1.6848 | 1.5554 | 3.0 | 3.0 |
| english_ascii_24576_uncapped | 1.6137 | 1.4925 | 3.0 | 3.0 |
| english_ascii_32768_uncapped | 1.5370 | 1.4358 | 3.0 | 3.0 |
| Mellum2_OPTIMIZED_ASCII16K | 1.5941 | 1.4907 | 3.0 | 3.0 |
| teacher_subset_16384 (Lightning) | 1.5858 | 1.5102 | 4.0 | 4.0 |

(Word counts are panel-fixed: 717 prompt words, 1,129 reference words, 1,846 pooled.)

Bytes/token by family (prompt / reference):

| Family | 8K | 12K | 16K | cap48 | 24K | 32K | Lightning | Mellum |
|---|---|---|---|---|---|---|---|---|
| distillation_tokenizers | 3.0315 / 3.5024 | 3.1818 / 3.7789 | 3.3772 / 3.9235 | 3.3772 / 3.9235 | 3.4375 / 4.1264 | 3.5648 / 4.3780 | 3.9286 / 4.2235 | 3.7379 / 4.3515 |
| dma_memory | 3.1496 / 3.8220 | 3.3058 / 4.1011 | 3.4483 / 4.1714 | 3.4483 / 4.1714 | 3.6697 / 4.4785 | 3.8835 / 4.5912 | 4.1667 / 4.5912 | 3.9604 / 4.6203 |
| engram_retrieval | 3.2364 / 3.9023 | 3.4563 / 4.1520 | 3.6327 / 4.2195 | 3.6327 / 4.2195 | 3.8696 / 4.4741 | 4.0455 / 4.5526 | 3.7872 / 4.3613 | 3.9556 / 4.5526 |
| general_conversation | 4.4359 / 4.4486 | 4.6757 / 4.6667 | 5.0882 / 5.0105 | 5.0882 / 5.0105 | 5.2424 / 5.1739 | 5.4921 / 5.4091 | 4.6757 / 4.6667 | 4.6133 / 4.7129 |
| instruction_following | 3.2628 / 3.4702 | 3.5197 / 3.7163 | 3.8205 / 3.9104 | 3.8205 / 3.9104 | 3.8205 / 4.0308 | 3.9211 / 4.1587 | 3.7563 / 4.0620 | 3.8205 / 4.0308 |
| longform_conversations | 3.3571 / 3.9233 | 3.5941 / 4.2491 | 3.7030 / 4.4173 | 3.7030 / 4.4173 | 3.8917 / 4.5821 | 4.1849 / 4.7969 | 3.9675 / 4.7597 | 3.9935 / 4.7597 |
| n64_hardware | 3.0872 / 3.3007 | 3.3094 / 3.6031 | 3.4586 / 3.6589 | 3.4586 / 3.6589 | 3.5938 / 3.7312 | 3.7097 / 3.8848 | 3.4586 / 3.7760 | 3.5659 / 3.8374 |
| numeric_symbols | 2.7453 / 2.9080 | 2.8252 / 3.0854 | 3.0312 / 3.3733 | 3.0312 / 3.3733 | 3.3068 / 3.5139 | 3.4643 / 3.6667 | 2.9394 / 2.6915 | 2.8252 / 2.6915 |
| programming_systems | 2.8182 / 2.9101 | 2.9760 / 3.1779 | 3.1795 / 3.3205 | 3.1795 / 3.3205 | 3.2348 / 3.4533 | 3.4444 / 3.5724 | 3.4766 / 3.3636 | 3.4444 / 3.5479 |
| quant_training | 3.3700 / 3.9226 | 3.4742 / 4.3072 | 3.6630 / 4.5448 | 3.6630 / 4.5448 | 3.8736 / 4.7410 | 4.2125 / 4.9549 | 4.2658 / 4.7071 | 4.0119 / 4.5764 |
| rsp_kernels | 3.2169 / 3.8140 | 3.5132 / 4.0661 | 3.6081 / 4.2414 | 3.6081 / 4.2414 | 3.9265 / 4.4727 | 4.0455 / 4.6415 | 3.9851 / 4.3540 | 4.1719 / 4.4727 |
| unicode_technical | 3.0500 / 3.0000 | 3.3889 / 3.1667 | 3.3889 / 3.1667 | 3.3889 / 3.1667 | 3.3889 / 3.1667 | 3.3889 / 3.1667 | 3.5882 / 3.3529 | 3.8125 / 3.3529 |

Full per-candidate detail (per-row token lists, per-family byte/token, word stats, roundtrip counts) is in the per-candidate `*.result.json` files and `results.json` (manifest in §6).

## 4. Roundtrip and identity

- **Exact roundtrip**: `decode(encode(x)) == x` for every included row × part × candidate. **0 failures** across 8 candidates × 75 rows × 2 parts (1,200 checks). Native candidates encoded with `add_special_tokens=False`, decoded with `skip_special_tokens=False`; all 9 `<|t64_…|>` special tokens are present in every vocab but none appear in admitted text.
- **Identity**: all 8 candidates encoded the same admitted bytes; per-candidate included row sets are identical (75 rows); pooled bytes per candidate = 11,451; `identity_violations` is empty.
- **Rejection identity**: the 21 rejected rows are excluded identically for all candidates (policy in §2); rejection reasons are listed above, all `byte_not_in_abi_allowed_set`.

## 5. Does DECISION.md §5 hold on this panel?

First-panel claim (§5, assistant bytes/token): **native16K 4.674161 > Lightning 4.183094 > Mellum 4.108473** ("Native 16K gives 11.74% more than Lightning and 13.77% more than Mellum").

On this panel the reference part is the assistant analogue. Observed order:

| Part | Observed order | native16K | Lightning | Mellum | Mellum Δ vs native16K | Lightning Δ vs native16K |
|---|---|---:|---:|---:|---:|---:|
| Reference (assistant analogue) | **Mellum > Lightning > native16K** | 4.053531 | 4.174780 | 4.229352 | **+4.34%** | **+2.99%** |
| Pooled | **Mellum > Lightning > native16K** | 3.863360 | 4.029205 | 4.052017 | **+4.88%** | **+4.29%** |
| Prompt | **Lightning > Mellum > native16K** | 3.586921 | 3.810906 | 3.790901 | +5.69% | +6.24% |

**Verdict: the §5 ranking does NOT hold on this panel** (`section5_order_holds: false` in all three parts). The order is inverted at the top: native16K, which beat both baselines by ~12–14% on the first panel, is now the **weakest of the three** on the reference/part-analogue metric, with Mellum first (+4.34%) and Lightning second (+2.99%). The direction (larger native vocab → higher b/tok) is preserved among the six native candidates (8K 3.619 < 12K 3.902 < 16K 4.054 < 24K 4.224 < 32K 4.391), but the gap between native16K and the two 16K baselines flipped sign.

Caveats: this is a small (75 included rows, 11,451 bytes), authored, eval-only panel with no semantic near-duplicate clearance; family mix here (heavy N64/hardware, numeric_symbols down-weighted by rejections) differs from the first panel's source strata. The reversal is a real divergence between the two panels, not an averaging artifact — it changes which 16K candidate leads by ~3–5%, which is inside the range where corpus composition decides the ranking.

## 6. Acceptance check (against SCO-637 criteria)

1. **Same bytes for every candidate** — PASS. 75 included rows, 4,333 prompt + 7,118 reference = 11,451 pooled bytes, identical for all 8 candidates; 21 rows rejected with reasons listed per row/part/char (§2), exclusion candidate-independent, no normalization.
2. **Per-candidate table** — PASS. §3 gives prompt/reference bytes/token separately, by family, plus tokens/word and p95 pieces/word per part.
3. **Roundtrip** — PASS. decode(encode(x)) == x for every included row × candidate (1,200/1,200; 0 failures).
4. **§5 statement with delta + panel labels** — PASS. §5 above: ranking does not hold; deltas given; panel labelled AUTHORED / eval-only / small (96 rows, 75 included).

## 7. Runtime deviation (forced)

`uv run --offline --no-project --with tokenizers` fails on this host ("tokenizers was not found in the cache"; only index metadata, no wheel in the uv archive cache). Per the no-install constraint, the run used the repo's existing virtualenv instead: `/Volumes/NVM/AI_Coding_Projects/Tensor64/.venv/bin/python` (Python 3.14.8, tokenizers 0.23.2, numpy 2.5.4, pytest 9.1.1). Nothing was installed or fetched.

## 8. Deliverables and outputs

- Script: `missions/headrank-english-tokenizer-20261103/study-v2/followups/second_panel_v1.py`
- Test: `missions/headrank-english-tokenizer-20261103/study-v2/followups/test_second_panel_v1.py` — 6/6 passed (`pytest -q`, 0.05 s).
- Private outputs (write-once, never overwritten): `/Volumes/NVM/Tensor64-Private/working/overnight-sco627/fca447c3-a642-49d6-9ff5-1995664df6f5/second_panel_v1_run01/`

| File | Bytes | SHA-256 |
|---|---:|---|
| input_manifest.json | 4,548 | `7998da25f4254f6e5f7c76488ee0685c32cd6df0856a51c3b2b428d26387ff08` |
| panel_admission.json | 11,943 | `54b409a6e78a26b2f68b85a767076a1942cea1cba85415763ef5ebb1bbd5246c` |
| english_ascii_8192_uncapped.result.json | 4,565 | `8030d6f32cc5f21889bab587036260dad392296bfd9bfcacec76fc321703888b` |
| english_ascii_12288_uncapped.result.json | 4,595 | `4f1e55091d7c82f3e0447a05e654afc01664b166cff7552e0ae25d41d9a1c6ee` |
| english_ascii_16384_uncapped.result.json | 4,588 | `df2d69a711f3a29c4538704aaf431c154f09f563295db9b39315348be20f8d4a` |
| english_ascii_16384_cap48.result.json | 4,582 | `03f218062814de3c8e444348caea762040ab47ceb49ec15061742e67d7517344` |
| english_ascii_24576_uncapped.result.json | 4,573 | `f83b2583c5452d1bbed3e19a1ecaa83bd3455d91a2bcbe0603be3f27f8e5e2f6` |
| english_ascii_32768_uncapped.result.json | 4,580 | `e68e2ad57333a28fd508de029b8d32d79f29350156f6e9792f49c87c54509e23` |
| teacher_subset_16384.result.json | 4,570 | `4476111d1d900ce5fb0ffb5c0a5c9cf755c3db6b781c38035fba9ef125594cbe` |
| Mellum2_OPTIMIZED_ASCII16K.result.json | 4,637 | `8c625c9ea0f562c79d5da879d3aa242688a797abc287d936be90c4e3c917fbf8` |
| section5_ranking.json | 2,295 | `93da439f0e9288a3336a8b94414f5750bd4901272f35261ad23935c943266119` |
| results.json | 42,836 | `95ee81884ab5dc9f32633687dbb74e64137ab26c705419a852181f638ef0c3e0` |
| SHA256_MANIFEST.json | 1,739 | `be1f69b2def70bb0dfd64c9035844add95db461569b08f7f4c1547e5902e6699` |

## 9. Next step

No GPU step is needed or launched. If the §5 reversal is to be settled rather than noted, the discriminating next measurement (HOST, no GPU) would be a third panel with near-duplicate-cleared, source-balanced rows matched to the first panel's strata, so the native16K-vs-baseline gap is measured on like-for-like composition; until then the two panels stand as a composition-dependent disagreement.

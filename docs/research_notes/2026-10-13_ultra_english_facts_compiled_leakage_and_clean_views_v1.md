# Ultra English/Facts: compiled-token heldout contamination closure and matched clean views

**Date:** October 13, 2026. **Scope:** exact heldout leakage audit, *actual new SFT v5 construction*, reproducible exclusion-view implementation, Windows CPU validation and native CUDA resource admission. **No CUDA training launched**; production inference, agents, checkpoints, tape and N64 left intact.

## Why the earlier source-level disjointness check was insufficient

The previous SFT v3/v4 checks compared **first user prompts** in source JSONL against separately pinned test questions. This omitted test questions that occurred **later within a multi-turn dialogue**, or inside other material. All 48 frozen English/facts evaluation items remain unmodified, SHA-256 `d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5`.

A new reproducible Windows CPU tool, `experiments/t64_quality/audit_compiled_english_facts_eval_leakage_v1.py`, now scans **full compiled uint16 token streams**, with six explicit BPE encodings per frozen test question (**288 token patterns total**). It uses a pinned original 8192-token tokenizer SHA `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`; maps every hit back to source SHA and continuous document spans; and rejects cross-document matches. Every source binary and span index is SHA-checked against its original manifest before searching. Results are *exact-subsequence only*: no near-duplicate, paraphrase or semantic-leakage certificate is implied.

## Actual scan findings

| Frozen corpus | Verified train token positions searched | Verified validation positions | Raw exact token-pattern hits | Unique affected documents |
|---|---:|---:|---:|---:|
| SFT v4 | 270,420,253 | 8,398,370 | 6, train only | **2 train** |
| SFT v5 after reconstruction | 270,419,449 | 8,398,370 | **0** | **0** |
| Conservative English/facts v1 | 1,107,445,087 | 33,595,267 | 9 | **8 train + 1 validation** |
| Refined English/facts v2 | 1,220,229,201 | 36,429,350 | 9 | **8 train + 1 validation** |

SFT v4's six token-pattern hits are **one bare-question occurrence and five overlapping turn-framing variants** of `EF128-002`: “What is the difference between weather and climate?” These map to exactly **two separate conversation SHA IDs**, not six different conversations. `EF128-002` was missed by first-user-prompt screening because its occurrence was not a first-user match.

Both code-free pretraining arms contain the **exact same nine source-document SHA IDs**, with identical family/split assignments: five general-training documents, three reasoning-training documents, and one reasoning-validation document. The original locked questions are `EF128-002` (weather/climate), `EF128-003` (leap years), and `EF128-045` (smallest prime). Their presence in reference/education data is unsurprising but disqualifies unfiltered versions as strictly heldout for these questions.

Private, immutable and SHA-pinned scan receipts:

| Audit | Receipt location under `T:\z-scratch\t64q1\evals` | SHA-256 |
|---|---|---|
| SFT v4 | `english_facts_compiled_SFT_v4_48prompt_subsequence_20261013_v1.json` | `8d3fe311a5a37f17b6c6d623a1b0a17516bc46004d35915ee99c759cb5c43a2e` |
| SFT v5 | `english_facts_compiled_SFT_v5_48prompt_subsequence_20261013_v1.json` | `f32150723c65e97b3fc7a5ad3c304c0a515f51b6633a57bd3adc7868cbdc5ce5` |
| Conservative pretrain | `english_facts_compiled_conservative_v1_48prompt_subsequence_20261013_v1.json` | `f1a36bcaa63d869a2d936faaa28469f8c6398afbf5ce2a9b6175b4c48ce5c136` |
| Refined pretrain | `english_facts_compiled_refined_v2_48prompt_subsequence_20261013_v1.json` | `d5e698b142c8781af00578ce1c7320f87370ba0fdb05427929c01324ed2c7063` |

## SFT v5 delivered and reverified

The create-only script `remove_compiled_eval_subsequence_sft_v5.py` verified all SFT v4 binary/index hashes and the six-hit audit SHA before copying only permitted **whole documents** to the new T: output. No original source data was modified.

**Preferred exact-screened SFT:** `T:\z-scratch\t64q1\data_sft_english_ef128_disjoint_v5`.

- Removed **2 training conversations**, **804 token positions**, **695 assistant-supervised positions**.
- Train: **252,886 dialogues, 270,419,449 positions, 236,750,268 assistant targets**.
- Validation: **7,797 dialogues, 8,398,370 positions, 7,368,681 assistant targets**, unchanged.
- New manifest SHA **`807cd323a739988ed76ee2438bdf66eea0207b0a84166723bb2bb37f0b92ab70`**. **6/6 new compiled file SHAs** independently verified on WRX80 after construction.
- Independent reread of all **288 patterns over both SFT v5 splits** found **zero exact matches**, including in later dialogue turns.
- Native Windows isolated NumPy1.26/PyTorch2.3 CPU `DocumentMaskedSamplerV2` test passed an actual **8×128** masked dialogue batch (**873 assistant targets, 151 ignored positions**).
- v3/v4 remain immutable, but neither is the preferred SFT for the full EF128 benchmark. The original external SmolTalk test prompt-quarantine and programming-content exclusions remain inherited. No claim of paraphrase or semantic dedup completeness.

## Pretraining without duplicating ~7.5 GiB of compiled data

Making a second physical copy of both large pretrain corpora would waste limited E:/T: disk and threaten checkpoint reserves. The `locked_eval_exclusion_sampler_v1.py` therefore implements an opt-in, **fail-closed, document-disjoint virtual clean view**, built from the same immutable original binaries.

The wrapper:
1. Rehashes a specific complete 48-question audit, checks its original compiled-manifest/fixture/tokenizer pins and all four family/split scans.
2. Builds the existing document-aware sampler unchanged.
3. Removes **whole source-document spans** identified by the SHA-pinned audit from `sampler.docs` and recomputes all eligible-start cumulative arrays **before any training or validation batch is drawn**.
4. Checks every requested banned SHA was found exactly once in the matching family/split. Missing hashes, changed receipts, mismatched arm exclusion sets or an empty remaining family fail closed.

**Independent Windows CPU verification on both arms** used `verify_english_facts_clean_views_v1.py` with real 8×128 batches for train and validation. Both removed **17,640 eligible train-window starts** (11,036 general + 6,604 reasoning) plus **1,455 validation-window starts** (reasoning). This excludes the eight train and one validation documents, respectively. Refined training probe: **1,008 supervised / 16 ignored targets**; refined validation **876 / 148**. Conservative training probe **1,024 / 0**; conservative validation **999 / 25**. All probes passed without rewriting any corpus bytes.

Private receipts:
- `T:\z-scratch\t64q1\evals\english_facts_refined_v2_virtual_clean_sampling_20261013_v1.json`
- `T:\z-scratch\t64q1\evals\english_facts_conservative_v1_virtual_clean_sampling_20261013_v1.json`

**CRITICAL:** Original pretraining `.bin` files **still physically contain** these nine locked questions. These data are only EF128-exact-clean **when read through the new exclusion-aware sampling view**. Never label the raw v1/v2 binaries fully EF128-clean, and do not use generic `DocumentMaskedSamplerV2` directly to train a matched EF128 study.

## Training admission and infrastructure

`matched_english_facts_cuda_v3.json` and `train_english_facts_matched_v1.py` now **mandate both arm-specific locked-audit SHA receipts** and verify that the banned family/split document sets are identical between refined and conservative corpora. The nine-document policy, frozen tokenizer, geometry, optimizer, stage and implementation code hashes are captured in the immutable resume contract. The wrapper is used for **both training and heldout family validation**. No changes to old checkpoints or existing agent trainer jobs.

Native Windows launch was executed with the new `--audit-root T:\z-scratch\t64q1\evals` parameter. It passed input-data checks and correctly **rejected** CUDA admission: RTX4090 WDDM **20,644 MiB used, 3,499 MiB free** versus **16,384 MiB free** required. **No new training checkpoint directory was created**; no GPU service stopped. E: remained near **41.42 GiB free** (protected 40 GiB); T: near **15.54 GiB** after preserving v5.

The current Windows Git checkout was fast-forwarded to canonical main for new code, and independent CPU tests passed. The code-free/nopersona matched comparison remains **not trained**, and no gained intelligence is claimed.

## Risks, next increments and owner rules

- Existing historical SFT launcher `run_clean_english_sft_cuda_v11.py` still explicitly pins **v4**. It must **not** be treated as a clean EF128 SFT launcher; build a new create-only v5-pinned successor with the independent audit SHA and updated v5 counts before scheduling SFT.
- Independently inspect new architecture/MoE trainers to ensure they cannot bypass the exact-test exclusions when using the original pretraining binaries.
- Recheck native CUDA resource ownership and the competing trainer queue on every launch, without stopping or altering inference. If safely admitted, sequentially run the **conservative/refined fresh-init 48-step canaries**, then longer matched studies only after quality gates pass.
- Quality promotion requires **complete 48×128 original factual/instruction/reasoning generations**, provenance disjointness and honest human factual assessment, not only heldout loss or superficial prose fluency.
- A strict exact-match screen cannot establish paraphrase/semantic non-overlap; retain that open certification caveat. Existing pretraining programming-language-content quarantine is heuristic, not a universal semantic guarantee.
- Maintain main-only Git workflow; preserve unrelated N64/MoE/agent work, historical checkpoints, private raw data, inference and production tape.

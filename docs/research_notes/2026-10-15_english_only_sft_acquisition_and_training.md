# Tensor64 English-only instruction dataset acquisition and SLM training implications
**Date:** 2026-10-15 · **Lane:** M · **Parent:** training_material/instruct/README.md
**Research / not a model release.** No WRX80 job created or changed. Existing unrelated checkout changes are owned by other agents.

## Verified upstream raw acquisitions (Mac private only)
Root: `/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/raw`. The immutable `acquisition_manifest.json` records full Hugging Face commit SHAs, file paths, licenses, raw SHA-256 and exact sizes. All six data files were downloaded and hashed, **104,899,277 total source bytes**, never copied onto E:.

| Dataset | Actual downloaded file bytes | License / release implication |
| --- | ---: | --- |
| Databricks Dolly 15K (1 JSONL) | 13,085,339 | CC BY-SA 3.0; authored by Databricks employees; review share-alike obligations before any distribution |
| OpenAssistant OASST1 (train + validation Parquet) | 41,596,430 | Apache-2.0; human-ranked, multilingual conversation trees; select only reviewed English user/assistant paths |
| HuggingFaceH4 No Robots (train_sft + test_sft Parquet) | 11,045,587 | CC BY-NC 4.0; private noncommercial research only |
| Ai2 Tulu 3 personas instruction-following (train Parquet) | 39,171,921 | ODC-BY repo-level; underlying synthetic source rights need further review |
| **Total** | **104,899,277** | Private research; no new dataset/model redistribution authorized |

The source receipts are the authority for exact commit and per-file SHA. Dataset-card license is **not** proof that all individual records can be commercially re-used.

## Actual topic and language filtering measurements

The first complete deterministic SHA-sampled pass (`clean_v3_hash20pct`, 20% candidate sample across whole sources, **not first-N prefix**) accepted **8,513 train and 592 held-out** examples. It applied all-turn English language detection, Unicode/script checks, code/math/PII exclusion, length gates, exact conversation deduplication and upstream split protection.

Manual review identified code- and math-adjacent escapes (e.g. graph-themed questions, game-engine assets, embedded function-call syntax). We strengthened the rules in policy v2 and ran a second deterministic pass (`clean_v4_strict`), rejecting **514 additional records** while retaining **8,036 training and 555 held-out**:

| Source | Train accepted | Heldout accepted | Additional v2 rejects |
| --- | ---: | ---: | ---: |
| Dolly 15K | 1,890 | 103 | 123 (10 code, 113 math) |
| No Robots | 1,432 | 153 | 87 (4 code, 83 math) |
| OASST1 | 935 | 97 | 116 (35 code, 81 math) |
| Tulu Instruction Following | 3,779 | 202 | 188 (61 code, 127 math) |
| **Total** | **8,036** | **555** | **514** |

Candidate SHA-256: train `c5c139f4253ecbda823eaed63df5cd9d32226260b24fc6ecc305929a86a655d3`, heldout `880c34571599b8e88c057e0d86adb2da9ca843b845ea5c536b43fbf515d5de88`. Both were emitted under the private root; no raw or filtered text is tracked in Git.

This deliberately prioritizes low false acceptance over high yield. **Not guaranteed pure:** regex and language classifiers can miss implicit quantitative reasoning, code without recognizable syntax, transliterated text or mixed-language fragments. Read the fail-closed constraints and independent verifier before admitting any model training. Upstream validation splits are not added to training. Semantic near-duplicate and locked-evaluation overlap checks remain separately required.

## Completed independent QA and compiled pilot (same date)

Full independent all-row rescan passed: `8,591 / 8,591` conversations, with SHA-pinned inputs and document-group train/heldout isolation. Private QA receipt: `/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/independent_qa_v4.json`, `all_accepted_rows_scanned=true`, `independent_content_rescan_passed=true`. The QA explicitly leaves semantic and eval contamination unverified.

`training_material/instruct/compile_clean_sft.py` then invoked the existing v2 document-disjoint builder with original fixed 8192-token tokenizer, assistant-only loss masking and source groups. Private compiled root `.../compiled_dialogue_v2/`: **2,658,088 training tokens, 79,220 additional within-training-source validation tokens, 2,137,165 assistant-target tokens total**. All six compiled files passed independent SHA, length and 0/1 mask-byte audit. Manifest SHA-256 `e6db675692cb09bbbbc58d6bb9747457e1499abf87883914a0b9d3582ccf91bd`. Header includes `english_only_no_code_screen=true`, `math_exclusion_screen=true`, `instruction_sft_only=true`, `owner_approval_for_gpu_training=false`, and `locked_eval_semantic_overlap_verified=false`. No new CUDA run, WRX80 copy, or checkpoint mutation.

## Transferable SLM training lessons (cross-check the upstream recipes)
1. **SmolLM2-135M/360M:** SFT with Smol-SmolTalk and then DPO via UltraFeedback, with `alignment-handbook/recipes/smollm2/sft/config_smol.yaml` and corresponding DPO config publicly documented. Borrow the stage separation and response masking, not unchecked raw content.
2. **MobileLLM-R1-140M:** its published general SFT stage uses 866k examples, Adam, *zero* weight decay, 3% warmup, linear learning-rate decay and small LR (5e-6 on its published setting). Midtraining uses KL teacher distillation, but its original data mix includes large quantities of mathematics and code. Never copy that mix wholesale under the owner's exclusions.
3. **Ai2 Tulu3:** publishes SFT, DPO and RLVR source manifests, but the overall Tulu3 SFT mixture explicitly contains Persona Math, GSM, Python, Algebra, NuminaMath and multilingual Aya. Only source-curated instructional subsets with per-record exclusion are candidates. Its total dataset license doesn't supersede subset rights.
4. **Pythia/OLMo:** exact training recipe reproducibility is useful for optimizer/data-order tests, but their original pretraining streams are *not* English-only/code-free/math-free.
5. **For Ultra:** use native conversation supervised loss masking, short matched SFT curriculum ablations with 1–3 learning-rate settings and checkpoint preservation; compare real generated 48×128 continuations as well as independent English-only instruction NLL, avoiding tuning exclusively for easy memorization.

## Admission and coordination

- The previously staged `experiments/t64_quality/open_slm_repro_pilot_specs_v1.json` has been explicitly **BLOCKED**. Its 8% and 30% reasoning mixtures were not proven math-free.
- Existing WRX80 English/facts serial queue runs **legacy unverified datasets**. Protect its active checkpoint; do not claim those historical training records comply with the new policy. Coordinator should prevent new noncompliant admissions at the next safe boundary.
- Current E: free space (~25 GiB) remains below older 40-GiB acquisition-copy policy; no E: transfer was attempted. Mac Pro raw storage has ample space.
- The filtered source may only be used after full verifier `verify_clean_sft.py`, separate source/heldout contamination checks, immutable compiled-v2 token+mask receipts, and coordinator authorization. The new `compile_clean_sft.py` invokes existing Tensor64 `build_document_disjoint_corpus_v2.py` and explicitly flags output `owner_approval_for_gpu_training=false`.
- Proposed first WRX80 pilot once admitted: existing L200/L210b baseline weights, same 8K tokenizer, assistant-only loss, one small SFT control on verified clean dialogue, 1–3 LR values, fixed data/epochs/seeds. Compare full 128-token English generations and independent English-only heldout. No new GPU model occupancy; no new daemon.

**Research sources:** https://github.com/huggingface/alignment-handbook/tree/main/recipes/smollm2 , https://github.com/facebookresearch/MobileLLM-R1 , https://huggingface.co/datasets/allenai/tulu-3-sft-mixture , https://huggingface.co/datasets/OpenAssistant/oasst1 , https://huggingface.co/datasets/HuggingFaceH4/no_robots , https://huggingface.co/datasets/databricks/databricks-dolly-15k .

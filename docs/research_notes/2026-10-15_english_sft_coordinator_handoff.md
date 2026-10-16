# Tensor64 / Ultra: English-only SLM Training & Instruction Data Handoff
**Prepared:** 2026-10-15 (22:45 Pacific) · **Lane:** M, Models & Quality
**Primary audience:** Principal architecture / WRX80 training coordinator
**Task status:** Source acquisition, two-stage filtering, complete same-policy rescan, and *candidate* document-disjoint compilation finished. **NO new clean SFT run launched; NO WRX80 copy or queue mutation.**
**Resume from:** `main`; original implementation commits `5ff9d6c` and `c7f0a0e`; live principal cursor `docs/research_notes/2026-10-13_principal_architect_cursor.md`.

## 0. Coordinator executive decision

**Owner directive (2026-10-15): exclude code, mathematics, and non-English from any newly admitted training data.** Apply at the *whole-example level* to pretraining, SFT, instruction prompts, assistant labels, system turns, teacher distillation, preferences, and future generated examples. Use a fail-closed quarantine, not merely English metadata or named-topic dataset selection. No novel math/code/non-English training should be queued.

**Critical NEW conflict from the principal review at ~22:50:** `english_facts_refined_v2`'s so-called `general` portion still contains **FineMath** (~207M math tokens as reported by the principal); its `reasoning` family is also math. Do *not* train a new policy-compliant base by using either of those families. The earlier two-arm `experiments/t64_quality/open_slm_repro_pilot_specs_v1.json` is intentionally **superseded/blocked**. A new English-only refined corpus must remove mathematical documents **inside all source families**, not just the reasoning family. Existing L200/L210b base weights were trained before this policy: principal review requests a clear **owner decision** on whether previously trained weights may be retained as SFT initialization. Do not silently assert retrospective compliance.

**Live WRX80 observed 2026-10-15 22:44 PDT via Desktop Commander:** serial queue `L60_g3_int3` running; `L90_sft_v5_continuation` state `blocked_pending_principal`; five other tasks queued; GPU occupied; E: free **26,915,393,536 bytes** (~25.1 GiB). These facts are a point-in-time snapshot; query anew. Do not kill, preempt, reorder, or submit another CUDA job, and do not copy data to E: without satisfying the current queue/free-space rules. Mac→WRX80 SSH has been unreliable; use **Remote Desktop Commander device WRX80** if needed (device ID `42de1787-a0f4-47ad-abc7-ac9f4c7bc7f1`). Principal/agent ownership and the production queue take priority over this handoff.

## 1. What was implemented and committed

| Area | Canonical repo path | Function |
| --- | --- | --- |
| Acquisition | `training_material/instruct/acquire_instruct_sources.py` | Pins dataset revision, bounded file download, SHA-256 and source license metadata; raw only, never train directly |
| First filter | `training_material/instruct/filter_english_sft.py` | Reads Dolly, OASST tree paths, No Robots, Tulu instruction subset; screens English, code, math, PII, lengths; exact dedup/group split; current `RULE_VERSION=v2` |
| Historical refinement | `training_material/instruct/refine_clean_sft_v2.py` | Re-screens previously generated v1 candidate outputs against stricter v2 regex/detector checks; **requires a v1 parent** |
| Independent scan | `training_material/instruct/verify_clean_sft.py` | Full same-policy content re-evaluation, file SHA/size check, valid conversation structures, exact duplicate and group split checks |
| Compiler | `training_material/instruct/compile_clean_sft.py` | Calls existing `experiments/t64_quality/build_document_disjoint_corpus_v2.py` with fixed 8192-token tokenizer, source groups, assistant-only masks |
| Tests | `training_material/instruct/test_english_sft.py` | Seven unit tests, including positive natural English and negative code/math/non-English/PII/malformed-turn controls |
| Human policy/readme | `training_material/instruct/README.md` | Owner policy, completed measurements, barriers to GPU admission |
| Original research report | `docs/research_notes/2026-10-15_english_only_sft_acquisition_and_training.md` | Dataset and SLM recipe comparisons, rights, filtering counts and measured compilation |
| Superseded pilot | `experiments/t64_quality/open_slm_repro_pilot_specs_v1.json` | Explicitly `superseded_blocked_no_math_code_nonenglish_policy`; **do not run** |

The implementation was committed/pushed to canonical `main` in `5ff9d6c` and `c7f0a0e`. Only code, tests and documentation were pushed. **No private raw/filtered text, tokenizer copies, compiler output or weights were uploaded to Git.**

## 2. Exact raw acquisition and rights

Private asset root (Mac Pro):
`/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/`

**Authoritative source manifest:** `raw/acquisition_manifest.json` SHA-256 `6e26c0c26e9049b612730cddf44e1ee79d8753979a5ae8e7707a2706c9ac78da`
SHA-256 values were verified against on-disk private manifests during handoff preparation. Recheck actual bytes with the §7 commands before use; never infer a checksum from filenames.

| Source | Pinned HF repository revision | Raw bytes | Dataset-card license | Downloaded files |
| --- | --- | ---: | --- | --- |
| `databricks/databricks-dolly-15k` | `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` | 13,085,339 | CC BY-SA 3.0 | 1 JSONL |
| `OpenAssistant/oasst1` | `fdf72ae0827c1cda404aff25b6603abec9e3399b` | 41,596,430 | Apache 2.0 | 2 Parquet: train+validation |
| `HuggingFaceH4/no_robots` | `e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b` | 11,045,587 | CC BY-NC 4.0 | 2 Parquet: train_sft+test_sft |
| `allenai/tulu-3-sft-personas-instruction-following` | `fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e` | 39,171,921 | ODC-BY at repo level | 1 Parquet |
| **Total** | | **104,899,277 bytes** | | **6 files** |

The raw manifest records exact per-file SHA-256 and pinned upstream download URL. For legal/release review, repository-card licenses are **not** verification of all underlying record rights. No Robots is noncommercial. Dolly has share-alike conditions. Tulu is mixed-origin synthetic; inspect subset provenance. OpenAssistant includes human-created content, multilingual threads and quality metadata. This was a private research acquisition, **not approval for external release**.

## 3. Actual filtering and independent QA evidence

**First pass:** deterministic `20%` hash-sampled survey over the *full source*, not an early prefix (`--hash-sample-ppm 200000`). The retained historical v1 output is `clean_v3_hash20pct/`, with **8,513 train + 592 external heldout**. `filter_report.json` SHA `be03db6ed4bb5999f73dfc7b291c725ab6b5901baf35cb4b13bd2c255939c9a5`. The v1 run script was transient and **not committed verbatim**; do not present this as byte-for-byte reproducible by running current v2 directly.

**Second pass:** `refine_clean_sft_v2.py` consumed frozen v1 candidates and rejected **514 additional examples**, mostly code/math-adjacent. Strict candidates stored in `clean_v4_strict/`:
- **8,036 training conversations**, by source: Dolly 1,890; No Robots 1,432; OASST 935; Tulu 3,779.
- **555 externally held-out conversations**, by source: Dolly 103; No Robots 153; OASST 97; Tulu 202.
- Strict `filter_report.json` SHA-256 `933e90fab79d1a37e6a73badb5843e1487d4b61d3fccb99776b2e915e73242cb`.
- `train_clean_sft.jsonl` 14,596,483 bytes, SHA-256 `c5c139f4253ecbda823eaed63df5cd9d32226260b24fc6ecc305929a86a655d3`.
- `heldout_clean_sft.jsonl` 1,031,899 bytes, SHA-256 `880c34571599b8e88c057e0d86adb2da9ca843b845ea5c536b43fbf515d5de88`.

**Independent verification:** `independent_qa_v4.json` SHA-256 `f376754efdb0ea555ef20f3406732b9216f8e7987a1a84465b7ff4ba1f1b7fec`. It rescanned **all 8,591 candidate conversations**, validated hashes/structures, checked exact duplicates and group separation, found no violation *detected by the current heuristic*. `sample_limit=0`, `all_accepted_rows_scanned=true`, `independent_content_rescan_passed=true`.

**Honest limitations:** “Independent” means a separate verification pass/process applying substantially the **same regex + Lingua rules**, **not** an orthogonal model, full human review, or a mathematical guarantee. It is possible for cleverly phrased math, code without source syntax, transliterated non-English phrases, or multi-paragraph contamination to pass. Strong false-negative tests, systematic stratified human audit and optional orthogonal classifier still needed before claiming zero forbidden-content leakage. Source-group splitting and exact dedup do **not** establish semantic dedup or test-prompt contamination freedom.

## 4. Private compiled dataset and integrity checks

Output: `compiled_dialogue_v2/`, built from **only the strict training JSONL**, with original frozen 8192-token BPE from
`/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/frozen8k_tokenizer_with_metadata_v1/`
Tokenizer JSON SHA-256 `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`.

| Measured quantity | Value |
| --- | ---: |
| Compiled `dialogue:train` tokens | **2,658,088** |
| Compiled `dialogue:val` tokens from the **8,036 source-training conversations** | **79,220** |
| Combined assistant-target tokens (train + internal val) | **2,137,165** |
| Separate external held-out conversations | **555** |
| Compiled manifest SHA-256 | `e6db675692cb09bbbbc58d6bb9747457e1499abf87883914a0b9d3582ccf91bd` |

All **six** data/mask/span output files passed postbuild size/SHA checks; the assistant-loss masks had only byte values 0/1 and aligned token lengths. Key compiler metadata:
`source_group_split_verified=true`, `english_only_no_code_screen=true`, `math_exclusion_screen=true`, `instruction_sft_only=true`, `training_tokenizer_changed=false`, `owner_approval_for_gpu_training=false`, `locked_eval_semantic_overlap_verified=false`.

**Do not misread the flags:** `english_only_no_code_screen` and `math_exclusion_screen` mean “screen performed”, not “no possible missed examples.” `owner_approval_for_gpu_training=false` is a hard intentional blocker. The compiler performed a **second internal validation split** of the 8,036 training-source candidates. The separate 555 external held-out conversations were **not** included in the compiler's training inputs. Do not blend external heldout into training.

## 5. SLM training knowledge and concrete transfer

- **Pythia (14M/31M/70M):** Released ordered dataset index maps and densely spaced early checkpoints are ideal to sanity-test optimizer steps, seed handling and data-order determinism. However the Pile is **not clean English prose-only**. Borrow the reproducibility method, **never ingest unfiltered Pile**.
- **OLMo / OLMo-20M:** Full code, configs, and public mix support small optimizer/sampler reproducibility checks. Original full mixtures are not admitted automatically.
- **SmolLM2-135M:** Nanotron 135M config and final/pre-decay optimizer metadata were pinned in the prior audit; recipe is data-curated staged pretraining, instruction SFT (SmolTalk) and preference tuning (UltraFeedback). Separate stage checkpoints/data; validate masks and measurable gains instead of copying arbitrary original mixtures.
- **MobileLLM-R1-140M:** Publishes stage-specific training scripts and source mixture ratios; its original mixes contain code/math and its original exact data stream is not fully available. For new English SFT, test small-LR, zero-weight-decay and warmup variations **only as matched pilot hypotheses**, not factual optima. Model rights are FAIR-NC, not Apache.
- **IBM Granite 4.0 Hybrid / Falcon-H1-Tiny:** Architecturally useful reference points, but original upstream training mixes cannot be reconstructed from public dataset receipts alone. Don't represent architecture reimplementations as original-training reproductions.
- **Tulu 3:** The *full* SFT blend includes programming, mathematics and multilingual content. Our downloaded **personas instruction-following** subset is still **row-filtered**. Do not ever treat the whole Tulu 3 mixture as admitted English SFT.
- **SmolTalk/UltraChat already exist:** Previous corpus inventory `/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/verified_source_inventory_v3.json` pins `smoltalk_train0` and `ultrachat_sft0`. Avoid re-downloading; assess the original source grouping, contamination and rights, then apply the same **v2+** gates. Existing `python_edu0` is metadata, not programming text.
- **Instruction quality:** For tiny Ultra, rank **generative answer structure, grounded factual QA, clean multi-turn assistant behavior and stylistic coherence** above chasing NLL alone. Mandatory heldout **full 128-token continuations**, matched tokenizer, exact architecture, seed, learning-rate schedule, exposure, optimizer and training-token budget. Evaluate independent English-only instruction tasks; keep locked suite immutable and separately evaluate potential regressions without using disallowed categories as training.

Prior pinned SLM recipe reports: `docs/research_notes/2026-10-15_open_slm_repro_audit_v1.md` and upstream SHA acquisition manifest at `/Volumes/NVM/Tensor64-Private/working/t64-open-slm-repro-20261015/acquisition_manifest.json`.

## 6. Coordinator to-do, strictly ordered

**P0. Protect the running system.** Read `AGENTS.md`, `docs/PORTFOLIO_LANES.md`, `docs/USER_REQUIREMENTS.md`, `docs/research_notes/2026-10-13_principal_architect_cursor.md`; confirm current `main` guard and *latest* WRX80 queue state and active owner. No duplicate queue or GPU process; do not start or move model weights. Preserve ongoing tape, console, inference and agent work. Use Desktop Commander when Mac→WRX80 SSH is down.

**P1. Resolve the policy conflict *before* GPU admission.** Treat old FineMath-containing `general` and math `reasoning` sources as noncompliant. New base pretraining must use properly re-screened `refined_v3` sources (and exclude code/non-English within prose). Ask the owner/principal whether **old pretrained weights** L200/L210b are grandfathered for clean-data SFT; this is a *single substantive unresolved decision*. Do not require redoing past jobs or disrupting the live queue without direction.

**P2. Freeze new SFT provenance and independently red-team it.** Verify every private file SHA and the filter/QA script commit. Perform an **orthogonal quality classifier or systematic stratified human adjudication** for missed code/math/non-English content; review difficult mixed-language and data-heavy responses. Run exact + semantic/MinHash near-dedup across sources, group train/val/test, and exclude any overlap with locked eval prompts and answer families. Maintain an immutable rejections ledger with reason counts and document lineage. Avoid inspecting or emitting private text in Git/agent logs.

**P3. Expand without duplicate downloads.** Process the *already present* SmolTalk and UltraChat shards with strict all-turn screening and source-group splitting; preserve their separate SFT lineage. Keep arithmetic/technical, programming, non-English and ambiguous examples quarantined. Any other source (DPO preference corpora, WildChat) requires explicit provenance/PII/license review before selection.

**P4. Admission-controlled compilation and smoke.** Rebuild candidate `dialogue` source manifest and run existing `build_document_disjoint_corpus_v2.py`/sampler; verify frozen tokenizer, assistant-only masks, file hashes, counts and train/test independence; lock both evaluation cohorts. Set explicit coordinator admission only after P1/P2. Ensure WRX80 E: and T: storage reserves, and transfer **only the SHA-verified compiled output** (not raw dataset). Run a CPU/data-loader smoke then a single short GPU SFT smoke **through existing serial queue**, never a free-running second trainer.

**P5. Fair matched SFT.** If allowed to use old base weights, compare L200 vs L210b using same clean data; start with one baseline plus minimal LR/weight-decay ablation, not a matrix explosion. Track CE/NLL for assistant targets, effective trained tokens, grad norm, checkpoint+dataset SHA, VRAM, wall time, throughput, and **English-only fixed 48×128 generations** at several intermediate checkpoints. Maintain the external 555-example holdout unused until evaluation. Reject if output formatting or factual quality regresses. Later evaluate Engram/memory in separate controlled arms, not during first data-admission pilot.

**P6. Document and synchronize.** Update the principal cursor with a summary, measured screening precision estimates, effective token counts, and actual admission outcome (not “SFT ready” without rights/eval checks). Commit only owned paths to `main` after `./scripts/check_upstream_main_only.sh`; preserve unrelated untracked files. No background or new scheduler services are necessary.

**Stop rules:** Invalid/missing SHA or manifest, source rights unresolved for intended use, policy counterexamples escaping the filter, semantic leakage into eval, changed tokenizer, missing assistant masks, conflicting GPU owner/queue, inadequate E:/T: space, or unapproved pretraining-weight reuse. In each case preserve receipts/checkpoints, document blocker, and stop instead of silently weakening requirements.

## 7. Reproduction and verification commands (Mac Pro, read-only until an explicit new output dir)

```bash
cd '/Volumes/NVM/AI Coding Projects/Tensor64'
./scripts/check_upstream_main_only.sh
ROOT='/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015'
PY="$ROOT/.venv/bin/python"
"$PY" -B -m unittest training_material.instruct.test_english_sft -v
"$PY" -B training_material/instruct/verify_clean_sft.py \
  --candidate-dir "$ROOT/clean_v4_strict"
shasum -a 256 \
  "$ROOT/raw/acquisition_manifest.json" \
  "$ROOT/clean_v4_strict/filter_report.json" \
  "$ROOT/independent_qa_v4.json" \
  "$ROOT/compiled_dialogue_v2/build_manifest.json"
```

The isolated private Python was created with Python 3.14 and `uv`, with `lingua-language-detector==2.2.0`, `pyarrow==26.0.0` and `tokenizers==0.23.3` among its dependencies; do not modify the active Windows trainer's Python env. `filter_english_sft.py` is now v2, so running it again produces a *new candidate* and **cannot byte-reproduce the transient old v1+refinement pipeline**. `refine_clean_sft_v2.py` accepts the stored historical v1 candidate only. Never overwrite a pinned private output directory. When rerunning any acquisition, compare prior manifest SHA against the actual raw bytes before accepting cache hits.

**Explicit non-goals for this handoff:** No fresh GPU training; no automatic resume of the blocked SFT queue job; no new inference runtime; no N64 console access; no private-corpus upload or public model release; no implicit exception to user data policy.

## 8. Copyable instruction for the principal coordinator

> Continue Tensor64 Lane M from `docs/research_notes/2026-10-15_english_sft_coordinator_handoff.md` on canonical `main`. Honor the owner's strict no-code/no-math/no-non-English *new training* policy. Check the live WRX80 serial queue and principal ownership first, and reconcile the current FineMath-containing pretraining corpus and grandfathering of L200/L210b before starting any SFT. Preserve ongoing jobs. Verify and red-team the 8,036/555 strict private SFT candidates and immutable 2.74M-token compiled corpus, then safely expand with existing SmolTalk/UltraChat. Prevent locked-eval overlap, obtain admission through the existing queue, and only then run a bounded matched English-only SFT pilot with 48×128 continuations. Report dataset hashes, filter false-negative review, trainer/eval receipts and actual quality, never treating candidate metadata flags as proof of perfect filtering.

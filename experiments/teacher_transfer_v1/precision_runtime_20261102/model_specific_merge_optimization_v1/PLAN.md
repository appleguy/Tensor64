# Preregistered deep candidate-specific ASCII16K merge optimization (2026-11-02)

**OWNER OVERRIDE:** deliver **one independently optimized untrained ASCII16K student tokenizer for each active teacher**: Nemotron-3.5 Lightning, Groot-19B, Qwen3.6-35B, Ling-3.0-tiny. The original Ultra16K is an **archival control only**, never the primary deliverable or selected token ID assignment; source teacher tokenizer and model outputs are never rewritten. The native Qwen/Groot teacher BPE is identical, but the new candidate student **objectives must differ** and be tested as separate artifacts. The model-specific optimization is **source/task-prior-specific**, not yet conditioned on actual teacher model logits.

## Design (frozen before training)
- Original research corpus: private panel `lineage_ascii_v2/PANEL_MANIFEST_V2.json` SHA256 `b79f04891ceff6cb2f7ba589a06ae9705bde67eaa740b8d47f03dd16b75fd831`. Exactly 22,830 ASCII design excerpts. Use source-group-hash deterministic `SHA256(source_group_hash) mod 10 == 0` as *design tuning* role and remainder as *training for tokenizer only*; blocked by source group within design. Do not use the independent 1,670 web-domain and 2,500 Wikipedia diagnostics until **a separate student tokenizer is selected per teacher**. Prior legacy 713 is a compatibility report, not part of fitting. Source flags are `private_research_only_release_unreviewed`; tokenizer research only, no student-model training, export, or rights promotion.
- Source tokenizers SHA: Nemotron `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`, Qwen3.6/Groot `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`, Ling `40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60`. No parked Qwen3.8/LFM2.5 teacher.
- Four model-specific weighted design sampling goals, *hypotheses*, not measured task quality:

| Student optimized for | FineWeb-Edu | DCLM-Edu | Cosmopedia | FineMath |
| --- | ---: | ---: | ---: | ---: |
| Nemotron | 1.0 | 1.0 | 1.0 | 1.0 |
| Groot (agentic/math-heavy prior) | 0.7 | 0.8 | 1.4 | 2.0 |
| Qwen3.6 (broad-web prior) | 1.5 | 1.5 | 1.0 | 0.75 |
| Ling Tiny (compact general prior) | 0.9 | 1.1 | 1.2 | 1.0 |

These priors **must not be presented as model-validated abilities**; Qwen/Groot have same native BPE but different domain objectives and will receive distinct source JSON and SHA. If their optimized tokenizers still collide by SHA, the requirement is **NOT** fulfilled; report the blocker rather than rename an identical file.

## Advanced vocabulary search, not simple pretokenizer borrowing

1. Tokenize only the design TRAIN partition using **original teacher tokenizer**, measure model-specific weighted frequency of each emitted decoded-ASCII native token byte string. No native special IDs, raw text, or per-row IDs in reports. A teacher native source piece is an optimization target; original model/tokenizer untouched.
2. Build the **native original BPE merge graph**, exclude any output with high-bit raw bytes and any merge dependency not recursively derivable from the 256 original ByteLevel base symbols. For a chosen teacher piece, pay the cost of every absent ancestor merge (leaf-aware/prerequisite-closed selection). This implements a bounded, source-original teacher merge reallocation, inspired by 2026 AdaptBPE/leaf pruning and reachable-insertion research, **not** an exact reproduction/claimed performance of published methods.
3. Evaluate **three preregistered rank/frequency selections** per model, with source original preprocessing but no lossy NFC normalizer for any new student:
   - `rank_asc`: source original earliest 16,126 reachable ASCII merges (teacher-rank control).
   - `frequency_closure`: descending `weighted_emitted_native_token_count × sqrt(raw_token_byte_length) / (1 + missing_ancestor_count)^0.5` using initial closure cost, fill remaining reachable merges by original rank.
   - `length_closure`: descending `weighted_emitted_native_token_count^0.75 × (raw_token_byte_length - 1)^1.25 / (1 + missing_ancestor_count)`, same fill.
   All candidates must have exactly **16,384 IDs** EOS0/PAD1, 256 byte bases, 16,126 reachable learned raw-ASCII-only merges, source-original rank-ordered selected merges, and native student all-byte encode/decode. Every candidate needs a new embedding and head for student use.
4. Rank within each model **only on design-tuning split** (source-group blocked), with primary objective `C_s(teacher original) + 0.25 × (bytes_per_student_token / bytes_per_Ultra_token - 1)`. This is a research source-native structural proxy, **not** true KD or teacher quality. If two profiles tie to 1e-8, prefer greater `C_s`, then greater compression, then lexical profile name. Freeze one private *model-specific* candidate per teacher before inspecting any web/Wikipedia diagnostics. Preserve three candidate profile receipts for audit; do not generate new variants after diagnostic outcomes.
5. On untouched 1,670 web-domain, 2,500 Wikipedia-source and 713 legacy split, compare chosen candidate vs teacher-native original and historical Ultra control for C_s, C_t, teacher exact-token occurrence O_t, compression, native-source-rank gaps, 2,000 paired bootstrap resamples (seed 20261102), lossless bytes and special IDs. Both source-group diagnostic results are independently reported, **not used to retune**. Non-passing candidates remain optimized **research candidates**, not deployable student heads.
6. No scored teacher native full-head logits or student-model training in this CPU study. Do not infer softmax marginal correctness, general-case likelihood or KD benefit from structural metrics. Future valid teacher-native inference must be admitted **fully resident on one physical GPU with no CPU/multi-GPU offload**, exact source revision and model-specific stop semantics, canonical CAS/driver/WHEA/PAUSE/SC64 rules. Old Ultra may remain benchmark only.

**Hard negative tests:** no teacher-modified original, no duplicated source groups across tune/train, no non-ASCII learned multi-byte piece, no ID holes, EOS0/PAD1, no inherited teacher AddedTokens, no hidden original teacher nonbyte, no lossy Unicode normalization, no silent retention of noncompliant native merge prefix, no source role change, no source private text in versioned reports. Verify immutable output hashes and independent source graph/segmentation readback.

## Artifacts and operational ownership

Create-only private outputs under `/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/model_specific_merge_optimization_v1_run01/`; do not commit private tokenizer JSON or per-text/logit records. Commit executable code, four model-specific public-metadata-safe aggregate analyses, exact SHA receipts and updated canonical tokenizer registry; update SCO-396 native registry document with base revision and existing Mission current-policy pointer. Preserve all originals at least through 2026-11-30. Historical studies remain preserved, not treated as active frozen-only guidance.

**Latest methods sources:** [Teaching Old Tokenizers New Words](https://aclanthology.org/2026.findings-eacl.341/), [AdaptBPE](https://aclanthology.org/2026.eacl-long.119/), [Writing-System-Level Tokenizer Adaptation](https://arxiv.org/abs/2608.00582), [Phan/Khisti/Ullrich ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html). These methods are scientific inspirations/controls, not Tensor64 replication claims.

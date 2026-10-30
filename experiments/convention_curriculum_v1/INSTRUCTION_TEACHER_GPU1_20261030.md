# Tensor64 post-trained instruction teachers: GPU1 comparison (2026-10-30)

Scope: original, **post-trained** instruction checkpoints only. No `-Base` weights used. This is an exploratory TRAIN-source diagnostic and authoring exercise, **not** the locked Tensor64 teacher-selection or student-distillation verdict. Source packet provenance and native tokenizer identity matter.

## Models, hardware and reproducibility

- LFM2.5-24B-A2B: `bartowski/LFM2.5-24B-A2B-GGUF@cdb334405afd7e414745e6c924f1bfdec5e610a4`; `Q6_K`; 21,154,202,016 bytes.
- NVIDIA Nemotron 3.5 Lightning 30B-A3B: `unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF@f2d3fe3694501008786e81e5f20360cbf715496a`; `UD-IQ4_NL`; 21,235,202,112 bytes.
- WRX80 Windows-native llama.cpp build `b11716`; `CUDA_VISIBLE_DEVICES=1`, GPU1 (the second RTX 4090), GPU-only loading `--device CUDA0 --split-mode none -ngl 99 --fit off`. Other GPUs untouched. The two models run **sequentially** in one lock-protected worker.
- Private inputs/results: `F:\Tensor64-TeacherEval\` on WRX80; authoritative Mac source registry/forge in this directory; Mac private packet snapshot: `/Volumes/NVM/Tensor64-Private/working/convention_instruction_bakeoff_20261030_gpu1_v1/`.
- Large weights are intentionally on F: to preserve the Tensor64 E: working-disk reserve. Do not add large files to Git.
- Exact model hashes, startup flags, sampling, per-packet responses, and loaded GPU memory are in private `MODEL.json`, `LAUNCH.json`, `raw_api.json`, `CHECK.json`, `STATUS.json`, `RESULT.json`, and server logs.

## Inputs and outputs

- Eight curated, approved-to-author TRAIN source summaries: N64 ports/Expansion Pak, original vs modern controller, Moon phases, seasons, tides, original lantern fiction, Ultra identity, and one invented dialogue/correction. The source summaries are not a verified comprehensive factual corpus.
- `instruction_teacher_probes_v1.json`: 16 frozen simple questions, four persona and twelve source-grounded educational. Deterministic positive/negative regular-expression assertions are **weak proxies**, not independent truth certification. The models are told Ultra's compact character identity/constraints, but probe answers do not receive source passages. Probes intentionally reuse TRAIN source families, so they are **not held-out**.
- `instruction_teacher_reference_answers_v1.json`: 16 short, source-anchored draft reference answers with exact source quotes, authored in this investigation. Checked for quote containment, pair IDs and 75-word limit; independently verified factuality and global training overlap are still outstanding.
- Initial v1: eight source-authoring requests x eight records each, max 3,600 output tokens; this was too small for explicit reasoning plus structured final response in both models. Preserve its failures instead of grading them as a capability deficit.
- Corrective v2: `packets-2`, two records/source (16 requested), longer explicit-reasoning allowance for LFM2.5, Nemotron with publisher-supported `chat_template_kwargs.enable_thinking=false` and `reasoning_effort=none`. 16 student-facing probe questions are repeated with enough answer budget.
- Generation/data integrity: model-generated final JSON is **UNCLEAN** until `forge.normalize_drafts` validates exact packet seals, schema, literal supporting source quotes/target spans, and role constraints. Then critique/review and decontamination are separate. An exact quote is not an automatic factual certificate; structurally normalized outputs do not automatically enter the student's corpus.
- Audit with `audit_instruction_teacher_results_v1.py --packets MAC_PRIVATE/packets-2 --model-dir MAC_PRIVATE/20261030-v2/MODEL --report MAC_PRIVATE/audit-MODEL.json`. This writes normalized draft bundles only inside private working storage, and labels them unreviewed.
- Q6 versus IQ4 is a **fit and usability** comparison, not a precision-controlled quantization comparison. No model has been granted further training, and a diagnostic proxy score must not be represented as a teacher-to-student quality gain.

## Operational safety

Only one heavyweight GPU1 model is active. The runner verifies a near-idle GPU1 before each load and uses `--fit off` to disallow automatic host offload; GPU2's GLM service, GPU0 and existing training remain unaffected. A file lock and per-model complete markers prevent duplicate launch on accidental reruns. Inspect `F:\Tensor64-TeacherEval\worker.stdout.log` and per-model `STATUS.json` for exact progress. A clean Python exit is not proof of successful generation: check model statuses and stored outputs. Do not change protocols after seeing a score without recording the new revision.

Related native Paperclip work: [SCO-309](http://10.0.1.100:3100/SCO/issues/SCO-309), [SCO-295](http://10.0.1.100:3100/SCO/issues/SCO-295) and [SCO-301](http://10.0.1.100:3100/SCO/issues/SCO-301). Keep those original owners and preserve their jobs.

## Compact sealed-packet improvement (v3)

A model can over-interpret generic authoring text saying eight records when the sealed packet specifies two. The first 2-record LFM run still planned eight and used its reasoning budget; full JSON in three of eight requests, **zero** fully normalized by forge. The third pass uses `make_compact_instruction_packets_v1.py` to write concise, count-explicit model prompts for **identical sealed v2 packets**. No source IDs, roles, seal, or source quotes are changed. The LFM pilot emitted partial correct JSON before its 3,400-token cap; the full v3 allows up to 6,000 generation tokens only as a ceiling, not a required thinking length. The v3 output directory is `F:\Tensor64-TeacherEval\results\20261030-v3` and its model/probe scores remain separate. See per-model status and use the canonical forge audit; every draft remains UNCLEAN until review.

## Source-conditioned diagnostic (v4)

The 16 train-source probes otherwise ask models to answer from parametric knowledge alone. `run_instruction_teacher_gpu1_v4_sources.py` runs the **same questions** with the matching original starter-source passage visible at inference time, using identical student-style persona constraints. This measures **grounded source use**, not memorized facts or generalization. The runner uses the same pinned two community quantizations, sequential GPU1 admission, per-answer raw receipts, and a fresh revisioned results directory, `20261030-v4-source-supplied`. Report source-given and source-absent scores separately. Neither is held-out and neither independently verifies factual accuracy.

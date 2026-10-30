# Tensor64 Ultra: post-trained teacher data and GPU1 comparison

**Measured:** Friday, October 30, 2026, WRX80 GPU1 (second RTX 4090), Windows-native llama.cpp b11716. **Role:** TRAIN-source exploratory authoring/diagnostics only. No Base checkpoints, no paid inference, no student fine-tuning.

## Models and reproducibility

| Model | Community weights / exact revision | Quant | Bytes | SHA-256 | Loaded GPU1 VRAM |
| --- | --- | --- | ---: | --- | ---: |
| LFM2.5-24B-A2B (post-trained) | bartowski/LFM2.5-24B-A2B-GGUF @ cdb334405afd7e414745e6c924f1bfdec5e610a4 | Q6_K | 21,154,202,016 | `94cbc6d091914e7fe0138fd454578baf887e504fbf7f1ce01074676ae5d89ef6` | 21,004 MiB |
| NVIDIA Nemotron 3.5 Lightning 30B-A3B (post-trained) | unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF @ f2d3fe3694501008786e81e5f20360cbf715496a | UD-IQ4_NL | 21,235,202,112 | `0c105fe72b1c058e201c255cec225ca60049a753054eb4c06c404d7b2cf9b82b` | 19,788 MiB |

Actual loaded VRAM in GiB is 20.5 and 19.3, respectively. GPU1 was used exclusively and sequentially through `CUDA_VISIBLE_DEVICES=1`, `--device CUDA0`, `--split-mode none`, `-ngl 99`, and `--fit off`. GPU0's ongoing tokenizer-healing workload and GPU2's GLM workload were preserved.

## Matched final source-authoring and question diagnostics

The eight approved-to-author source summaries cover original N64 hardware/modern controller differences, Moon phases, Earth's seasons, tides, Ultra identity, a short fictional museum story, and a correction-following dialogue. Each sealed packet asked for exactly two short records (16 draft candidates/model) using the v3 **count-explicit compact prompt**. All source packet bytes and seals were identical to v2. The same 16 basic persona/education questions were scored separately with deterministic textual checks, **not** an independent blind grading model.

| Check (source absent for question probes) | LFM2.5 Q6_K | Nemotron Lightning IQ4_NL |
| --- | ---: | ---: |
| Persona diagnostic pass | 4/4 | 4/4 |
| Educational diagnostic pass | 10/12 | 9/12 |
| Complete valid JSON authoring packets (of 8) | 8/8 | 4/8 |
| Source drafts passing canonical `forge.normalize_drafts`, unchanged (of 16) | **14/16** | **2/16** |
| Sum of packet generation wall time (model loaded; excludes startup/probes) | 155.8 s | 21.6 s |
| Total packet completion tokens (including thinking) | 29,447 | 3,569 |
| GPU1 loaded memory | 21,004 MiB | 19,788 MiB |

A simple one-field *metadata-only* repair corrected the target-span pointer in one LFM ocean-tide example from an invalid quoted substring to the exact shared phrase `tidal range`. The unchanged assistant text and raw response are both preserved, and the before/after hashes, JSON pointer and justification are written to the private repair receipt. This yields **16 structurally normalized LFM drafts**, of which **14 are unchanged generations and two reside in a bundle containing one recorded metadata edit**. No examples have passed independent semantic, licensing/overlap, or native 16K tokenizer review. All remain **UNCLEAN**.

The original v1 eight-record authoring protocol gave zero visible complete JSON packets for either model because both spent their 3,600-token caps in reasoning. The v2 two-record protocol had contradictory instructions saying the batch should contain eight, causing model format mistakes. Preserve v1/v2 as prompt-contract evidence, not as a model capability judgment.

## Matched source-supplied answer test (v4)

Identical 16 question families, now with the matching approved source text provided explicitly in each user prompt, fresh context per request. The v4 system wording also differs slightly, so this is **not** a strictly isolated causal ablation of retrieval.

| Metric | LFM2.5 | Nemotron |
| --- | ---: | ---: |
| Persona pass with source | **4/4** | **4/4** |
| Education pass with source | **12/12** | **12/12** |
| All 16 questions, source absent (v3) | 14/16 | 13/16 |
| All 16 questions, source supplied (v4) | **16/16** | **16/16** |
| Combined 16-answer wall time, model loaded | 23.69 s | **5.39 s** |
| Median final-answer words | 40.5 | 29.5 |
| Truncated source-supplied answers | 0 | 0 |

Examples of unsupplied-knowledge errors: LFM2.5 claimed the N64 has two controller ports and named wrong Expansion Pak games, even though its source-bound authored N64 records used the correct four ports and required games. Nemotron cited `Perfect Dark` as a required Expansion Pak title and invented controller rumble-motor specifics. Both corrected these facts when provided the curated reference. One Nemotron Moon-phase proxy failure appears to reflect wording omission, not necessarily falsehood; inspect raw text rather than equating regex misses with semantic errors.

**Interpretation:** For this memory-sized GPU and these quantizations, LFM2.5 Q6_K gave much higher structurally valid *source-bound authoring yield*. Nemotron IQ4_NL was markedly faster and both had perfect weak-proxy source-supplied answers, making it useful for concise grounded question answering. Do not rank intrinsic pretrained/post-trained model intelligence from this narrow, unbalanced-quant and non-heldout trial. Do not use either model's unsupported parametric memory as sole source for educational labels.

## Data produced and handoff

- **16 assistant-authored, source-anchored initial reference pairs:** `experiments/convention_curriculum_v1/instruction_teacher_reference_answers_v1.json`; exact source quote containment and <=75-word assistant answers checked, but they are not independent heldout ground truth.
- **16 source-grounded LFM-generated draft candidates**, with a one-field metadata repair recorded separately: Mac private `/Volumes/NVM/Tensor64-Private/working/convention_instruction_bakeoff_20261030_gpu1_v1/results-v3/lfm25_24b_q6/UNCLEAN_source_grounded_drafts.jsonl`; matching Windows copy `F:\Tensor64-TeacherEval\UNCLEAN_lfm25_v3_drafts.jsonl`; SHA-256 `d22fc970ff5af8e7c892b3a0b6c5b248be90bdebb9845a8b1b50381fe3619bf6`.
- **Full raw authoring, log, source-probe and model-hash receipts** retained on WRX80 under `F:\Tensor64-TeacherEval\results\20261030-v3` and `20261030-v4-source-supplied`; copied to Mac private at `/Volumes/NVM/Tensor64-Private/working/convention_instruction_bakeoff_20261030_gpu1_v1/` with those same run IDs.
- **Reproduction and validation:** `make_compact_instruction_packets_v1.py`, `run_instruction_teacher_gpu1_v3.py`, `run_instruction_teacher_gpu1_v4_sources.py`, `audit_instruction_teacher_results_v1.py`, and the frozen `instruction_teacher_probes_v1.json`.
- **Paperclip work:** [SCO-309](http://10.0.1.100:3100/SCO/issues/SCO-309) holds verified handoff and original Training ownership; [SCO-295](http://10.0.1.100:3100/SCO/issues/SCO-295) remains the final scorer-ready shard/export work.

All outputs remain TRAIN-source, not selection/confirmation. **No training promotion, no new paid tools, no claims of independently reviewed factual validity.** Next gates: independent claim-by-claim review of model-generated labels (including negative premises and unsupplied facts), source-license/overlap and heldout separation, actual current student tokenizer and native role/EOS lengths, and then scoreable shard export. Short answers are bounded by a whitespace word cap, not yet by the exact 96-token student encoding.


## Bounded Tensor64 Training owner review (13:54 UTC)

After the initial GPU1 handoff, the existing Tensor64 Training agent reviewed all 16 exact draft candidates against their sealed source summaries. This is an **agent source-summary consistency review**, **not** independent factual verification against primary documents. Hash-bound dispositions: **8 pass, 3 revise, 3 reject, 2 fiction hold**. All eight content-pass rows are still **UNCLEAN**, not scorer-ready, at `/Volumes/NVM/Tensor64-Private/working/training_panel/convention_sco309_20261030/UNCLEAN_lfm_v3_content_pass_candidates_v1.jsonl` (SHA-256 `cf516080f4e8bc18510c6389f28699eeefd2dca246c77411b93ef9c24341a5a7`). Review receipts live in the same private directory.

Revisions include season qualifications and an unqualified game list; rejects include a controller power-source mismatch, a shallow eclipse answer and a near-duplicate dialogue. The two fictional stories await an explicit native prose contract. One measures **97 student tokens**, exceeding the 96-token assistant cap, under the selected 16K tokenizer (SHA-256 `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`). Native role/EOS, loss masks and full serialized token lengths still need verification.

Limited raw/NFC message-hash and NFKC/case-fold four-word-shingle screens against existing selection/confirmation receipts found zero matches, but cannot establish semantic or corpus-wide disjointness. Historical unresolved residuals remain: 178 train and 4 validation locked-evaluation hits, 297 train and 2 selection lexical exclusions, and incomplete all-turn SFT screening. [SCO-309](http://10.0.1.100:3100/SCO/issues/SCO-309) remains blocked under its existing Training owner pending reconciliation and scorer-ready export. Do not promote even the eight bounded content passes to training until those gates are satisfied.

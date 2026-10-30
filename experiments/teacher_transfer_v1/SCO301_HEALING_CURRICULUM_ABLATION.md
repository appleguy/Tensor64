# SCO-301: matched 16K teacher-healing curriculum experiments

**Status:** CPU compiler + source/role/overlap guard + v4 FP32 consumer implemented and tested; **NO new training launched**. Latest SCO-301 owner direction pauses repeated vocabulary-only training pending checkpoint/paired-response evaluation. Respect that pause and verify current native lease/v3 state before any future admission. Results remain HOST/UNCLEAN.

## Decision and research hypothesis

Test whether incorporating independently source-checked educational material during adaptation of the already-transplanted LFM2.5-8B Base 16,384-token vocabulary improves domain prediction without general-language forgetting. **Tokenizer healing, curriculum/domain adaptation, and Ultra persona tuning are separate experimental objectives.** Do not turn Ultra persona into factual training targets for the teacher.

Four predeclared **supervised target-position** arms, using the *same starting original 16K transplant*, identical 128-token context, optimizer, seed, update budget, common heldout inner-development suite, and GPU admission contract:

| Arm | Existing broad train corpus | Educational source text | Grounded dialogue |
| --- | ---: | ---: | ---: |
| `general_control` | 100% | 0% | 0% |
| `education_20` | 80% | 20% | 0% |
| `education_40` | 60% | 40% | 0% |
| `balanced_70_20_10` | 70% | 20% | 10% |

The control's "general" label means **existing untagged broad train-role data**, not a proven domain-clean sample. No explicit Ultra-style persona records are admitted. For a 60,000-position pilot, the curriculum arms require respectively 12,000/24,000 educational positions and, for the balanced arm, 6,000 dialogue positions.

## Exact paths and CPU implementation

- Compiler: `experiments/teacher_transfer_v1/lfm25_16k_curriculum_mix_v1.py`. Deterministic, exact target-position quotas, max two uses of any source block, seed 20261030, source/fact-family separation, exact source text SHA check, reject all heldout/locked roles, distinct healing approval **in addition to** authoring approval, refusal of explicit persona.
- Consumer: `load_compiled_arm(root, arm, receipt_sha256)` in that same module. Requires SHA-pinned compiler receipt and schedule, valid 16K token IDs, exact per-bucket totals, approved arm status, and train/dev source-group disjointness.
- Future trainer: `experiments/teacher_transfer_v1/lfm25_vocab16k_heal_train_v4_mixed_sco301.py`. **Not** a live worker. Reuses tested SCO-301 v3 FP32 tied-vocabulary/frozen trunk/native-supervisor training logic, but consumes one complete create-only compiled mixture schedule rather than independently sampling the broad corpus. Supply `--arm`, `--schedule-root`, `--schedule-receipt-sha256`, and `--max-steps` exactly equal to compiled block count. Standard args for source, admission, lease, checkpoint, clock, inner-split, etc. still apply. It refuses out-of-bounds count and attempts to use unqualified curriculum arms.
- **Real WRX80 v4 CPU acceptance:** native validation-only mode accepted exact receipt SHA 3a3f5a447b33479cd46ba23a5741d9fe390ece20d6cde3ea5ce74c7f0e0b7858, 503 train blocks / 60,000 targets / 55 EOS, and 174 inner-dev blocks / 20,613 targets / 22 EOS. No model or GPU. Private replay: E:/Tensor64/sco301/curriculum_mix_v1/run_v4_cpu_acceptance.ps1.\n- Unit tests: `experiments/teacher_transfer_v1/tests/test_lfm25_16k_curriculum_mix_v1.py`. Run `python3 -m unittest -q experiments.teacher_transfer_v1.tests.test_lfm25_16k_curriculum_mix_v1` on Mac Pro; compile both modules. The tests do not launch Torch/GPU.
- Existing parent train manifest SHA: `4e3fa4b643be582f7a2cbb1d065b4c7ca4e6aaa7559a3d3229a3852a969e0011` (222 train-role documents).
- Verified original *train-only* internal 200/22 split SHA: `467aac36a082f244c425a86a9ede0255109c7bbf990affbb55c96dff4dd9d0bb`.
- 16K tokenizer SHA: `893dc5871adad81eb4b9526b652e7b4b24043a2e95a47e72cfdbddafee0cf356`.

## Verified host preflight, October 30, 2026

The first real WRX80 CPU-only compilation from the 200/22 split produced a 60,000-position general control. No GPU/model load, no inference, no data moved to a public path.

- Private compiler output: `E:\Tensor64\sco301\curriculum_mix_preflight_v2_20261030\`
- `RECEIPT.json` SHA-256: `3a3f5a447b33479cd46ba23a5741d9fe390ece20d6cde3ea5ce74c7f0e0b7858`
- `general_control.jsonl` SHA-256: `8831c008a1b625d34d284b120a42cd65db1ba697bb7e0427fd2a9ae79b8bcf43`
- General control: 503 private token-ID blocks, 60,000 supervised positions, 55 EOS targets, no block reused.
- `INNER_DEV.jsonl`: 174 blocks, 20,613 supervised positions, 22 EOS targets, 0 overlapping source groups with training.
- Paired real Windows consumer preflight (read-only): passed all counts/roles/hashes. It also proved an unfinished education arm cannot be loaded.
- Original starter authoring registry SHA `e36fa8cc1ea551bb66e3a384fcf604cb83046167368db097913bf07bbdaf8012` under `E:\Tensor64\sco301\curriculum_mix_v1\starter_registry_PENDING.jsonl` was explicitly marked `approved_for_healing=false`. These eight source records are an **authoring starting point**, not thousands of verified healing samples. The current curriculum arms are **blocked** by lack of independently qualified educational/dialogue training sources and corresponding disjoint inner-dev groups. This is deliberate fail-closed behavior.

## What other agents should do next

**SCO-301 / Tensor64 Training:** Follow the newest owner pause: do not repeat vocabulary-only GPU training. Recover v3 best checkpoint, preserve any admitted native run/lease and compare saved paired responses first. Review v4 consumer separately. Do **not** launch the control now. Once curriculum roles and dev coverage are ready, run matched arms serially or through explicitly distinct admitted slots with one heavy model per slot. Original 16K transplant is the common init; do not seed an inner-dev experiment with prior v2 weights trained on the unsplit parent.

**SCO-309 / Curriculum Data:** Source-ground, fact-check and admit a genuinely larger corpus of educational prose and correctly masked dialogues. Treat `approved_for_training` on the *authoring* records as insufficient for teacher-healing approval. Provide private JSONL rows with `source_id`, `source_group`, `fact_cluster`, `bucket` (education/dialogue), `role` (train/inner_dev), `source_sha256`, `text`, `provenance_locator`, `source_evidence_hash`, `fixture_only=false`, `approved_for_healing=true`, `review_status=independently_source_checked`. Perform source-work and fact-cluster splitting **before** paraphrase generation; keep genuine heldout material in its assigned role. Source/fact families may not cross train vs inner-dev; any persona rows belong to a separate later student-tuning dataset. Build enough unique supervised positions to respect the two-pass source-block reuse cap, rather than flooding training with duplicated examples. Use the source kit at `experiments/convention_curriculum_v1/` for preparation and checking, but only an independently approved export can feed this compiler.

**SCO-302 / Student Training:** This is a teacher-healing ablation, **not** the student staged-vs-blended curriculum experiment. The existing student 35/25/20/15/5 topic distribution, Engram allocation, and 45/45/10 format study remain separate. Reuse only appropriately qualified teacher/data artifacts after measured acceptance.

## Evaluation protocol

Use inner-dev **general and domain-stratified** loss plus EOS quality and basic response utility. Match exact supervised target positions, seed, source semantics, tokenizer, learning-rate schedule and initial weights across arms. Report losses and confidence intervals by held-out **source group**, not just pooled positions. Declare success only if educational performance improves while general performance remains within a preregistered non-inferiority tolerance (choose/publish the threshold *before* seeing outcomes). Use external Stage A selection sparingly for finalist checks, Stage B only for genuinely final confirmation, and never access the locked box. Existing contamination and near-duplicate residuals remain HOST/UNCLEAN.

This document is the durable readme for direct operators and Paperclip agents; issue handoffs must reference the exact code, receipt paths and remaining source-qualification blocker rather than treating CPU readiness as a launched training run.

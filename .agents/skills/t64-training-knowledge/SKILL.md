---
name: t64-training-knowledge
description: Plan Tensor64 recipes and checkpoint comparisons, review English answer quality, interpret native and public ARC results, or choose between continuation, a short finish and distillation.
---
# Tensor64 training knowledge

Start with [Decisions before experiments](../../../docs/TENSOR64_APM.md#decisions-before-experiments) and [experiment tracking](../../../docs/TENSOR64_APM.md#active-work). Use the current primary papers and open implementations to choose the comparison. Identify the decision a result could change. Check for an existing control before requesting card time.

## Choose the next training allocation

Training Infra schedules GPU work. Training and evaluation on available GPUs need no separate approval. Preserve explicit holds. Follow the [project guide](../../../docs/TENSOR64_APM.md#active-work) for corpus jobs and teacher scoring. The project lead decides small, bounded tests. Ask the owner before large-scale bulk work. Data reviews matched English answers. Ask Console for a physical comparison when runtime or representation could change the model choice.

T1 (trial-dlq.12.56, 2026-12-27) is the new project model. Start from random weights with the V6 Base body and recipe on Tensor64 data, using the PyraLM 16K tokenizer and its tied 16,384-row table from step zero (371,436,288 parameters); this supersedes 32K for T1. No publisher weights enter T1. Keep it distinct from the publisher V6 model and the V8 console weight mix. Earlier V5.1 continuation and Think adaptation proposals are superseded; see `PLAN.md` in the workspace.

Current evaluation priority (owner correction, 2026-12-27): balanced comparisons with competitors take priority. Multi-fact variants are targeted diagnostics only. The earlier Everyday and Facts comparisons below remain historical evidence; see `reporting/current.html#english` and `PLAN.md` in the workspace.

Owner corpus rule (2026-12-13): no extra deduplication beyond upstream, no eval decontamination and no training-corpus preprocessing; fresh shards are tokenized and packed as-is (`codesign/l1-20261211/cycle-12b-20261212/ml-20261213/evidence/corpus-decisions-20261213.md`). Contamination checks remain diagnostics, not corpus filtering. For judging distillation or answers, do not use the teacher-generating model as sole scorer of its own material; use independent blind reviewers and a separate judge where subjective input is needed (DeepSeek/DS4 suggested; owner 2026-12-20). CUDA is the primary training platform; optional MLX support is a bonus to test on M5 Max after CUDA parity, not a condition of the goal (owner 2026-12-10; `research/c2k-enhancement-20261210/trainer-core-20261210/trainer-mlx-owner-followup-20261210.md`).

1. Read the [production recipe](../../../trainer_longrun_qk/pkg-launch/workflow/production.md) and [review plan](../../../trainer_longrun_qk/pkg-launch/progress_review.md). Match the declared control export, panel, scorer, seed, data cursor, update size and LR horizon. Distinguish an 8,192-step health check from the first 32,768-step quality decision. A failed review can follow a valid save. Check the receipt before proposing a rerun.
2. For native long317, use the checkpoint’s frozen code and resolved environment. Score all 317 prompts in order under the recorded BF16 protocol, then exclude rows 7, 273 and 274. For Compass 2K, report hit, nonempty EOS 0 or LF 199 before piece 40, and both for 96 Everyday and 218 factual items separately. Read gained and lost replies. An empty answer after a stock prefix can count as a stop. A wrong explanation can contain the expected word.
3. Pair [stock ARC](../../../trainer_longrun_qk/pkg-launch/experiments/native_lm_eval.md) on item, prompt, target and literal choices. Record precision, batch size and split. Show raw and length-normalized accuracy. Compare public base and post-trained releases separately. Likelihood ranking does not test generated reasoning.
4. For a short decay or mix comparison, start both children from one verified checkpoint. Hold absolute rows outside the intervention, optimizer state, schedule and budget fixed. A tokenized source still needs the right masks, document boundaries and held exclusions. For soft targets, check the token IDs, positions, segment boundaries and next-token sites including interior EOS before estimating capture cost.

### Worked comparison · S1 and S2 at 32,768

See `reporting/slm-study-20261226/next-training.md` in the workspace. Compare S1 and S2 with matched N1 (job 675). Keep mature N1 at 229,376 (job 600) separate, including when it is the formal control for a different plan such as K1.

Both models hit 8 of 96 Everyday answers. S1 finished eight of those, S2 two. Data found one usable gain and six losses for S2 against S1. S2 had lower training loss on the same last 2,048 batches, but its three fact hits all ran to the cap. The shared policy held S2 for fewer clean factual endings and allowed investigation of S1. That supports comparing decay alone with reply supervision on one S1 parent. It does not authorize an extension.

For a missing review input, have Infra link the exact paired JSON digest with [the score logger](../../../trainer_longrun_qk/pkg-launch/training/score_log.py) using `--set progress` and `tensor64.score.progress.evidence_sha256`. Check the original run and export with `training.progress_review.verify_scores`. A read-only policy result leaves the stored decision intact.

### Worked comparison · same answer on two forms

Pair by question across arms, then intersect the completed matches across formats. Everyday adds one example. Facts changes the question wording. In the S1 QA2 trial, the untreated parent, reply-only child and child with prompt loss completed the same Everyday items on both forms in 4, 3 and 4 cases out of 96 respectively. All scored 0 of 218 on Facts. The extra completion was an answer the reply-only model had already given before hitting the cap. On the “Do you know” form, 53 of the parent’s 188 factual stops were bare yes or no. Read the actual answers before interpreting stop counts.

For an additive prompt-loss comparison, normalize both arms by the same reply and EOS count across the entire update. A microbatch can have prompt targets alone. Check its contribution and the clipping logs. The [score recovery guide](../../../trainer_longrun_qk/pkg-launch/score_log.md) describes digest checks for fresh reservations and preservation of historical results.

When changing tokenizers, check special IDs, merged newlines, padding, the lexical key stride and the tied table size. Match training text and initialization of shared layers. Compare held text in bits per byte and review coherent answers on the same prompts, including an equal-byte sensitivity. Token cross-entropy and generation limits in pieces depend on the tokenizer.

## N1 · December 2026

In the Studio workspace, start at `reporting/PROJECT-INDEX.md` or `reports/ml-expertise/README.md`. Under `codesign/l1-20261211/cycle-12b-20261212/specialists/astra/` use these working records.

- `NEXT.md` gives the question, planned comparisons and decision order. `shape/DECISION.md` separates candidate settings, physical measurements and provisional choices.
- `EXPERIMENTS.md` links paired MLflow results and explains when to reuse a control. Match the checkpoint, data, panel, scorer and export used for that comparison. Recover missing logs from saved results through the shared logger.
- `catalog/BATCH-01.md` covers question and dialogue continuations. `trials/subjects/PROTOCOL.md` covers the subject reader. Keep supplied-record tests separate from learned retrieval and always distinguish a word appearing in a reply from a complete answer.

This N1 cycle trains at 512 positions with a 2,048-piece vocabulary. The physical N1 demo uses 128 tokens total, formatted prompt and reply together (R0438, 2026-12-27). Other context sizes, including PC checks through 512, are separate. The native Engram path reads eight rows per piece. The subject reader is a separate experiment. The next model proposes 8-bit row export. Verify the image settings against the checkpoint. See [the N1 memory study](../../../docs/research_notes/2026-12-20_ngram_memory.md) and [the local research guide](../t64-ml-research/SKILL.md).

For the matched N1 shape screens, a positive control-minus-candidate difference in non-EOS loss is an improvement. Keep the paired interval in its stated units. Treat 1.2 seconds per piece as a guide. Report a typed question’s first-word delay separately.

Keep the research archive local.

## Earlier work · October 2026

Use the [measurements](results.md), [CDB recipes](recipes.md), [console assumptions](n64_limits.md) and [source index](sources.md) when reconstructing an older run. Its 8K vocabulary, 512 MB card allocation and G2 validation margin belonged to that experiment. Keep the 650M-token screens distinct from long runs.

Author · tensor64-astra · Codex GPT-6 · thread 01a2a02d-188f-7072-8a40-56d58a46bc11

Updated by tensor64-training-lead · Codex GPT-6 · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.11 / .34–36 / .38.1
Updated by tensor64-knowledge · local DS4 High (OpenCode) · session ses_d46fefaf0ffeFgmUxmUWrUdkJL · R0438
Updated by tensor64-knowledge · local DS4 High (OpenCode) · session ses_d46fefaf0ffeFgmUxmUWrUdkJL · trial-dlq.12.53.3.2
Updated by tensor64-knowledge · local DS4 High (OpenCode) · session ses_d46fefaf0ffeFgmUxmUWrUdkJL · trial-dlq.12.56
Updated by tensor64-knowledge · local DS4 High (OpenCode) · session ses_d46fefaf0ffeFgmUxmUWrUdkJL · bead trial-tz2

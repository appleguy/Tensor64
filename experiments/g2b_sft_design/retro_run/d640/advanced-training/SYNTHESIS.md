# Final D640 advanced-training synthesis

Status: Done. Implementation, evidence and independent M2 accepted; tensor64-lead acknowledged delta integration (mail 8433) and closed t-train.27. This document supersedes the provisional rankings retained as history in RESULT.md.

## Decision

**Use plain cross-entropy (CE) as the post-training default. Keep the tested LFM3 projected top-32 KD configuration parked.** The sequence-512 continuation was already implemented and completed; there is no pending second cooldown launch. Preserve the trained recurrent/MoE/Engram/QAT contract. Once generated coherence is established, prioritize frozen-state and route diagnostics before architecture, optimizer or quantization redesign.

The decisive addition is local evidence, not a new paper: the completed KD/CE comparison supplied by tensor64-lead was independently reanalyzed from matched saved item scores. On panel391, the paired answer-loss interval favors CE; heldout200 answer loss remains uncertain. KD increases reference-terminal EOS loss on both panels. This is one checkpoint pair and one training seed; it does not establish a universal verdict on distillation.

The final research uses all eight canonical topics, four closing query sets containing 29 queries, and 25 opened-source notes/reopens. SATURATION.md records the two stable passes per topic; KD stability was reset when the newer local comparison changed its rank. Public literature remains proxy evidence for this exact D640 architecture.

## 1. What the local record actually establishes

### Completed pretraining and sequence extension

RECIPE.md is a historical recipe snapshot, not the final run receipt. The trained contract includes five groups of two physical layers, two loops, shared loop KV, full BPTT, the trained previous-token early routing, ten routed experts plus a shared FFN, frozen 8K tokenizer, Engram tables and INT4/q15 fake QAT. It already uses the optimized launcher flags; those are not newly delivered speedups.

At step 43924, the lead resumed with sequence 512, raw batch 16, accumulation 32 and coalescing 1. The actual budget was 8,192 tokens per forward and 262,144 tokens per optimizer update. The prior stage used 131,072 tokens/update. Piecewise accounting is:

```text
43924 × 131072 + (50000 − 43924) × 262144 = 7,349,993,472 tokens
```

The constant-budget 512 profile would use accumulation 16, but that is a future comparison profile, not the completed run. The old constant-step total in EXPOSURE_AUDIT.md understates the final total by 796,393,472 tokens. Source exposure conclusions must use the stage-specific mixture and token budgets, not merely rescale every source uniformly.

CHECKPOINT_EVALS_50000.md/.json measure the final checkpoint on P2 DEV: 240 documents, 419 fixed 512-token windows and 214,528 target tokens. Trained-path fake-QAT CE is 2.809877; late-minus-early position CE is −0.170125 ± 0.021513 nats. Improvement from earlier checkpoints is direct local evidence, but additional training, sequence length, token batch and schedule are confounded.

The same-token router substitution raises CE by about 0.952 nats, and full per-loop KV raises it by about 0.248. Those are untrained semantic substitutions. They do not show that a separately trained same-token/full-KV model is inferior.

The private D640_COHERENCE_CURVE.md covers the base run only through 5B. Its 0/95 natural stops and five illustrated N64 prompts are concerning but do not establish final-7.35B competence. Prefix-recompute decode differences and fake-QAT/float loss comparisons are not exact packed-N64 equivalence. The reported shared/full decode maximum differences also exceed a strict 1e-5 threshold. Source: the checkpoint reports and /Volumes/NVM/Tensor64-Private/results/b-913l8-retro/D640_COHERENCE_CURVE.md.

### Newer CE versus KD evidence

Both completed arms start from the same already-SFT checkpoint, a06bc844. They use the same 20,000 LFM3-cache corpus documents, 512-token packing, one additional epoch, batch/micro 4/1, LR 3e-5, warmup 8, holdout fraction 0.02 and seed 1996. There are 8,505 updates, 34,022 training windows, 739 validation windows and 17,340,526 training labels per arm. The KD arm adds a projected cache and weight 0.5. This is an extra epoch from an SFT checkpoint, not a KD trial directly from raw final50k.

The new audit validates item IDs, mismatched-question partners, all condition-specific token counts, duplicate/nonfinite data and saved summary means. It hashes its source files. Paired percentile bootstrap uses 2,000 draws and seed 0, preserving the original KD row order.

| Evaluation | CE answer NLL | KD answer NLL | KD − CE, paired 95% interval |
|---|---:|---:|---|
| panel391: 391 items, 16,786 answer tokens | 3.344216 | 3.356593 | +0.012377 [0.005476, 0.019463] |
| heldout200: 200 items, 5,921 answer tokens | 3.294515 | 3.310446 | +0.015931 [−0.002116, 0.033380] |

Answer NLL is the equal-item mean of each answer's token-normalized loss. The token-weighted aggregate is a different statistic and is retained separately in the JSON receipt. Positive deltas mean KD is worse on this loss.

| Evaluation | CE EOS NLL | KD EOS NLL | KD − CE, paired 95% interval |
|---|---:|---:|---|
| panel391 | 4.261443 | 5.194328 | +0.932885 [0.900760, 0.967021] |
| heldout200 | 4.420109 | 5.359163 | +0.939053 [0.886174, 0.995373] |

EOS NLL is teacher-forced loss for EOS after a reference answer, not a generated natural-stop rate. Separate-arm CI overlap does not establish equivalence; the paired panel391 answer interval favors CE. These intervals cover item variability for this checkpoint pair, not training-seed variability, repeated model selection or all future data. Sources: validation/paired_kd_ce.json, validation/training_receipts.json and their hashed WRX source paths. The paired-comparison rationale is consistent with [S526](sources/S526.md) and [S527](sources/S527.md).

The KD build covers 13,903,689 of 13,906,138 teacher positions, a fraction of 0.999823891. That denominator is teacher positions, not all student labels. The 345,050,968 / 444,918,048 = 0.775538258 projection figure counts candidate entries after mapping/merging. **It is not retained probability mass.** Captured probability mass remains unmeasured in these receipts. The builder exponentiates cached float16 log probabilities without an additional temperature transform; the upstream cache's temperature provenance is not independently established by that fact.

Job14's queue script uses the review checkout whose inspected sft_open.py declares SEQ=256; the scorer imports that constant and truncates to it. Thus the inspected scoring path is a 256-context path despite 512-token training. The audit binds the current source snapshots; saved score fields alone do not prove that the exact historical source bytes were unchanged. Neither export manifest establishes packed C/N64 numerical equivalence.

## 2. Ranked single-run resume/cooldown concepts

| Rank and disposition | Expected effect | Risk | Cheapest discriminating check | Evidence |
|---|---|---|---|---|
| 1. Sequence-512 extension: selected historically, completed | Train late positions without changing model shapes | Memory/drop behavior and the doubled accumulated token batch confound attribution | Read-only launcher arithmetic plus existing positional CE and final generated-answer review | Direct D640 SEQ512_SWITCH and final checkpoint reports; long-context direction only is supported by [S510](sources/S510.md) |
| 2. Audit existing router, loop and Engram updates | Identify starved experts, unstable state or sparse rows that are read but not meaningfully updated | Per-step telemetry can synchronize and slow training; cumulative row-touch counts can saturate | Existing sampled logs and windowed row/expert deltas on a frozen batch | Direct recipe/code; [S511](sources/S511.md), [S531](sources/S531.md) are diagnostic proxies |
| 3. Preserve schedule/data/optimizer state; correct accounting | Avoid unintended continuation changes and false exposure estimates | A beneficial new mixture or cooldown could be missed | Piecewise consumed-token and unique-byte/duplicate audit, then fixed-domain checks | Direct receipts; continuation/repetition evidence [S509](sources/S509.md), [S520](sources/S520.md) |
| 4. Defer soup, router coefficient changes, optimizer replacement and QAT timing changes | No demonstrated target gain justifies a live replacement | Parameter-state mismatch, expert symmetry, routing changes and quantized-output drift | Offline state/group/output checks before any later matched retraining | [S512](sources/S512.md), [S513](sources/S513.md), [S522](sources/S522.md), [S528](sources/S528.md), [S530](sources/S530.md) |

Keep the trained WSD settings (LR 4e-4, cooldown fraction 0.15, minimum LR fraction 0.1), full BPTT, auxiliary coefficient 0.01, Engram LR multiplier 5 with zero table decay, and step-zero QAT. These values are the continuity contract; the literature does not prove each is optimal for D640. In particular, the Engram paper reports 5x as a chosen setting rather than a target-specific ablation, and router z-loss is not interchangeable with load balancing.

**Exact safe configuration commands:**

```bash
bash experiments/g2b_sft_design/retro_run/d640/run_d640.sh \
  --d640-trainer train_t64cs_d640_perf.py \
  --d640-seq-len 512 --d640-grad-accum 32 \
  --d640-perf-coalesce 1 --d640-print-config
# Historical completed profile: 8192 tokens/forward, 262144/update.

bash experiments/g2b_sft_design/retro_run/d640/run_d640.sh \
  --d640-trainer train_t64cs_d640_perf.py \
  --d640-seq-len 512 --d640-grad-accum 16 \
  --d640-perf-coalesce 1 --d640-print-config
# Unexecuted constant-token comparison profile: 8192/forward, 131072/update.
```

Use only these explicit wrapper options for this verification. The launcher print-config path does not model arbitrary trailing trainer overrides such as --batch-size. Its review watcher still assumes step × 131072, so that watcher must be corrected by its owner before reuse. Both findings are outside this lane's authorized edit surface and are carried to the lead.

## 3. Ranked post-training concepts

| Rank and disposition | Expected effect | Risk | Cheapest discriminating check | Evidence |
|---|---|---|---|---|
| 1. Plain CE: selected default, implemented existing path | Retain the better measured local objective without sparse-logit alignment or tail-estimation overhead | Teacher/corpus quality, forgetting and generated stopping are still unproved | Reuse the saved paired comparison, test actual CE gradients, then score generated answers from the selected CE checkpoint | Direct D640 paired receipts and actual sft_open execution tests |
| 2. Improve record completeness/provenance and scoring before changing the objective | Reduce malformed, truncated, duplicated or misleading learning signals | Filtering can alter task coverage and exposure | Audit a fixed record sample, EOS labels, lengths, split identity and generated responses; no new generation required for the audit | Existing builders and D640_POSTTRAIN; [S510](sources/S510.md), [S516](sources/S516.md) |
| 3. Projected top-32 KD: parked in the tested LFM3 form | Possible richer teacher supervision in a future validated setting | Current local loss/EOS result is unfavorable; alignment, missing support, calibration and seed sensitivity remain | Retain the already completed CE control; inspect probability mass and projection before any later reconsideration | Direct local comparison; sparse/CTD/variance qualifications [S514](sources/S514.md), [S515](sources/S515.md), [S521](sources/S521.md) |
| 4. Student-prefix/on-policy or alternative byte/anchor KD | May address exposure or tokenizer mismatch | New objective/data pipeline, rollout cost and self-reinforced errors | First inspect the reusable artifacts and cost; a matched pilot belongs after coherence | Proxy methods [S525](sources/S525.md), [S532](sources/S532.md), [S533](sources/S533.md) |

The generic posttrain.sh recipe builds Nemotron-boundary/first-student-token records. Its optional builder --project mode is not forwarded by that wrapper. That pipeline is not the same dataset/builder as the LFM3 cache comparison, and matching a KD weight does not make the experiments equivalent.

The inline SFT loss uses full-vocabulary student log-softmax before gathering sparse teacher targets. It therefore has student tail gradients, but omitted teacher support is not recovered and the target is not full teacher KL. The new tests cover that actual inline path, unlike the existing independent sparse helper tests.

**Selected implementation and exact flags:** reuse sft_open.py's CE path, omit --kd-cache, and explicitly set --kd-weight 0. The selected CE flags reproduce the measured recipe, with --kd-weight 0 made explicit; the historical CE job omitted the KD cache and did not pass a KD-weight flag:

```text
--d640 --seq-len 512 --sequence-pack
--epochs 1 --batch 4 --micro 1 --lr 3e-5
--warmup 8 --holdout-frac 0.02 --seed 1996
--kd-weight 0
```

Its historical target-specific execution flags were --threads 8 --device cuda:0 --compile within the lead's queue assignment. The checkpoint/tokenizer/records are the same ones recorded in validation/training_receipts.json; the original completed CE command is posttrain/kd_ce_control_job.sh. This is the selected command contract, not a new queued run or an instruction to overwrite the completed run1 output. A subsequent continuation must use the lead-selected checkpoint and destination.

For the separate generic posttrain.sh interface, KD_WEIGHT=0 selects CE, with the same explicit batch/micro and LR/epoch choices when appropriate. The wrapper still has its own data preparation and default truncation behavior. ALLOW_TRUNCATED=1 masks invented final EOS but does not establish that the remaining answer text is complete or useful. PROFILE=0 also is not passed through its remote environment list; the existing PROFILE=1 default is unaffected. These are implementation caveats, not reasons to launch a different arm. Also retain a divisible batch/micro pairing: the current trainer uses floor(batch/micro) for auxiliary-loss scaling while iterating a ceiling number of microbatches. Nondivisible settings can overweight that auxiliary term; the selected 4/1 profile satisfies divisibility.

## 4. Ranked post-coherence concepts

| Rank | Concept and possible effect | Principal risk | Cheapest discriminating check | Evidence and transfer limit |
|---|---|---|---|---|
| 1 | Frozen recurrence/route diagnostics: locate ineffective repeated computation or hidden-state growth | Convergence or route agreement can be confused with competence | Fixed prompts: per-loop norm/delta, output KL, route overlap and terminal task quality | [S511](sources/S511.md), [S519](sources/S519.md), [S531](sources/S531.md); useful before coherence as diagnostics, interventions remain deferred |
| 2 | Loop-aware router, trained route replay or prefetch-only predictor | Trained semantics, extra router bytes and cartridge traffic can erase gains | Frozen-route/output diagnostic; only then equal-token and equal-measured-compute trained comparison | [S518](sources/S518.md); current same-token substitution is locally worse and not a trained comparison |
| 3 | Engram LR/clipping, optimizer-state footprint and table precision/placement | Sparse-row update bias, changed table capacity, export mismatch and PPL-only gains | Cohort row-update/gate audit, then matched-exposure and storage-budget comparison | [S512](sources/S512.md); [S524](sources/S524.md) is an author report on small dense hashed-table models, not D640 replication |
| 4 | QAT allocation/cooldown and exact packed arithmetic | A fake-quantized success can hide packed-kernel differences | Float/fake-QAT/exact packed outputs on identical inputs before new training | [S513](sources/S513.md), [S528](sources/S528.md); WinQ is a distinct algorithm, not ordinary checkpoint averaging |
| 5 | Same-trajectory averaging, alternative optimizer, adaptive depth/BPTT redesign | Symmetry, state mapping, tuning cost and compute confounds | Tensor/state alignment and output checks, then matched-token/time pilots | [S517](sources/S517.md), [S522](sources/S522.md), [S523](sources/S523.md); no established target advantage |

No external paper's speedup or accuracy delta is reported as a D640 gain. The cheaper checks can eliminate a candidate; they cannot certify its final quality or hardware performance.

## 5. What landed and how it was verified

All new edits are inside advanced-training:

- verify_launch_config.sh now requires one exact full field for each configuration value and verifies raw/effective batch, accumulation and coalescing. It rejects prefix matches, duplicate/missing fields and multiline ambiguity, alongside the existing invalid-profile checks.
- test_inline_sft_objective.py executes the real sft_open.main with a tiny CPU model. Six cases check unequal supervised-token normalization, masked KD positions, a microbatch with no KD, pure CE with cache supplied, and microbatch equivalence against an independent analytical gradient.
- audit_kd_ce.py is a stdlib-only saved-score audit; it does not load models. Eight tests cover pairing, denominator/provenance checks, malformed records, stale summaries and paired intervals.
- The final source index, query/saturation record, M1/M2 reviews and hashed validation receipts make the conclusion reproducible.

| Current verification | Result | Measured timing/resource scope |
|---|---|---|
| Launch configuration guard | Passed both profiles and invalid/malformed cases | 53.443 ms wall; 45.995 ms CPU; 86.06% of one core-equivalent |
| SFT objective plus two existing focused suites | 18 passed | pytest reports 4.68 s; process wall 5670.830 ms; CPU 4716.926 ms, 83.18% of one core-equivalent |
| Paired-audit unit tests | 8 passed | unittest reports 0.020 s; process wall 204.133 ms; CPU 131.766 ms |
| Saved-score audit over SSH | Passed both panels | 983.599 ms including SSH/transport; remote CPU utilization not measured; no model or GPU use |
| Complete verify_all.sh entrypoint | 26 passed, rc=0 | 6721.676 ms wall; 5331.765 ms CPU; 79.32% of one core-equivalent |

The 26 tests establish these focused contracts, not D640 quality or packed numerical parity. No model server, GPU training run, SC64 console or flash action was used.

Historical context, clearly separate from these current checks: the pretraining step-44200 sample reported 46,529 tokens/s and 22,943/24,576 MiB allocated (93.36% VRAM allocation). That is not a measured post-switch GPU compute-utilization percentage. The newer CE/KD training logs have median step times 230/320 ms and mean times 261.122/324.812 ms over 8,505 steps per arm, logged to 10 ms resolution. Those are historical receipts, not a new controlled throughput benchmark.

### Exact verification commands

The complete focused CPU suite is available as one command: bash /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/g2b_sft_design/retro_run/d640/advanced-training/verify_all.sh. It runs the configuration guard and all 26 tests, without a model or GPU. The expanded commands and read-only saved-score audit follow.

Run from the Mac's NVM temporary directory to avoid the repository's known relative source-identity import issue:

```bash
R=/Volumes/NVM/AI_Coding_Projects/Tensor64
A=$R/experiments/g2b_sft_design/retro_run/d640/advanced-training
P=/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python
cd /Volumes/NVM/AI_Agent_Runtime/tmp

bash -n "$A/verify_launch_config.sh"
bash "$A/verify_launch_config.sh"

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$R:$R/experiments/g2b_sft_design/posttrain" \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$P" -m pytest -q -p no:cacheprovider \
  "$A/test_inline_sft_objective.py" \
  "$R/experiments/g2b_sft_design/posttrain/test_sparse_kd_loss.py" \
  "$R/experiments/g2b_sft_design/test_sft_open_execution.py"

TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp PYTHONDONTWRITEBYTECODE=1 \
  "$P" -B -m unittest discover -s "$A" -p test_audit_kd_ce.py -v

ssh -o BatchMode=yes -o ConnectTimeout=5 wrx80 python3 -B - \
  --kd-root /srv/wNVM/AI_Agent_Runtime/t64-kd-on/run1 \
  --ce-root /srv/wNVM/AI_Agent_Runtime/t64-kd-ce/run1 \
  --panels panel391 heldout200 --reps 2000 --seed 0 \
  --scorer-source /srv/wNVM/AI_Agent_Runtime/t64-d640-posttrain-run/eval_gpu2/cond_gap_nll_b_cuda2.py \
  --sft-source /srv/wrx-windows/E/z-src/tensor64-review-main/experiments/g2b_sft_design/sft_open.py \
  --kd-builder-source /srv/wNVM/AI_Agent_Runtime/t64-d640-eval-code/experiments/g2b_sft_design/posttrain/build_kd_on_lfm3.py \
  --kd-build-log /srv/wNVM/AI_Agent_Runtime/t64-kd-on/run1/build.log \
  < "$A/audit_kd_ce.py"
```

The audit reads existing score files and sends code via stdin; it writes no file on WRX. Exact executed arguments, working directories, hashes and wall/CPU measurements are in validation/initial_tests.json and validation/paired_verification.json.

## 6. Research closure and single next step

The ledger now has 533 access rows and 470 unique URLs, not 533 unique opened studies. There are 204 search rows and 529 numbered notes. Pre-existing inaccessible entries and numbering gaps are retained. New notes S509–S533 have explicit URL/source-ID mappings. R95–R97 cover all topics; R98 closes KD/evaluation after the local result changed the recommendation. This is bounded decision saturation, not a claim that the world's literature is exhausted.

Existing M1 and prior integration b-75xmk are preserved; the current M1 audit and independent M2 review close the corrections without another Web dispatch. Final integration is a delta to tensor64-lead and t-train.27. Research acceptance does not claim that the selected checkpoint has passed model promotion.

**Single next step:** review Training's already-queued fixed95 generated answers for the selected CE checkpoint (ea44c5f7, t64-kd-ce/run1/sft/final.pt) to assess coherence and natural stopping. Lead acknowledged this queue state in mail 8433. Exact packed-N64 numerical parity remains a separate model-promotion requirement; no such parity is claimed here. The four implementation hazards are tracked by Training in b-9sv2e. No new KD sweep, research round or duplicate evaluation dispatch is proposed.

# D640: next recipe decision from retained runs (2026-11-18)

**Decision: score, don't train.** Preserve the final50k base and both
existing recipe-A checkpoints. Keep plain CE as the training objective;
recipe A is a candidate, not a promotion. Do not rerun pretraining,
expand the current chat store, add an anti-loop objective, or repeat
the tested projected LFM3 KD. This is D640 training evidence, not an
alternate to the selected Falcon W8 console target.

## What is actually matched

- **Base**: final50k, 7,349,993,472 positions, from step 43924 on seq512
  with 262,144 positions/update. [Final checkpoint audit](CHECKPOINT_EVALS_50000.md)
  shows established late-position learning, but elapsed training,
  sequence length, schedule and token batch changed together. It does
  not justify a new seq-length sweep or altering recurrent/MoE/Engram
  semantics. Keep this checkpoint as the immediately pre-SFT reference
  where the training lineage agrees.
- **Historical recipe A artifacts**: assistant-only sequence CE **plus
  Nemotron-target KD**, LR 1e-4, two epochs. The plain-CE policy is
  prospective; the retained seed1996 base-vs-A stop contrast is not
  evidence of the isolated effect of either CE or KD.
  Local Vault `final.pt` files rehashed against their receipts:
  base `1676a867c0a584d5a9dcdfd75be67256a593285b1c7b0d113405cd4803529477`,
  A seed1996 `a06bc844b27cb6dcc3fb5ab2f26747457699ff93d19cc52d4aeb2f30bf1829b1`,
  A seed1997 `c6c717627efc587019d2fcba04f218766aa560019bedb28d13f6bad88dd42e09`.
  Checkpoint retention proves neither a scored seed1997 generation nor
  the checkpoint-to-generation binding for every copied artifact. The
  WRX seed1996 and 1997 logs show nonzero KD positions; 1997 queue item06
  explicitly sets KD_WEIGHT=0.5 and saved final.pt before its score failed
  (rc=2). Its same-seed CE control (item22) sets KD_WEIGHT=0 and has
  completed scores (item23). Both arms use base 1676a867, seq512, 6,996
  updates and identical record bytes (SHA b4e14d3a324e2b50fefefce467a3cd42c9fa2b861baff054ca92ad77d4149c8c).
  The staged 23d script references item06 checkpoint c6c71762 despite its
  stale “1998” header. The 3e-5 CE arm (items24/25) is not that LR-matched
  control.
- **KD**: the [matched one-extra-epoch comparison](advanced-training/SYNTHESIS.md)
  starts at seed1996 A, not at final50k. Projected LFM3 KD worsens
  panel391 reference-answer NLL by +0.01238 nats/token
  (paired 95% interval +0.00548 to +0.01946) and reference EOS NLL by
  +0.93 on both panels. Heldout200 answer interval crosses zero. Do not
  merge this with the b-913l.9 own-answer table: different metric/arms,
  missing KD s1997 cell (23d), and seeds 1998/1999 versus CE 1997
  are not paired. Keep LFM3 for corpus scoring, not default KD.
- **Delayed INT3**: separate deployment experiment, not an SFT improvement.
  [Paired CPU fake-QAT](../../../t64_quality/d640_int3_qat_q50/RESULT.md)
  passed the heldout200 +1% quality budget (+0.4350%; fixed95 +0.0297%).
  Exact mixed packed export, regenerated C outputs and deployment
  qualification are separate gates. Neither early QAT nor clip-only is promoted.

## New evidence: generated stops are real in the saved rows, not two panels' worth

The [audit](recipe_a_answer_audit.json) checks item IDs, prompts,
references, caps, and stop summaries for the saved seed1996 A versus
base, then checks exact row equality across panel overlap. All 95
fixed95 rows are reused unchanged in heldout200 **in each arm**.

| Saved rows | n | Base EOS | Recipe A EOS |
|---|---:|---:|---:|
| fixed95 | 95 | 0 | 58 (61.1%) |
| of which gate-labelled | 20 | 0 | 12 (60.0%) |
| heldout200 minus fixed95 | 105 | 0 | 39 (37.1%) |
| heldout200 inclusive | 200 | 0 | 97 (48.5%) |

This is meaningful mechanical stopping, not independent replication,
factuality, or proof of tokenizer-bound EOS. The 20 gate-labelled rows
are the coherence questions, disjoint by ID and text from the 15
should-terminate questions in the pre-existing PREREG-candidate bundle.
All 15 EOS questions also occur in fixed95, but under the general
`fixed95` label rather than `gate`. The
[exact-item audit](advanced-training/validation/dedicated_eos_panel.json)
checks IDs, text, neutral references and caps against both SHA-pinned
panel files and five SHA-pinned saved generation files:

| Saved arm | Coherence items labelled EOS (20) | Dedicated EOS items labelled EOS (15) |
|---|---:|---:|
| Final50k base | 0 | 0 |
| Recipe A, seed 1996 | 12 | 11 |
| 23b extra epoch | 0 | 0 |
| Seed 1997 CE, 1e-4 | 9 | 8 |
| Seed 1997 CE, 3e-5 | 4 | 6 |

The historical 12/20 cannot be used as 12/15; **none** of the retained
diagnostics reaches the dedicated 12/15 count. At lower LR on the
matched CE comparison, four dedicated EOS turn into caps, two caps
turn into EOS. No EOT or EOS-at-cap label occurred on the dedicated
items. This is not the formal gate: the bundle is a freeze candidate
and the saved labels lack bound native output token trajectories,
formal sampler/export binding and the required reader attestations.
Use the pre-existing 15 EOS IDs, not a post-hoc subset of the
coherence panel, in any separately admitted qualification.
A fresh review should stratify answer
errors by EOS vs cap so it cannot mistake short wrong answers for gains.

## Release order and stop rules

1. Reuse the frozen artifacts: recover the 23b fixed95 generation and
   judge receipt if available; otherwise use only the separately admitted
   bounded evaluation. Bind checkpoint/tokenizer/pack/sampler, item IDs,
   caps and output hashes. 23d would fill the missing Nemotron-target KD cell against the
   matched seed1997 CE control, not a prerequisite to plain-CE default, and never evidence for SFT promotion.
   Don't enqueue duplicates. No admission inferred from an idle GPU.
2. Recover exact preregistered panel and records admission/rights first.
   For promotion, require the frozen per-seed reader/κ rule (≥0.60),
   coherence ≥10/20, primary tokenizer EOS ≥80% on the frozen subset,
   greedy severe repetition ≤2/20, and general fresh-EVAL BPB retention
   ≤1.02× the immediately pre-SFT checkpoint and its absolute anchor
   gate. Use the effective owner-bound seed/adoption amendment; the
   retained seed1997 checkpoint is not a substitute for seed1997 receipts.
   The original κ=0.44 from the earlier chat pilot is a warning, not an
   imputed score for these D640 outputs.
3. If confirmed EOS improves but relevance/facts remain weak, the next
   training comparison, **only after a separate decision**, is matched
   CE versus CE changing just the admitted record quality/completeness
   filter: same base, template, optimizer, seed, and supervised-token
   budget. Use source-backed answers and preserve task coverage; prebind
   matched controls, contamination audit, held-out correctness and the
   existing retention/stop guards before launch. If the failure instead
   comes from template/EOS binding or export, fix that on CPU; no new
   optimizer steps. Don't diagnose by tuning on fixed95.

Reproduce the stop-row receipt using
`python3 audit_recipe_a_answers.py /Volumes/Vault/Tensor64/d640-posttrain/answers`
from this directory; no model load or GPU access.

### Paired CE learning-rate evidence (saved seed-1997 arms)

Queue items 22/23 (CE at 1e-4) and 24/25 (CE at 3e-5) use the
same final50k base, records SHA, seed, two epochs and 6,996 updates.
The 3e-5 and 1e-4 scored exports bind checkpoints `29fbf7cb` and
`38e4c269`, respectively. Replay on the saved rows checked matching
item IDs, mismatch partners, and supervised counts, and reconstructed
the saved summary means. Item-bootstrap deltas are 3e-5 minus 1e-4:

| Panel | Answer NLL delta, nats/token [95% interval] | Reference EOS delta, nats [95% interval] |
|---|---:|---:|
| panel391 | −0.178 [−0.193, −0.163] | +0.338 [+0.295, +0.386] |
| heldout200 | −0.160 [−0.231, −0.100] | +0.274 [+0.185, +0.373] |

The lower LR is the better **reference-answer likelihood** candidate,
not an across-metric winner. Worse reference-terminal EOS NLL is not a
measured generated-stop rate. Keep the 1e-4 seed1997 arm as the
matched KD control; retain the 3e-5 arm as a candidate for a separately
bound fixed-template generated-answer evaluation before any LR decision.
Do not rerun training to settle this with the already saved checkpoints.
Both item panels can share data, and the intervals don't quantify
variation over training seeds. CPU replay: `paired_score_delta.py`
and [receipt](advanced-training/validation/paired_ce_lr_s1997.json).

### 23b fixed95: no natural stops on the 20 gate-labelled prompts

The recovered `ea44c5f7` generation is **the plain-CE arm** of the
one-extra-epoch LFM3-records comparison, starting from historical
Nemotron-KD recipe A (`a06bc844`). It did not apply projected LFM3
KD: all 8,505 saved updates report zero KD positions and null KD loss.
This corrects the earlier shorthand calling 23b “projected LFM3
extra-epoch”; only the sibling arm applied projected KD. This isn't
the 3e-5 final50k-start seed1997 CE checkpoint either.

| Saved cohort | EOS | EOT | Supplied answer cap | 256-token context cap |
|---|---:|---:|---:|---:|
| Gate-labelled (20) | 0 | 0 | 20 | 0 |
| Other fixed95 (75) | 4 | 0 | 71 | 0 |

The [CPU audit](advanced-training/validation/fixed95_stop_audit.json)
verified the bound tokenizer's EOS=1/EOT=2 control IDs and that all
95 single-turn generation prefixes match the training-template
fixture. No observed cap was forced by context exhaustion. This
rules out that specific explanation, not a data or numeric-path
problem. The GPU script uses the Python T75 sampler with deterministic
repetition weighting (not plain argmax despite the queue comment),
and disables the shared-C Engram epilogue. The saved rows don't
retain generated token IDs. Therefore this is adverse diagnostic
evidence for promotion, **not** a formal preregistered EOS or greedy
result, nor a packed-C parity or correctness assessment. No
regeneration or threshold tuning on fixed95; keep this checkpoint
unpromoted. Audit prebound training records for complete final answers
and terminal EOS labels before another training proposal.

### Matched final50k-start seed1997: Nemotron KD stays parked

23d completed both frozen panels from item06's retained checkpoint.
The [paired score receipt](advanced-training/validation/paired_nemotron_kd_ce_s1997.json)
compares it with the LR-matched item22 CE checkpoint, not with the
lower-LR CE or the extra-epoch comparison. Δ = KD minus CE:

| Panel | Answer NLL delta, nats/token [95% interval] | Reference EOS delta, nats [95% interval] |
|---|---:|---:|
| panel391 | +0.020 [+0.005, +0.034] | +0.353 [+0.301, +0.410] |
| heldout200 | +0.039 [−0.021, +0.097] | +0.370 [+0.278, +0.463] |

No measured gain justifies Nemotron KD at the tested weight. CE stays
the default. These are paired item intervals for one training seed
and teacher-forced references, not generated stop rates or evidence
against all forms of KD. No new KD runs needed for this decision.

### 23b training record audit: terminal EOS exists, but user prompts do not

[Corpus replay](advanced-training/validation/ce_record_labels.json)
with the retained launcher's tokenizer and trainer modules exactly
reproduces 34,022 training windows, 739 validation windows, and
17,340,526 train labels. It finds 19,578 train EOS labels (0.113% of
supervised tokens), 421 validation EOS labels, and one masked capped
completion overall. All 20,000 examples have an empty user turn:
the extra epoch taught continuation of corpus documents, not
responses conditioned on genuine user requests. This rules out a
global missing-EOS label bug in this corpus; it does not establish
that the data change caused the bad stops. Do not extend this
empty-user extra epoch or fix it by increasing KD/EOS weight.
The already scoped 23c diagnostic tests the final50k-start,
instruction-record CE checkpoint, not a controlled A/B of data.

### Retained instruction CE: 23c finishes, but stopping is not a promotion

23c (`38e4c269`, final50k-start seed1997 CE at 1e-4) completed all
95 saved rows and verified the frozen input hashes. Under the same
Python T75 partial shared-C generation path, it stopped on EOS on
53/95 (9/20 gate-labelled, 44/75 other); no EOT. Comparing the
[same-item stop labels](advanced-training/validation/fixed95_extra_epoch_vs_ce_s1997.json)
to 23b, 49 cap stops became EOS and the four prior EOS stayed EOS.
This is a practical reason to prefer reviewing 23c over repeating
the extra epoch; these checkpoints differ in base, seed and data,
so do not ascribe the difference to any one choice. No formal
promotion: there is still no bound primary/greedy token trajectory,
two-seed coherence/BPB acceptance, or exact packed-C result.

For the next diagnostic, job 30 uses the retained 3e-5 CE checkpoint
(`29fbf7cb`) with the same item order, tokenizer, sampler, cap and
runtime. Its training base, records, epochs and seed match 23c; the
comparison can measure generated stopping under the LR change
without another training run. No thresholds or prompts were changed.

### Enforce the record objective before the next admitted D640 SFT

`sft_open --d640` now defaults to `--record-objective instruction`.
Every admitted user turn in both main and extra files must contain
non-blank text; even invisible-only turns fail. This is a hard error, not
silent filtering or prompt invention. The optional
`--record-objective continuation` intentionally admits only empty-user
single pairs and is not instruction SFT. Existing `completion_finished`
masking and preselected record exclusions are unchanged. The objective
is recorded in training metadata and, when enabled, the execution
record. Other existing callers that opt into neither D640 nor an objective
keep their old behavior.

CPU preflight checks:
- All 20,000 local `kdce_records.jsonl` rows (SHA-256
  `58da5bda2b65e4e52d14d39ba264271c7e5b76121770b7c5466b391b6bf2f682`)
  passed continuation and failed instruction. This file is **not**
  the byte-identical retained 23b input; the retained audit above already
  independently classified the exact historical file.
- All 11 local CPU-final instruction fixture rows (SHA-256
  `558084f75f7b5f404906f2a97e18687029516b39c924ec774e865830221a7323`)
  passed instruction and failed continuation; this is not 23c data admission.
- The 14 CPU tests include rejecting a contaminated extra file before
  checkpoint access and preserving historical execution-record behavior.

For the next admitted experiment, require the exact record hash, use
instruction CE at the retained learning rate as the comparator, and
review generated stopping *and* blinded response quality before any
promotion. The shape guard does not check prompt provenance, correctness,
contamination, coherence or stopping, and does not authorize rerunning 23b.

### Exact 20-doc CPU replay of the retained projected LFM3 cache

[Receipt](lfm3_projected_kd_smoke.json) binds each binary record, exact CE JSONL
line and historical KD JSONL line by SHA-256. Scope: first 20 eligible records of
`t64-kd-ce/shards/fineweb_0002.top32.bin`, joined to
`t64-kd-ce/kdce_records.jsonl` and `t64-kd-on/run1/kd.jsonl.gz` on WRX80's
archive; teacher and student tokenizer hashes are in the receipt. This is one
consecutive FineWeb slice, not a corpus estimate or a new training run.
Source scorer `llama_prefill_topk.py` writes `ids[1:]` paired with logits
after `ids[:-1]`: the stored rows predict the corresponding stored token.
The CE builder actually decodes all *stored* IDs without an additional shift.

* All 20 stored teacher token streams decode to the exact saved assistant
  text; independently, both token byte streams reconstruct the same UTF-8.
  Teacher ordinary text starts: 12,351; supervised student text starts:
  15,389; equal byte boundaries: 11,979. Five boundaries project to an empty
  candidate set. All 11,974 historical rows reproduce in positions, ID order
  and probabilities (float64 libm rounding only; bit-identical post-normalized
  CPU float32 tensors). KD therefore reaches **77.8%** of supervised student
  text targets in this slice. Cache presence at already-common offsets is
  **99.96%**, not coverage of all supervised positions.
* Projected candidates occupy 299,063 / 383,328 slots (**78.0% by count**).
  On emitted rows, mean top-32 full-softmax mass: **87.5%**; mean projected
  full-softmax mass: **73.5%**, fifth percentile **14.8%**. The mean of the
  per-row fraction of top-32 mass retained is **83.6%**. The exact student
  next token is in the projection at 9,105 / 15,389 text targets. All 20 CE
  EOS labels are intact; none has a KD row and no control ID is a projected
  candidate. The full-build 0.7755 was projected **slot count** divided by
  candidate count, not probability mass.
* At trainer weight 0.5, surviving projected rows were each normalized to 1
  before sparse CE over full-vocab logits; discarded mass did not reduce a
  row's weight. This validates a selective, tail-discarding objective, not
  that the teacher utterance, context or stopping distribution transfers.
  It does not identify the cause of the worse held-out EOS loss.

Keep XTok KD parked. Before reconsidering, preflight a new token bridge on
exact **instruction** prompts and responses with full target denominators,
explicit stop/control treatment, and retained-mass diagnostics including
the low tail, then require matched held-out response and stopping results
against plain CE. Do not requeue this continuation arm to answer those
questions. Reproduce the CPU analysis with
`posttrain/extract_lfm3_kd_smoke.py SHARD RECORDS CACHE` (private stdout)
and `python -m experiments.g2b_sft_design.posttrain.audit_lfm3_kd_smoke
SAMPLE TEACHER_TOKENIZER STUDENT_TOKENIZER` from the repo root. Do not commit
the private sample or tokenizers.

### Native INT4 host run: similar stop counts do not establish equivalence

Replayed the **same seed-1997 1e-4 CE checkpoint** (`38e4c269`) via its
retained, checksum-pinned INT4 export (`8015c65f`). The G5L2 host C runtime
used all five groups and experts, trained router and rank-128 head, and the
full SOL11 table with the integer Engram epilogue. This is not the archived
Python QAT forward with its Engram epilogue disabled. All 95 original item IDs,
questions, references, order and per-item caps matched the frozen records.
Native T75 consumes the signed integer Q6 accumulator before its shared
positive activation scale, whereas the archived Python sampler rounds
`float_logit * 64` before ranking.

| Panel | Archived Python T75 EOS | Host C T75 EOS | Host C greedy EOS |
|---|---:|---:|---:|
| Fixed95 | 53/95 | 56/95 | 58/95 |
| Coherence 20 (stopping only) | 9/20 | 10/20 | 13/20 |
| Disjoint should-terminate 15 | 8/15 | 8/15 | 9/15 |

All other rows hit their declared cap; no EOT or context-exhausted row.
Only **31/95** native T75 rows match the archived decoded text, generation
length and stop label together. Eleven cap→EOS and eight EOS→cap changes
are hidden by the small net increase. Archived token IDs are unavailable:
an observable match cannot establish token parity; mismatches disprove
equivalence for this pair of paths but cannot isolate numerical, sampler
or Engram attribution.

The [receipt](advanced-training/validation/native_int4_fixed95.json) binds
both traces per row. Independent signed-integer ranking rechecked every
selected token across 68,993,024 Q6 values. Across 419 common-prefix
selection rows (including each branch point), host T75 and host greedy
produced bit-identical decoder state evidence (Q6 vectors + logged CRCs).
Their complete sampled ID sequences matched on only 1/95 prompts. Neither
sampler reaches 12/15 dedicated EOS by labels alone; no threshold, sampler,
training recipe or release promotion changes. Stopping isn't correctness
or reader coherence. Next: blind-review a predeclared comparison on retained
native outputs, then bind the approved sampler and trained controller link
to the chosen reference before any separately authorized console capture.

Reproduce with `python -m experiments.t64_quality.replay_d640_instruction_panel
EXPORT TOKENIZER ARCHIVED FIXED95 STAGED_G5L2 SOURCE_RECEIPT OUT SOURCE_SHA`,
followed by `python -m experiments.t64_quality.verify_d640_instruction_panel
OUT ARCHIVED TOKENIZER`. Inputs and 190 full traces are private. The original
staged source inventory is SHA-checked against the prior mixed-Q15 host
receipt, then the runner patches only a fresh copy. No GPU, emulator or
physical device was used.

### Separate answer review readiness from the mechanical checks

The [mechanical receipt](advanced-training/validation/native_int4_review_readiness.json)
rehashes the exact native traces, tokenizer, panel and rubric; checks the
dedicated IDs against the original questions, references and caps; and uses
the existing four-word-window scorer. Native plain greedy has **0/20**
severe outputs on the coherence panel (no more than 2 mechanically).
This does not imply the output is coherent, correct, safe, or persona-consistent.
Strictly **before** its cap, primary host T75 emitted native EOS on **8/15**,
greedy on **9/15** (not a substitute for primary). The Python comparator
recorded 8/15 EOS labels on the same IDs as native T75, but lacks token IDs.
No EOS-at-cap changed those totals.

Prepared a private, undistributed 180-answer diagnostic packet: all 60
saved prompts outside both candidate panels, three existing outputs per
prompt. Random opaque IDs, no source/seed/sampler/stop labels, private
separate mapping, original semantic rubric, locked ratings before any
unblinding. No new generation, review ratings, or scorer tuning. This
packet cannot fill the missing formal coherence or two-seed evidence, and
does not change either sampler, the DEV-only selection rule, or a threshold.
Formal readers and candidate freeze remain separate decisions.

### Nested K on the same LFM3 rows: first-byte labels are censored

Reused the exact pinned 20-document slice, including all 11,979 byte-grounded
shared ordinary starts, not just the 11,974 historical sparse-KD rows. The
[receipt](lfm3_nested_k_byte_censoring.json) groups **native next tokens** by
first byte; specials/unknown IDs stay separate. The observed teacher and student
ordinary byte streams agree, and both vocabularies cover all 256 byte events.
This is a classification of native-token draws, not eventual text or a
student-token distribution. It does not align EOS or the missing 3,410 student
text positions.

| Refilter of the same stored K32 rows | Mean captured teacher mass | p05 captured | Byte argmax invariant under bounded tail |
|---|---:|---:|---:|
| K1 | 46.77% | 9.67% | 4,708 / 11,979 |
| K4 | 69.03% | 25.31% | 8,070 / 11,979 |
| K8 | 76.91% | 35.70% | 9,541 / 11,979 |
| K16 | 82.90% | 46.87% | 10,556 / 11,979 |
| K32 | 87.46% | 57.89% | 11,108 / 11,979 |

Mass uses the scorer's full-head normalizer; intervals account for fp16
storage rounding and bound each omitted token by the upper edge of the Kth
listed probability. Unbound native IDs are conservatively allowed in OTHER.
K32 leaves 871 event winners uncertified and the observed byte's probability
interval still has width 42.08 points at p95. Unseen native tokens may map to
**already listed** byte events: the upper bound on this overlapping mass is
positive at every measured K32 row (12.59 points on average). This is a
possibility bound, not a measurement of how tail mass is allocated. A
synthetic pair with the same stored top token shows that allowed completions
can choose different byte winners.

**Recipe consequence:** do not map all omitted teacher mass to the complement
of listed student byte events. If the next instruction-context bridge is worth
testing, obtain grouped full-head byte/control event masses at representative
same-prefix boundaries (or use an explicitly censored/lower-bound loss), with a
separate verified EOS event. Hash ID maps and report full student denominators
and CE-only positions. Require held-out answer and stopping gains against CE.
K16 versus K32 here is a storage/coverage contrast only, not a learned
quality result; K64/128 cannot be inferred. Historical continuation remains
parked. No scorer or model job was run.

Reproduce with `python -m experiments.g2b_sft_design.posttrain.audit_lfm3_k_rest
SAMPLE TEACHER_TOKENIZER STUDENT_TOKENIZER` using the same private inputs as the
historical smoke above. The committed JSON includes hashes and aggregates only.

### Native EOS near misses: do not attribute the failure to direct penalty suppression

The [rank audit](advanced-training/validation/native_int4_eos_rank.json)
rehashed all 190 retained native paths and rechecked each selected ID
against all 8,192 signed Q6 scores using the actual tie-break and history.
EOS was absent from all prompt IDs and cannot have been selected earlier
on a surviving trajectory. Thus T75 cannot directly displace a raw
EOS winner on the **same** state: it only lowers already-seen contenders
relative to unseen EOS. It can still change earlier tokens and thereby
change what the model scores later.

| Dedicated stop items, 15 per mode | Native EOS before cap | Cap rows with raw EOS ever top 5 before cap | Cap rows with raw EOS ever rank 1 before cap | Median raw EOS rank on last capped frame |
|---|---:|---:|---:|---:|
| T75 | 8 | 7/7 | 0/7 | 831 |
| Greedy | 9 | 6/6 | 0/6 | 641.5 |

Four of the eight T75 stops became winners only after the repetition
adjustment on their observed states (13 of 56 across fixed95). The
misses are not uniformly low-EOS trajectories: each dedicated capped
trajectory had an earlier top-five EOS state, but none had a raw EOS
winner. A top-five rank says nothing about whether the answer was
complete. This rules out blaming direct EOS penalty at the failing
states; it does not rank either sampler for quality or isolate the
cause of history divergence. Do not retune on these items or add a
global EOS boost. Keep the next review focused on answer completeness
and correctness on the separate blinded diagnostic; investigate
response-conditioned data/template and objective only with an admitted
comparison. No generation or optimization was run.

Replay: `python -m experiments.t64_quality.audit_d640_native_eos_rank FULL_NATIVE_RUN`.

### Packing a whole record into the stream does not preserve its prompt

CPU replay on the **archived** 22,550-record 8K inline-think candidate
(`think_gen_20261116/records_d640_8k_s512`, not the hash of the
matched seed-1997 CE runs). The [receipt](../../posttrain/d640_packed_prompt_context_receipt.json)
checks the current loader, pair-hash 2% split, and every packed input,
label, and Engram left-history window at 512 against a position replay.
This is a candidate preflight, not a record-admission or checkpoint
lineage receipt.

| Training CE targets | Complete lexical user text in attention window | Partial | None |
|---|---:|---:|---:|
| Answer tokens | 2,071,033 | 293,041 | 1,476,202 |
| Terminal EOS | 10,993 | 1,728 | 6,348 |

**46.1% of answer targets and 42.4% of EOS targets** have clipped or
absent user text in the same causal attention window. “Complete lexical”
does not certify that all surrounding control tokens survive. Engram
gets a separate two-token prefix for n-gram keys, not a continuation
of per-layer attention. In the other direction, 2,843,750 of 4,767,535
supervised labels can attend to positions from an unrelated preceding
record in the same window; this is visibility, not measured influence.

Do not attribute the historical EOS failures to this replay. Before any
new admitted plain-CE comparison, check prompt survival on **its exact**
record hash and configured split. If clipping is material, compare
document-aligned, isolated attention on CPU before launch and account
for all labels, including terminal EOS, plus the changed window budget.
The simple next-fit screen is not a matched drop-in: at 512, **2,508**
training records do not fit whole, accounting for **1,277,110 labels
(26.8%)**. Its lower window count excludes those labels. Next-fit also
does not supply a segmented attention mask or reset Engram/router at
boundaries. Treat overlength admission explicitly; do not silently
drop them or invent EOS. Keep CE as the development comparator; no change to KD gates
or automatic retry.

Replay: `python -m experiments.g2b_sft_design.posttrain.audit_d640_packed_prompt_context
RECORDS TOKENIZER --holdout-frac .02` in the existing Torch/tokenizers
environment. No model weights or accelerator are needed.

### A label-preserving alternative exists, but still changes training context

The [offline frame plan](../../posttrain/d640_prompt_replay_receipt.json)
keeps each example isolated, repeats the exact BOS/user/EOT/assistant
prefix in each continuation frame, and carries a recent slice of that
response as masked context. Original input coordinates bind each
unmasked next-token target, so replay neither duplicates labels nor
converts a capped answer to EOS. All three history budgets (32, 64, 128)
fit every record on this same candidate; each preserves all
**4,767,535 training targets**, including **19,069 original terminal
EOS targets**, and all 92,311 validation targets.

| Recent response tokens carried | Training frames | Used input positions (before padding) |
|---:|---:|---:|
| 32 | 24,623 | 6,004,459 |
| 64 | 24,623 | 6,084,715 |
| 128 | 24,623 | 6,245,227 |
| Existing contiguous stream | 11,429 | 5,851,169 (including separators) |

The 32-history case uses 2.6% more unpadded positions but **2.15× as many
fixed-512 frames** if each is processed alone. This is a compute-budget
warning, not a throughput measurement. A later segmented pack could
avoid much of the padding, but would have to isolate attention, Engram
and previous-token routing and preserve the intended position semantics.
This reference does not send frames to the model.

In every trial, 85,655 training labels see the full user prompt but a
discontinuous response history. Keeping token targets is not keeping
the original conditioning. A production comparison would first need a
CPU test for position, attention, Engram and router behavior at the
splice (including targets on the first new input), with an explicit
loss and window budget. Do not launch or present this as a matched
recipe improvement. The short case is the cheapest preflight candidate,
not a recommendation to freeze at 32.

Replay with `python -m experiments.g2b_sft_design.posttrain.plan_d640_prompt_replay
RECORDS TOKENIZER` using the same candidate and Torch/tokenizers environment.

### CPU preflight: an attention mask alone is insufficient

The [hybrid fixture](../../posttrain/test_prompt_replay_segment_contract.py)
uses the existing code, synthetic tokens/weights, and no trainer changes.
Where enabled, Engram reads across an unmarked join for the first one
(bigram) or two (trigram) positions; the `prev_token_early` router takes
its first input from the preceding segment instead of the learned row-start
default. A packer must reset both at frame boundaries; at the prompt/recent
response splice *within* a frame, define and test the intended history
rather than silently treating it as a separate example.

The static MoE dispatcher is first-come over the flat batch. At fixed
capacity the fixture leaves target tokens, weights and routes unchanged,
yet switching an earlier row's expert takes the target from two accepted
assignments to zero. Padding validity restores the two slots without
changing capacity. This coupling exists even between ordinary batch rows;
it is not new leakage introduced by packing. A matched comparison should
separate attention/position/history invariance (check under nonbinding
capacity) from training-capacity effects (compare per-step and per-labeled-
token overflow on identical examples, not just global mean drops).
These tests do not implement segmented attention, position reset or
cross-boundary loss masking; those remain required before a run.

### Exact archive fit: bucketed independent rows are the first control to try

The [fit receipt](../../posttrain/d640_prompt_replay_fit_receipt.json)
uses the same records/tokenizer/loader hashes, 2% pair holdout, 512-token
frame geometry, and the same frame counts and real input positions as the
label-verified replay above. It compares two ways to reduce padding
without dropping or shortening frames. Best-fit decreasing is an
offline geometric calculation, not a shuffled training schedule.

| History | Independent 512 positions | Independent 64/128/256/512 bucket positions | Segmented best-fit positions | Segment joins |
|---:|---:|---:|---:|---:|
| 32 | 12,606,976 | 7,810,048 | 6,054,400 | 12,798 |
| 64 | 12,606,976 | 7,926,400 | 6,183,424 | 12,546 |
| 128 | 12,606,976 | 8,139,136 | 6,351,872 | 12,217 |

For 32 history, independent buckets remove **38.1%** of positions versus
independent fixed-512 rows, with no new within-row frame joins. Best-fit
saves another **22.5%** versus buckets, but needs 12,798 resets and hits
11,825 windows versus a 11,728-window lower bound. This makes length
bucketing the simpler matched control to qualify first, not proof of
throughput. Neither path is the archived contiguous recipe. Preserve
exact labeled-token budgets and log source/length order, batch geometry,
right-pad validity, and per-labeled-token MoE overflow; changing row
extent or batch membership changes expert capacity behavior. No loader
integration, optimizer-step policy, hardware timing, or launch is implied.

### Right-padding preflight found a tokenizer ABI mismatch

D640 SFT's tokenizer contract has **PAD=3, EOS=1**. The older opt-in MoE
mask hard-coded 1, so merely turning it on would dispatch actual PAD and
exclude EOS if it occurs in the input. On the 22,550 archived source
documents before batching or separators, there were zero PAD or EOS
inputs, zero PAD labels, and 19,451 EOS labels. This is a defect to avoid
in the proposed bucketed path, not an explanation of that archive's EOS
behavior. The mask is off in the retained D640 architecture.

The canonical hybrid now accepts a configurable routing PAD ID, preserving
the old default for other tokenizer ABIs. SFT refuses enabled masks with
the wrong ID. A future explicitly masked D640 candidate must declare
`mask_padding_in_routing=true` and `routing_pad_id=3`; no default or
training schedule changed. Archived replay receipts still refer to their
original loader file hashes (use their respective commits for exact
receipt replay).

A tiny CPU model with EngramV2, previous-token early routing, two recurrent
passes and static dispatch preserved real-token logits, router auxiliary
loss and summed CE under right padding in eval; PAD was excluded and real
EOS input stayed valid. With forced expert contention in train mode,
doubling the static row extent doubled capacity (2→4) and shifted valid
assignment drops from 75% to 50%. Masking pads stops them occupying
expert slots, **not** the tensor extent from determining total capacity.
Two older test assertions were updated to check the long-standing static
extent contract rather than the pre-Dynamo valid-count rule. This is a
synthetic full-forward test, not a trained-checkpoint or QAT qualification;
a matched run still needs per-labeled-token overflow and no all-padding
microbatches.

### Trained step-50,000 Q15 showed a real capacity confound

The [no-grad CPU receipt](../../posttrain/d640_bucket_overflow_step50000_receipt.json)
uses the SHA-pinned pre-SFT D640-8K checkpoint, frozen tokenizer and archived
data, with the corrected PAD mask enabled in both arms. For each bucket,
two supervised training frames selected by stable hash are presented in
the same order, with the same targets and left context, padded either to
512 or to the bucket extent. Each probe observes 20 actual expert dispatches;
the independently counted all-valid overflow reconciles with the model's
logged aggregate. Counts below are **assignment events across steps**, not
unique positions.

| Bucket | Labeled positions (EOS) | Capacity fixed → bucket | Labeled drops fixed → bucket (EOS drops) | Label CE fixed → bucket |
|---:|---:|---:|---:|---:|
| 64 | 6 (0) | 205 → 26 | 0 → 8 (0 → 0) | 0.8790 → 0.8914 |
| 128 | 126 (2) | 205 → 52 | 0 → 8 (0 → 2) | 3.6930 → 3.6945 |
| 256 | 240 (2) | 205 → 103 | 0 → 0 (0 → 0) | 3.3096 → 3.3096 |
| 512 | 764 (1) | 205 → 205 | 30 → 30 (0 → 0) | 2.4411 → 2.4411 |

The identical-extent 512 control reproduced all recorded fields. This
bounded sample demonstrates that small buckets with default static-extent
capacity are **not** a matched control, even with correct PAD masking.
Before an admitted CE comparison, first hold expert capacity constant on
identical rows and check real logits and supervision; test the smaller
capacity separately as a recipe change, with length-stratified labeled and
EOS overflow. Reprice any throughput benefit with that matched-capacity
buffer cost. This receipt does not estimate epoch overflow, quantify
optimizer effects, or explain the historical coherence result.

Replay with `python -m experiments.g2b_sft_design.posttrain.audit_d640_bucket_overflow
CHECKPOINT RECORDS TOKENIZER` and their independent `--checkpoint-sha`,
`--records-sha`, and `--tokenizer-sha` pins from the receipt.

### Matched-capacity Q15 preserved every sampled route and logit

The [matched-capacity receipt](../../posttrain/d640_bucket_matched_step50000_receipt.json)
replays the same four step-50,000 pairs. The fixed 512 runs exactly reproduce
the previous fixed-arm receipt. For each shorter shape a CPU-only hook
keeps capacity at **205 per expert**, with unchanged row order, PAD mask
and targets. All **1,499 real-position logits vectors** (including all
1,136 labeled positions), expert selections at every step, per-step
drop counts, router auxiliary loss and CE match bit-for-bit across the
pairs. Invoke the same replay with `--matched-capacity`. This confirms a
bounded matched-forward control; the hook is not trainer integration, and
the probe does not establish gradient parity or drop parity after rebatching.

Do not interpret the 38.1% reduction in padded positions as an expert
compute saving. At capacity 205 each static expert call still creates
1,312,640 input elements (including the dummy row), 2,099,200 gate/up
elements and 1,312,640 output elements (including the dummy row) for
every bucket. The 64/128/256 extent-default gate/up sizes are 266,240 /
532,480 / 1,054,720 respectively: using matched capacity buys parity on
these rows at roughly **7.88× / 3.94× / 1.99×** those sizes. These are
individual tensor shapes, not peak memory. For the archived 32-history
frame inventory with two rows per call and padded tails, matching capacity
would use 12,313 bucket calls versus 12,312 fixed calls per routed step,
so these expert matrix shapes offer essentially no epoch-level saving.
Sequence-side work still shrinks; it needs an admitted device measurement.
Keep the same sampled row membership and order for that measurement; a
separate full-length-bucket training arm must measure overflow from its
changed grouping and justify its optimizer and auxiliary-loss weighting.

### Matched-capacity Q15 backward is close, not bit-exact

The [backward receipt](../../posttrain/d640_bucket_gradients_step50000_receipt.json)
reuses the exact two 128-bucket rows from the forward probe (126 labels,
two EOS). Both arms use capacity 205 for all 20 dispatches and eager
CPU FP32/Q15 straight-through gradients with SFT's summed CE divided
by label count plus 0.01 router auxiliary loss. Loss matches exactly;
the backward pass does **not** match bit-for-bit.

All 139 parameter tensors have finite gradients in both arms. Across
929,994,368 elements, 85,731,785 differ at the bit level as measured by
nonzero numerical difference, and three change zero/nonzero support.
The global relative L2 error is **3.75e-7**, the worst per-tensor
relative L2 error is **1.64e-6**, and the largest scalar error is
**4.17e-7**. The Engram group has no zero/nonzero support changes
and relative L2 error 5.31e-7. This is CPU roundoff-scale evidence on one
matched pair, not proof of CUDA BF16/compiled backward, clipping and
optimizer parity, or the effects of changing batch membership.

Replay with `python -m experiments.g2b_sft_design.posttrain.audit_d640_bucket_gradients`
using the same input paths and SHA-256 flags as the forward replay.
No optimizer was constructed and no weights changed.

### Preserve microbatch membership before crediting bucket savings

The [schedule receipt](../../posttrain/d640_bucket_schedule_receipt.json)
replays the same SHA-pinned archive using 32-history independent frames,
one seed-1997 shuffle and 32 rows per update. This is a candidate geometry
test, **not** the historical seed-1997 CE schedule. The current complete-batch
policy leaves 15 rows (3,078 labels and 12 EOS) in the tail. All arms use
the identical 769 full updates and train-label denominators: 4,764,457
labels and 19,057 EOS in scope. Deliberately handling the tail is separate;
do not report these scheduled counts as full inventory coverage.

| Rows per microbatch | Same ordered micros: fewer padded positions | Regroup only within each update | Regrouped micros with changed row sets |
|---:|---:|---:|---:|
| 2 | 22.01% | 36.73% | 82.20% |
| 4 | 8.62% | 34.39% | 98.44% |
| 8 | 1.37% | 29.16% | 99.97% |
| 16 | 0.07% | 24.09% | 100.00% |

Each microbatch pads only to its largest member's bucket. Sorting by
extent **within** an update minimizes these positions for common row
extents at fixed microbatch width; unlike global sorting, it leaves the
optimizer-update membership, order and CE denominator intact. It still
changes which rows contend for each expert's slots. In `sft_open.py` CE
is already divided by the **update's** label count, while router aux is
averaged over micros. The balance term is a product of per-micro route
frequencies and mean probabilities; matching the update label count or
reweighting its micros cannot in general recover the prior result.

The earlier 38.1% isolated-row fit therefore is not a gain for the
existing batch schedule. At micro=2, qualify **22.01%** position reduction
with unchanged micros and fixed capacity first, on an admitted device;
this is a sequence-side geometry metric, not a throughput forecast.
At micro=16, order-preserving shortening saves practically nothing and
does not merit a dedicated run on these bytes. If pursuing the regrouped
arm, first compare fixed-capacity route drops for each supervised token
(including EOS) and aux/gradient changes on identical 32-row updates.
Never compare micro=2 against micro=16 as if only padding changed.

Replay `python -m experiments.g2b_sft_design.posttrain.audit_d640_bucket_schedule`
with the receipt's independent records and tokenizer pins. No model run,
optimizer, CUDA measurement or trainer integration was used.

### Same-update regrouping changes trained expert acceptance at fixed capacity

The [trained CPU receipt](../../posttrain/d640_regroup_dispatch_step50000_receipt.json)
uses the first complete 32-row update from the schedule above, comparing
the original order with a stable extent sort within that update. Both
arms still pad **every** two-row microbatch to 512, use the same Q15
step-50,000 checkpoint and capacity 205 per expert, and retain the same
6,254 CE targets (24 EOS). This isolates regrouping rather than applying
the shorter padding as a second change.

All proposed top-1 expert IDs matched at every dispatch. Their **acceptance
did not**: 334 labeled dispatches changed from accepted to dropped and
80 from dropped to accepted (none on this update's EOS); counts are
dispatch events across routed calls, not distinct labels. Across all
real inputs the counts were 334 and 96. The independent first-come
accounting agrees with measured per-micro drop statistics. At 21 label
positions the model's vocabulary argmax changed. Update CE moved from
2.9586994 to 2.9593160 nats/label and mean router aux from 1.1129531 to
1.1073912.

Treat regrouping as a distinct training arm even if sequence shape, CE
denominator and proposed routes match. These are one update's CPU
forward effects, not a population estimate or optimizer/backward result.
For a padding-only control, preserve exact ordered micros and capacity;
an admitted shorter/regrouped arm would need its own quality and
throughput measurements. Replay with
`python -m experiments.g2b_sft_design.posttrain.audit_d640_regroup_dispatch`
and the checkpoint, records and tokenizer pins in the receipt.

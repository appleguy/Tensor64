# Curriculum-to-teacher-healing bridge (SCO-301 / SCO-309, October 30, 2026)

The CPU-verified four-arm 16K teacher mixture compiler, protected inner-dev
exports, and future FP32 trainer are documented in
[the SCO-301 healing curriculum ablation](../teacher_transfer_v1/SCO301_HEALING_CURRICULUM_ABLATION.md).
Arms: 100/0/0, 80/20/0, 60/40/0, and 70/20/10 general/education/dialogue
supervised target positions. No GPU training was launched, and the SCO-301
owner pause on repeated vocabulary-only training remains in force. This study
is separate from SCO-302 student staged-versus-blended curriculum training.

For SCO-309: the authoring approved_for_training flag alone does not qualify
sources for teacher healing. Each accepted educational/dialogue source needs
independent source review and explicit approved_for_healing, fact/source group,
actual train/inner-dev role and content hash. The existing eight source starter
records are PENDING and all curriculum arms remain blocked. Persona remains
in the later student-tuning lane, not the 8B tokenizer-healing dataset.

# Integration with existing Tensor64 Training work

Current owner lane: SCO-309, curriculum/teacher production (successor of SCO-278).
Matched comparison: SCO-302 (successor of SCO-279). Project and Mission mapping
is PROJECT_MISSION_SLICES.md. Previous source issues and reports remain evidence,
not a second queue. No new issue, agent, daemon or scheduler.

## Authoring model versus scoring teacher

The user runs the prepared prompts on a strong existing LOCAL instruction model.
That model authors and critiques examples; record its real model/revision/run in
`--generator` / `--reviewer`. This is separate from soft-label scoring. Do not
mislabel author-model text as exact-Base teacher logits or load a second heavy
model on a reserved host. No paid service or inference is introduced by the kit.

The current scoring default remains the qualified published exact-Base LFM2.5
8B Q4 from SCO-265, not a new post-trained substitute. The source examples and
short roleplay identity may disagree with Base priors. Checked targets and their
specified fictional identity remain authoritative; examine KD conflict rather
than teaching the persona to deny herself. Keep neutral/original and character
variants paired by source; don't treat them as two independent facts.

## Consumer contract

`examples.jsonl` is an intermediate text dataset. It is NOT a native teacher
cache and contains no fabricated teacher probabilities. `teacher_scoring_candidate`
means structural review, source permission and local tokenizer size checks passed;
it never means a GPU launch is admitted or that semantic data residuals vanished.
Fixture-only rows never become scoring candidates. Evaluation-role rows never
become training candidates, regardless of a review verdict.

Consume only real train-role rows with `teacher_scoring_candidate=true`, retain
`evidence_class=UNCLEAN_AUTHORED_MODEL_REVIEWED`, and keep the residual label
`fact_check_status=model_source_supported_not_independently_verified` intact.
The older curriculum_check.py accepted only a narrower status vocabulary; update
its adapter deliberately if needed, never silently turn this status into
`source_checked` or claim an independent audit. Existing owner risk acceptance
allows useful private training while provenance residuals remain documented.

The native scorer adapter still must:
1. Pin the actual teacher and student tokenizers, exact published teacher weights,
   projection map, chat template and source-family/role manifest.
2. Serialize exactly the student-facing messages. Do not add authoring sources,
   quotes, reviewer rationales, model chain-of-thought, or invisible reference text.
3. Compute assistant-token spans and EOS with that serializer, not by assuming raw
   string offsets align across tokenizers. Prose has one assistant target block.
4. Recheck the final 256-context budget, common byte-prefix alignment and exact
   valid-position masks; the authoring kit's raw-text check reserves 32 tokens but
   cannot prove a future formatter uses at most that many role/EOS tokens.
5. Emit top32 plus retained probability mass, checkpointed atomic shards and the
   complete input/template/loss-mask/model/tokenizer/projection lineage. Reuse
   input identity and existing canonical queue to prevent duplicate scoring.
6. Take an actual fresh native GPU admission and UUID-matched lease immediately
   before the scoring job. No preemption, no GPU2/GLM, no paid inference or cloud.

The text-export loss-role hash is NOT a native token loss-mask hash. Create the
latter from the final native tokenizer/serializer and retain both. Counting raw
answer tokens does not certify teacher/student prefix or probability alignment.

## Curriculum continuity

Current topic target mix: 35/25/20/15/5 across retro hardware/games, stable world,
English/story, grounded conversation and explicit persona. Current cumulative
format mix: 45% prose,45% grounded dialogue,10% persona dialogue; formats span
all topics. Count ACCEPTED supervised TOKENS after masking, not files or model
requests. The first 5M positions is a coverage checkpoint, not a lifetime cap.
Ready topics should continue while another topic is being authored or repaired.

Existing training roots, current teacher caches, held-out source roles, unresolved
data residuals, original transcripts and active code paths remain unchanged by
this authoring kit. Don't overwrite or reclassify prior datasets to make them fit.
No constant LLM status polling; use current native completion/queue mechanisms.

## Verification and limits

The kit checks explicit source/fact-family identities, exact source quote and
answer-span membership, source hashes, roles, token budgets and revision-linked
review. It cannot independently prove semantic entailment, licensing, English
fluency, all safety issues or paraphrase decontamination. Local model review is
editorial evidence, not a calibrated fact oracle. Small human spot checks and
source-family holdout evaluation remain useful; no blanket per-row Board gate.

A model-authored syllabus is only a PLAN. Never automatically source-approve its
URLs, factual assertions, answer points or split labels. `source` / `split`
operate on the operator's actual curated source registry, not model authority.

## Teacher and Engram design extension

See DISTILLATION_AND_ENGRAM.md for the Base/instruction-adapted teacher distinction, exact16K alignment conditions, same-training-corpus protocol, and a bounded memory-focused challenger. prompts/10_engram_fact_views.md proposes fact views/anchor metadata; it does not choose memory rows or alter trainer freezes. A native CPU-only canary confirms that freezing the zero-initialized value projection prevents initial table learning; train the full branch for that initial focused phase. No real teacher/student optimization was launched by that canary.

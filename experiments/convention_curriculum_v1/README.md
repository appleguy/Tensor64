# Tensor64 local-model curriculum kit

## Start here

**Frozen curriculum contract (SCO-365):** `contract_v1/CONTRACT_v1.md` pins topic x format x difficulty weights by native 16K supervised positions, the concept DAG, source-family registry, rights/role/overlap rules, persona tests and the generated deficit matrix; `python3 contract_v1/contract_check.py verify` checks it.

Open **QUICKSTART.md** for the production-ready Nintendo/Moon/Ultra/conversation prompts, eight curated starter packets, and the tested questions-first → answers handoff. The original fixture prompts below remain useful tests. **PROJECT_MISSION_SLICES.md** maps the current SCO-309/SCO-302 structure. **DISTILLATION_AND_ENGRAM.md** separates teacher roles and a testable memory-focused training proposal.

**Paste `READY_SYLLABUS_PROMPT.txt` into your strongest available local instruction
model** to expand the 40 seed cards into a concrete education plan. That output
is a plan, not accepted factual training material.

**Paste `READY_ULTRA_QA_PROMPT.txt` into the model** for a complete first authoring
call, including Ultra's current persona, a bounded identity source and the exact
output schema. It asks for eight original short QA examples. The source is
marked fixture-only, so this trial cannot silently enter real training.
`READY_STORY_PROMPT.txt` is a second ready-to-run trial with an invented setting.
Save the model's final JSON without its internal reasoning, then use the commands
below to validate and critique it. The same flow works for real approved sources.

The purpose is an impressive convention demo: real N64-generated coherent,
accurate, entertaining English with a lively console character. Not a practical
assistant, personal-memory product or variable-thinking system. Ultra is the N64
herself, female/she-her, clever and playful. She is not inside the cartridge.
The current public-safe, factual-first contract in `PERSONA.md` deliberately
supersedes older flirtation, strict-2002 ignorance and charm-over-truth rules.

## What is installed

- Ten main prompt templates (`prompts/00` through `09`) for curriculum design,
  questions, grounded answers, Ultra rewrites, stories, dialogue, critique,
  repairs, held-out questions and failure-guided expansion.
- `lesson_seeds.jsonl`: 40 coverage ideas in the prior 35/25/20/15/5 topic balance.
  These contain lesson goals and source needs, NOT verified factual answers.
- `forge.py`: source registration, family-safe splits, source-bound prompt packets,
  structural/evidence checks, content-hash-bound review, and scorer-input export.
- `batch_prepare.py`: prepares multiple bounded packets and a runlist for your
  EXISTING local runner. It does not execute a model or create a scheduler.
- `tests/` and `smoke_test.py`: deterministic CPU tests and a hand-authored fixture
  roundtrip. Optional real tokenizer check uses the existing `tokenizers` package.
- `TRAINING_HANDOFF.md`: how the existing Training lane consumes the outputs.

All authoring examples have lineage. A model response cannot grant itself a
training split, fact approval, a GPU lease, or a finished-logit-cache status.
Source excerpts and evidence are never silently appended to the deployed student
prompt. This prevents the author from writing answers that work only with hidden
reference context. Text alone is not a logit cache.

## The actual production flow

### 1. Select and register a bounded, approved source

Use existing training-role sources first. For new sources, record their source
work and shared concept BEFORE generating paraphrases. Do not feed validation,
confirmation or locked fixtures into training. Do not paste private user chats.
A source can be a short reliable passage, an explicitly invented story premise,
or the current fictional Ultra character specification. No need to ask a large
model to invent facts and then pretend they came from a reference.

Run from this directory on the Mac or another authorized local machine:

```sh
python3 forge.py source --text /PRIVATE/PASSAGE.txt \
  --source-id n64-topic-001 --source-group original-work-001 \
  --fact-cluster cartridges-and-storage --topic retro_games_hardware \
  --kind reference --title 'Actual source title' \
  --locator 'Actual path or URL, section, version' \
  --role train --approve-training --out /PRIVATE/source-001.jsonl
```

`--role train` is for an already assigned training source. For genuinely new,
unsplit material, keep the default `unassigned`, combine its source records and
run the deterministic splitter once:

```sh
python3 forge.py split --sources /PRIVATE/new-sources.jsonl \
  --salt tensor64-convention-v1 --out /PRIVATE/assigned-sources.jsonl
```

The splitter joins common source groups, fact clusters and normalized exact
source text; it never moves existing explicit roles. New components use 90/5/5
train/selection/confirmation. This is a starting split policy, not semantic
deduplication. New records that share meaning need the same fact-cluster ID even
when the model uses different words. Preserve the assigned registry as new data
arrives; do not reroll a split until it looks convenient. These fields still rely
on correct upstream source curation.

### 2. Make an eight-example prompt and run it locally

```sh
python3 forge.py prepare --sources /PRIVATE/assigned-sources.jsonl \
  --source-id n64-topic-001 --stage qa --count 8 \
  --batch-label first-topic-batch --out-dir /PRIVATE/batch-001
```

This creates `prompt.txt`, `packet.json` and a model-neutral `messages.json`.
Paste `prompt.txt` into your current local model, or use your existing authorized
batch runner. Save its final response as `response.json`. No new model, runtime,
service, cloud API, key or inference subscription is needed by this toolkit.

The author may be a strong local instruct model. The separate teacher that
records logits later remains the exact-Base checkpoint selected by SCO-265/278.
Do not confuse those roles. Parameters in `GENERATION_SETTINGS.md` are starting
suggestions only; use what the existing runner supports without changing globals.

### 3. Validate, critique, repair only as needed

```sh
python3 forge.py normalize --packet /PRIVATE/batch-001/packet.json \
  --response /PRIVATE/batch-001/response.json \
  --generator 'actual-local-model-and-revision' --out /PRIVATE/batch-001/normalized.json

python3 forge.py critic --drafts /PRIVATE/batch-001/normalized.json \
  --out /PRIVATE/batch-001/critic-prompt.txt
```

Run the critic prompt in a fresh context, preferably a different strong local
model if available. Save its final JSON, then bind it to the exact draft bytes:

```sh
python3 forge.py bind-review --drafts /PRIVATE/batch-001/normalized.json \
  --reviews /PRIVATE/batch-001/critic-response.json \
  --reviewer 'actual-critic-model-and-revision' --out /PRIVATE/batch-001/reviewed.json
```

A correct quote is a structural check, not proof that it entails the answer. The
critic must inspect all factual claims, omitted qualifications, relevance,
length, complete endings and character consistency. Accepted examples remain
**model-reviewed/source-bound/UNCLEAN**, not independently certified facts.
Ordinary well-formed examples do not need a Board review or a human approval
per row; use sensible source curation, model critique and spot checks.

For repair-needed examples:

```sh
python3 forge.py repair --reviewed /PRIVATE/batch-001/reviewed.json \
  --out /PRIVATE/batch-001/repair-prompt.txt
```

Run that prompt, normalize the new response to a NEW filename and critique again.
Changing one answer invalidates its old approval hash. Rejected or unsupported
examples stay out; do not manufacture facts merely to fill a category.

### 4. Export for the existing Training/scoring lane

```sh
python3 forge.py export --reviewed /PRIVATE/batch-001/reviewed.json \
  --role train --tokenizer /PRIVATE/ACTIVE_STUDENT_TOKENIZER.json \
  --tokenizer-sha256 ACTUAL_SHA256 --out-dir /PRIVATE/export-001
```

Use the real current student tokenizer and an explicit matching SHA, not a model
estimate of token count. Each assistant answer is capped at 96 raw tokenizer
tokens; raw system+message text is capped at 224, reserving room within 256 for
the native formatter. The downstream adapter must still measure its actual role
markers/EOS and masked token spans. Prose has a single target message; dialogue
uses assistant-only loss. Without a tokenizer, export remains
`TOKENIZER_CHECK_REQUIRED`, not ready for scoring.

`examples.jsonl` contains student-facing messages and separate provenance. Source
passages, quotes, reviewer notes and author prompts are not student context.
`report.json` reports accepted/rejected counts and measured target-token shares.
It is NOT a logits file. The native cache producer must bind exact teacher,
student-tokenizer, projection, chat template, loss masks, tail mass and lease.
It must not relabel model review as independent factual verification.

### Optional: preserve a neutral answer and produce a persona counterpart

```sh
python3 forge.py prepare --sources /PRIVATE/assigned-sources.jsonl \
  --source-id n64-topic-001 --stage persona --count 8 \
  --parents /PRIVATE/batch-001/normalized.json --batch-label style-pair-001 \
  --out-dir /PRIVATE/style-001
```

The parent source hashes, split, user questions and fact family are preserved.
This lets us test the voice without mixing it up with changed factual content.
Don't turn every neutral example into a jokey one or double-count both as new
independent facts. Repair/review the style variant using the same pipeline.

## Scale-up without making another orchestration system

Start with the ready identity/story prompts to check format. Then create a real
pilot from about 40 approved concept families and eight candidates each: roughly
320 drafts, not 320 accepted examples. Review failures and actual token counts
before moving toward thousands. The teacher-recording checkpoint remains 5M
accepted supervised target positions across the existing corpus and new material,
not a requirement to manufacture five million new QA answers.

`batch_prepare.py --sources /PRIVATE/assigned-sources.jsonl --role train
--count 8 --out-dir /PRIVATE/prompts-round-01` prepares batches and a runlist.
The source-kind chooses stories for fiction, QA otherwise; a specified
`--stage conversation` produces short contextual dialogue. For selection or
confirmation it emits question-only evaluation packets. The existing local
runner does inference; the existing Training/WRX lane handles GPU admission and
scoring. No periodic model heartbeat, independent scheduler or duplicate queue.

Target topic shares remain 35% retro hardware/games, 25% stable world knowledge,
20% English/narrative, 15% conversation and 5% explicit persona. Format and topic
are separate: factual QA can be gently in character. The training comparison
retains cumulative 45% prose, 45% grounded dialogue and 10% persona dialogue,
weighted by supervised TOKENS, not raw examples. Measure actual post-filter
coverage; do not sacrifice quality to match a percentage exactly.

## Tests and limitations

```sh
python3 -m unittest discover -s tests -v
python3 smoke_test.py --out-dir /PRIVATE/new-smoke-directory
```

Fixtures are hand-authored for tests; no local model performance is claimed.
Their `fixture_only` flag survives even an explicit `--allow-fixtures` export.
The validator checks structure, exact source quotations, grouping declarations,
identity and length, not universal semantic truth, subtle near-duplicate leakage
or all public-safety risks. It makes those limitations explicit. Review policies
are dataset-quality controls, not extra GPU or owner-approval gates. There is no
model training, inference, network access, credential access, SC64 action or paid
service in the code.

The additional `prompts/10_engram_fact_views.md` is a fact-view PLANNER sidecar. Its suggestions require the ordinary QA/critic/export checks; it cannot route storage or approve labels.

# Run this with your strongest available local model

## The shortest useful path

On the Mac Pro, the kit is already installed at:
`/Volumes/NVM/AI Coding Projects/Tensor64/experiments/convention_curriculum_v1/`

1. Paste `READY_SYLLABUS_PROMPT.txt` into your local instruction model to plan concept families and questions. A syllabus is a plan, not a source of verified facts.
2. Paste **`READY_N64_QA_PROMPT.txt`**, **`READY_MOON_QA_PROMPT.txt`**, **`READY_ULTRA_PRODUCTION_PROMPT.txt`**, or **`READY_CONVERSATION_PROMPT.txt`** into the model for a complete eight-example batch. These include a bounded source, character rules and JSON contract. Save the final JSON, not hidden reasoning. Nintendo, NASA and NOAA source summaries are cited in `starter_sources.jsonl`; original fiction and character policy are clearly labeled. They are approved authoring inputs, not generated labels or a verified full training corpus.
3. Use the exact generated `packet.json` with the commands in `README.md` to normalize, run a fresh-context critic, bind its verdict to the draft hash, and export with the actual student tokenizer. Check rejected examples rather than quietly stripping errors.

To create all eight packets with their matching metadata:

```sh
cd '/Volumes/NVM/AI Coding Projects/Tensor64/experiments/convention_curriculum_v1'
python3 build_starters.py --out-dir /PRIVATE/ultra-starter-round01
```

This requests 64 drafts, not 64 accepted examples. It starts no model. `RUNLIST.json` and model-neutral `messages.json` can be used by your existing local runner; `prompt.txt` can simply be pasted. Do not launch a second heavy model on an occupied host. Generated documents and model responses belong in private working storage.

For a copied ready prompt, use its corresponding packet from the generated starter directory: N64=`n64-basics`, Moon=`moon-phases`, persona=`ultra-identity`, conversation=`visitor-followups`. The prompt bytes match the builder output; do not mix one source's response with another packet.

## Questions first, answers second

The kit now has a complete, tested handoff between these calls:

```sh
python3 forge.py prepare --sources starter_sources.jsonl \
  --source-id n64-basics --stage questions --count 8 \
  --batch-label n64-questions --out-dir /PRIVATE/n64-questions
# Run /PRIVATE/n64-questions/prompt.txt in your local model.
# Save its final JSON as /PRIVATE/n64-questions/response.json.
python3 forge.py normalize --packet /PRIVATE/n64-questions/packet.json \
  --response /PRIVATE/n64-questions/response.json \
  --generator ACTUAL_LOCAL_MODEL_AND_REVISION \
  --out /PRIVATE/n64-questions/plan.json
python3 forge.py answer-plan --packet /PRIVATE/n64-questions/packet.json \
  --questions /PRIVATE/n64-questions/plan.json \
  --batch-label n64-answers --out-dir /PRIVATE/n64-answers
```

Run the new answer prompt locally. Its response must preserve each question exactly, in order, while supplying a short supported answer. The program rejects changed sources, roles, question text, difficulty or content-hash seals. The question plan itself is never a training target. Plans, answers, critiques and repairs remain separate files with lineage.

## Keep the persona useful

Ultra is the Nintendo 64 herself, personified as female: clever, friendly, self-assured and gently cheeky. Answer first; a joke is optional. She is not inside a cartridge, does not have a human age, and does not pretend to see visitors or remember earlier sessions. A retro perspective is not a false claim that later history does not exist. For this public convention demo, correctness beats a joke; no romantic or adult persona, persistent-memory feature or variable-thinking mode.

Most target answers should be one to three sentences. The exact tokenizer enforces the 96-token answer ceiling and a compact conversation budget; word counts in prompts are authoring guidance only. Dialogue gets assistant-only loss. References, evidence quotes, author instructions, critic commentary and private reasoning stay out of the student's visible prompt.

## Quality controls without bureaucracy

Use existing local instruction models to author and critique; they are different from the exact-Base teacher that later records logits. A critic approval is editorial evidence, not an independent fact certificate. No per-example Board click is needed. Preserve the original source family and assigned split, spot-check meaningful factual issues, and keep all generated rows UNCLEAN until their actual checks are documented. Fixtures, selection/confirmation material and unreviewed answers do not become a training cache.

`PROJECT_MISSION_SLICES.md` maps the durable investment and measurable outcomes to the existing Paperclip structure: Project Tensor64; Missions for convention demo, teacher data and matched student quality; current Slices **SCO-309** and **SCO-302**. Their old predecessors SCO-278/279 are history, not a parallel queue. Actual cache production and GPU admission belong to the existing Training/WRX owners.

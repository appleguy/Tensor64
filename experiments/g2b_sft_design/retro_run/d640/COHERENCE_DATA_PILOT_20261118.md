# D640 coherence data pilot — proposed, not admitted

**Question:** Can a vetted, narrow English-story stream make the same D640
model reach coherent, complete continuations faster than the incumbent mix?
This is a data test, not model selection or a new Falcon console target.

## Comparison

- Preserve the seed-1997 1e-4 plain-CE checkpoint as the stopping-first
  comparator; it is not yet coherence-qualified. Do a no-training baseline
  score first. Start both pilot arms from the same byte-pinned pre-SFT
  checkpoint, with fresh identical optimizer state. The control gets a
  deterministic incumbent-mix stream; the test gets clean, complete short
  English stories with varied vocabulary, premises, and authentic endings.
- Hold tokenizer, CE objective, model/Engram, QAT, sequence length, masking
  and packing boundaries, EOS policy, LR schedule, supervised token count,
  update budget, evaluation checkpoints and decoder fixed. Log supervised
  tokens and actual wall time; publish unique bytes and repeat exposure, not
  just token positions. Use a matched first seed as a screen; repeat a
  promising result on a second seed before changing course.
- Check data provenance/license, exact and near-example overlap, document
  integrity and EOS, language, truncation and template/author clusters.
  Hold out entire sources/author/near-duplicate families as available;
  forbid prompt-answer families from being split across train and evaluation.
  Save frozen hashes and a blind, stratified quality-audit sample. Do not use
  the sealed deployment panel to select corpus filters or decoding parameters.

## Decision

- Freeze two panels before looking at outputs: unseen story continuations
  and out-of-domain short instructions/conversation that resemble intended
  console prompts. Use identical decoder settings, caps, and paired prompts.
- Primary: blind prompt adherence, consistency of entities/events,
  repetition and clean endings **with content complete**. Report paired
  item-level intervals, error categories, cap hits, and too-short endings.
  Report held-out BPB and reference EOS likelihood as diagnostics, not
  substitutes for generated quality. Maintain an untouched confirmation
  panel for promotion and require packed-C output parity separately.
- If stories win only on stories, keep them as a capability probe; a
  story-heavy curriculum or a vetted narrative-plus-dialogue mix is a new,
  separately controlled experiment. A candidate for the broader model must
  also preserve out-of-domain performance. If neither arm improves,
  investigate learning dynamics, data packing/EOS and decoder behavior before
  increasing scale or changing architectures.

Reference: Eldan and Li, [TinyStories](https://arxiv.org/abs/2305.07759),
demonstrates narrow-domain coherence in small models, not D640 or console
transfer. Pin the actual data used; don't silently depend on a changing
dataset revision. No training, downloads, or GPU reclaim in this proposal.

### Frozen independent-source check of the already trained pilot

Job38 compares the existing CE parent with the exact completed 3e-5 TinyStories
continuation on 12 newly authored English openings, four each that stress
object continuity, causal constraints, and character-role identity. The
panel is outside TinyStories by construction; check the actual pilot train
and validation texts for shared fragments. It is not a certified
pretraining holdout. Conditioning is a raw document prefix, not a chat
instruction. This is a new evaluation, not retraining, promotion or the
matched-budget curriculum experiment above.

Before decoding, freeze these outcomes per item: continuity with the opening
(no fact, object or role contradiction), coherent causal progression
(not merely preserving the wording), and a clean, content-complete ending.
Each is a yes/no judgment; primary outcome is all three, with paired
wins/losses, per-criterion margins, EOS/cap and length separately. Blank,
truncated or circular endings score no. EOS on its own is not a good
ending; a cap does not negate the first two criteria. Blind arm labels and
reverse pair order deterministically before reading answers. This small
panel is directional evidence only; the already observed general
regression still prevents promotion.

### Preregistration input gate: held-out overlap

`python -m experiments.g2b_sft_design.retro_run.d640.audit_story_split_overlap`
requires both final training slices and the held-out panel as JSONL, each
with a supplied SHA-256. Training rows contain `id`, `work_id`, and
`text`; panel rows contain `id`, `work_id`, and a `parts` object of
independently scored prompt, target, or context texts. Assign canonical
`work_id` values across sources before calling it; a declared shared work,
a shared normalized eight-word span, or at least four distinct four-grams
covering half an evaluation part fails this screen. Review flagged pairs;
do not just delete uncomfortable test items. A clean report does not catch
all paraphrases or establish source disjointness, rights, or pretraining
contamination. Those gates and fresh blinded EOS/general-retention panels
are still required.

The [diagnostic receipt](story_split_overlap_diagnostic_20261118.json)
replays on exact Job31 training text (2,048 documents) and 225 paragraph
stories reconstructed from the pinned publisher inventory, using the 12
already-exposed Job38 prompts. Neither collection had a lexical hit. The
Job31 records use the original source row as work ID; publisher rows use
the edition plus article ID; Job38 prompts are independently authored.
These are diagnostics, **not** the proposed matched data arms, a newly
sealed panel, or authorization to train. No training files were modified.

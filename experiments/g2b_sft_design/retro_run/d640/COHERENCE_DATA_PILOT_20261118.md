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

### Pair the two data arms before sequence packing

`python -m experiments.g2b_sft_design.retro_run.d640.match_story_position_geometry`
takes both reviewed, SHA-pinned candidate JSONLs and the frozen D640
tokenizer. It pairs maximal numbers of whole documents of **identical**
tokenized lengths in the 50–512 range. No padding is inserted to force
document matches and no text is trimmed or repeated. The resulting byte
pinned files use the same deterministic length order and therefore the
same document starts, mask positions, and full-batch geometry under the
same raw-document packer. Selection by length may change an arm's genre
or source distribution; review that distribution after pairing and run
the existing trainer exposure audit on both final files before training.
Run the independent overlap gate on both inputs and again on final arms.

The [geometry diagnostic](story_length_pairing_diagnostic_20261118.json)
uses the 225 publisher stories versus the 1,924 eligible documents from
the already-trained TinyStories Job31 records. It finds 197 exact pairs,
41,262 supervised positions per arm before shuffle drops, and only
20 complete updates per seed/epoch. The publisher side is still 173
Aesop and 24 Grimm, with no Jacobs match. This demonstrates an exact
geometry control, **not** a representative incumbent-text arm or a
sufficiently diverse training set. The current packer appends an ignored
separator but does not reset the model at each document start: 195
starts land inside a window in this diagnostic. Identical boundaries
control where cross-document context can occur; they don't eliminate it.

### Current-recipe control: distinguish task format from source

The exact retained LR3e-5 sibling's instruction-record file
(`b4e14d3a324e…`) is present in its WRX80 run `data/` directory. CPU
replay with the frozen D640 tokenizer reproduces 45,929 accepted
records, 13,992/698 packed train/validation windows, 4,997,712
supervised train positions, and 6,996 two-epoch updates, matching the
saved metadata. Train uses **69.76%** supervised nonpadding positions
(4,997,712 / 7,163,728); none has an empty user turn, and 3,023 final EOS
targets are masked for unfinished completions. About half the records
are Nemotron-teacher source texts; that is provenance, not use of KD
in this run. The saved sibling recipe reference is not fresh license,
quality or contamination clearance for any of these records.

A raw story-vs-raw v3 comparison isolates source content but is **not**
a continuation of the current instruction recipe. A raw story arm
against current instruction CE, both near full batches, would have
substantially more supervised positions per update on the story side
even when allocated sequence lengths match. For the primary
current-recipe comparison, use instruction CE **in both arms**: vetted
complete story continuations conditioned on approved openings versus a
rights/holdout-reviewed representative current-recipe instruction slice.
Match prompt and answer lengths and EOS masking before packing, and
verify actual per-seed step and label budgets. Use raw-text story and
general-chat evaluation for both. If separately testing raw story
tokens as a curriculum, match against a vetted raw control and report
a separate contrast. Don't convert instruction records to empty-user
filler or drop arbitrary story labels to manufacture comparability.
No final arm is frozen yet.

Receipt: `incumbent_ce_geometry_20261118.json`. Replay with
`python -m experiments.g2b_sft_design.retro_run.d640.audit_incumbent_ce_geometry RECORDS TOKENIZER`.

### Real instruction-geometry feasibility: first-paragraph conversion

The three pinned paragraph-prose editions, converted by taking the first
whole paragraph as the opening and all remaining prose as the assistant
answer, produced **20 eligible story records and zero exact matches**
against 33,104 eligible single-turn records in the retained instruction-CE
train split. This uses the real tokenizer, an unmasked final EOS, at least
eight opening and 24 answer tokens, and a 512-position context. It does
not trim long texts or manufacture missing endings. Thirty thousand
controls do not imply coverage of story prompt/answer shapes: all 20
answer lengths appear in the controls, but only five prompt lengths are
supported when counted by story record, and no joint shape exists. The earlier
197 raw-document matches cannot be reused as evidence for this comparison.

Don't start a trainer with this conversion. Next, expand the reviewed supply
of complete compact stories with natural opening boundaries; measure useful
control coverage and source balance before freezing either arm. If exact
per-record matching remains empty, specify and audit a separately registered
design that matches actual supervised exposure, EOS, context and updates,
and reports prompt/answer position-distribution differences rather than
calling length mismatches exact. Do not pad wording to manufacture matches.
Both eventual arms continue from the **same pinned current CE parent**;
the pre-SFT-parent language above is historical and does not describe the
owner's current continuation. Neither the editions nor incumbent control
counts establish final rights, review, or split clearance.

Replay: `python -m experiments.g2b_sft_design.retro_run.d640.audit_story_instruction_supply RECORDS TOKENIZER EDITIONS_ROOT FULL_EDITION_INVENTORY INVENTORY_SHA`.
Use the full inventory from `inventory_story_editions` (includes per-XHTML
and extracted-text hashes), not the summarized checked-in listing. The
[aggregate receipt](story_instruction_supply_20261118.json) contains no
training or evaluation text.

### Increase compact story supply before relaxing the match

Adding the three already-pinned Bierce, Ade and Potter editions increases
the first-paragraph match from zero to **62**. Allowing other intact
paragraph boundaries (8–256 opening tokens), without truncating prose,
repeating works, or reusing controls, adds **one** more. The six-edition
multi-boundary inventory contains 183 eligible works, but its maximum
geometry match is **63: 62 Bierce fables and one Ade story**. One maximal
assignment has 8,943 label positions including 63 final EOS positions;
its unshuffled tape has 25 packed windows, only six complete
four-window batches before any real validation split and exposure drops.
Those counts are feasibility, not a ready training budget.

This changes the remedy: picking later paragraphs hardly helps.
The problem is a lack of diverse compact sources with joint support,
not a reason to overwrite the incumbent, oversample one author, or
relax both shape and exposure invisibly. Keep the first-paragraph rule
as the simpler starting point; require a source-balance receipt after
rights/quality review and before comparing position-distribution controls.
No content rights or holdout clearance is inferred from the Git pins.

Replay the [aggregate receipt](story_boundary_supply_20261118.json) using
`python -m experiments.g2b_sft_design.retro_run.d640.audit_story_boundary_supply RECORDS TOKENIZER PRIMARY_ROOT SUPPLEMENT_ROOT`.
Roots contain the pinned Git objects and full inventories
(`inventory.json` and `supplement.json` respectively).

### Two more source families: coverage is still too concentrated

Pinned the GITenberg editions of James Baldwin's [*Fifty Famous Stories
Retold*](https://www.gutenberg.org/ebooks/18442?msg=welcome_stranger) and Horace
E. Scudder's [*The Book of Fables and Folk
Stories*](https://www.gutenberg.org/ebooks/45384). Project Gutenberg's
catalogue describes each title as public domain in the USA; local reference
copies come from the exact GITenberg Git objects and raw HTML hashes in the
receipt. This is provenance evidence, not a determination of rights in every
deployment jurisdiction or a final rights approval for training.

Conservative extraction preserved all unambiguous prose paragraphs in
31/50 Baldwin and 45/56 Scudder works. It excluded mixed content rather
than silently splicing around it; only plain page markers and non-text
layout were removed. Scudder contributes 17 potential matches and Baldwin
none. Across eight editions, joint exact matching rises from 63 to **80**.
Removing Bierce leaves only **18** pairs and 2,224 label positions before
packing drops, enough for one hypothetical full batch. This is a stronger
reason to look for independent short prose rather than adding a few more
fable compilations. Scudder has familiar retellings; title/body hashes do
not establish distinct plot families or sealed-panel disjointness. Do not
count those 17 as distinct cleared works yet.

Replay the [receipt](story_compact_additions_20261118.json) with
`python -m experiments.g2b_sft_design.retro_run.d640.audit_story_compact_additions RECORDS TOKENIZER PRIMARY_ROOT SUPPLEMENT_ROOT ADDITIONS_ROOT`.
The additions root contains the repositories named by their Gutenberg IDs
`18442` and `45384`; the script verifies both pinned revisions and HTML hashes.

### Short-story labels do not predict usable length

Checked two new author collections for complete English prose:
[Clifford, *Very Short Stories and Verses for Children*](https://www.gutenberg.org/ebooks/30272)
and [Walker, *Sandman's Goodnight Stories*](https://www.gutenberg.org/ebooks/20962).
Their Gutenberg catalogues label them public domain in the USA; the
exact GITenberg HTML revisions and content hashes are pinned. This is
source provenance, not final rights or safety/quality approval. Skip
front matter, advertising and illustrative captions; reject mixed verse
rather than quietly editing it into prose. One Clifford heading repeats;
the counts are of sections, not certified distinct story/plot families.

| Collection | Complete prose sections | Raw body tokens, min / median | Eligible intact instruction works | Matched |
|---|---:|---:|---:|---:|
| Clifford | 29/46 | 174 / 511 | 12 | 2 |
| Walker | 27/28 | 793 / 1,122 | 0 | 0 |

Walker does not fail because of control matching: every extracted story
already exceeds the 512-token training span before adding the instruction.
Clifford has twelve eligible intact works, but only two have matching
geometry in the real retained CE train pool. Across all ten editions
the maximum rises **80 → 82**, still 62 Bierce. Excluding Bierce gives
**20 works, 2,742 labels and two hypothetical full batches** before actual
split and shuffle losses; 17 of those 20 are Scudder retellings. No
realistic training budget or final selection follows from this result.

Screen by **actual intact tokenizer lengths and control shape support**
before spending review effort on more public-domain anthologies. In
particular, prioritize independently sourced, rights-cleared microfiction
with a substantive ending. Do not truncate and insert EOS, clone the
same plot across examples, or switch context lengths unilaterally. A
longer-context result would be a separate matched experiment, not a fix
for the current control.

Replay the [aggregate receipt](story_bedtime_supply_20261118.json) with
`python -m experiments.g2b_sft_design.retro_run.d640.audit_story_bedtime_supply RECORDS TOKENIZER PRIMARY_ROOT SUPPLEMENT_ROOT ADDITIONS_ROOT BEDTIME_ROOT`.
The final root contains the GITenberg repositories for 30272 and 20962.
No GPU or training admission; retention remains separately unresolved.

### Exact packed widths alone cannot rescue this collection

Allowing up to four supervised label positions to shift per record,
while preserving every paired record width and natural EOS position,
raises cardinality from **82 to 156**. Without Bierce it rises from
**20 to 47**, of which 32 are Scudder sections (not certified distinct
plot families). The deterministic 47-pair witness has **9,496 story /
9,618 control labels**, and 24 of 25 windows differ in label count.
Replaying shared batch shuffles for three seeds and two epochs before
a real validation split still leaves **112–124 fewer story labels per
epoch**; matching width does not match optimizer exposure. The witness
maximizes cardinality, not balance, so these gaps do not prove all
assignments unbalanced.

Removing the mask-drift cap allows all **81** eligible non-Bierce works
to find width matches, but their absolute ceiling is **17,098 supervised
positions in one pass**, even ignoring every control and every split or
batch drop. The ten-edition ceiling including Bierce is **44,440**.
Neither more mask relaxation nor better matching increases that ceiling.
Prioritize new independent rights-vetted compact stories, and then
freeze a representative control and match actual retained labels by
seed and update. This does not establish a minimum effective dose or
justify repeating passages to reach a larger token count.

Replay the [aggregate receipt](story_width_match_20261118.json) with
`python -m experiments.g2b_sft_design.retro_run.d640.audit_story_width_match RECORDS TOKENIZER PRIMARY_ROOT SUPPLEMENT_ROOT ADDITIONS_ROOT BEDTIME_ROOT`.
No rights clearance, final selection or trainer launch from this screen.

## Story-supply feasibility update (2026-11-18; not frozen)

The lead's token/histogram matching decision supersedes the exact per-document
width-pair requirement above. These source probes are not rights-cleared frozen
records and must not feed training yet:

| Candidate | Edition / version | License and exact locator | Screened / eligible | D640 body tokens | Synthetic |
|---|---|---|---:|---:|---|
| ARL Creative Visual Storytelling Anthology | Anthology 1.0; GitHub `main` | CC0-1.0, repository `LICENSE`; README §License | 100 narrative responses / 97 in range before full-story and overlap audit | 19,300 among 97 (min 50, median 190, max 512) | No; Mechanical Turk human responses |
| SimpleStories | HF revision `e63b8adc3b1a1bdc7cac5b500d150b71346b0628` | Dataset-card metadata says MIT (`README.md` front matter); no separate LICENSE sibling. Lead accepted card declaration for this internal experiment; exact snapshot hashes in D | 10,000 train rows screened; 8,069 remain after range, context, terminal-ending, and 8-gram incumbent/eval gates | 2,234,395 instruction-CE supervised tokens | Yes; model-generated |

ARL has 19.3k measurable tokens before completeness and overlap audit;
SimpleStories now has a 2.234M-token candidate supply after the recorded
training/evaluation overlap screen, enough to select the 1.0M arm target in
principle. This is not yet a frozen arm: the public-domain text rows still need
materialization, the sealed panel and whole-source exclusion are not frozen,
and the current-recipe control/histogram match is not selected. SimpleStories
is accepted by the lead under its card-declared MIT metadata for this internal
experiment; selected rows must remain marked synthetic. The deterministic
8-gram/control helper is covered by
`test_story_supply_freeze.py`; incumbent/evaluation-panel audits, the source
disjoint sealed panel, control selection and all frozen manifests are still
outstanding. No supervised-token or bucket mismatch is claimed as resolved.

### Existing US public-domain edition counts

The earlier pinned inventories used the frozen D640 tokenizer SHA
`27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611`.
They report these unpaired edition-level yields (not yet re-screened with the
new contamination rule):

| US-PD edition | Edition count | Intact 50-512-token stories | Supervised body tokens | Provenance / note |
|---|---:|---:|---:|---|
| Aesop, V. S. Vernon Jones | 284 tagged | 193 | 37,070 | Gutenberg/GITenberg pinned source |
| Grimm, Household Tales, Margaret Hunt | 211 tagged | 31 | 10,598 | Gutenberg/GITenberg pinned source; 2 exact duplicates removed |
| Joseph Jacobs, Indian Fairy Tales | 29 tagged | 1 | 458 | Gutenberg/GITenberg pinned source |
| Fantastic Fables, GITenberg eBook 374 | 181 story sections | 176 | 39,204 | Pinned commit; edition is satiric, not a general children's-story substitute |
| Fables in Slang, GITenberg eBook 25322 | 26 story sections | 4 | 1,909 | Pinned commit |
| Beatrix Potter, Short Fiction | 20 story sections | 2 | 651 | Pinned Standard Ebooks commit; 17 structured items excluded |
| Baldwin, Fifty Famous Stories Retold | 50 headings; 31 prose sections | not preserved in prior screen | not preserved | USA-PD catalogue and pinned GITenberg source; re-tokenize before use |
| Scudder, Book of Fables and Folk Stories | 56 headings; 45 prose sections | not preserved in prior screen | not preserved | USA-PD catalogue and pinned GITenberg source; re-tokenize before use |
| Clifford, Very Short Stories and Verses for Children | 46 sections; 29 complete prose | 12 | not preserved | USA-PD catalogue and pinned source; token total needs exact replay |
| Walker, Sandman's Goodnight Stories | 28 sections; 27 complete prose | 0 | 0 eligible | USA-PD catalogue and pinned source; minimum story length 793 tokens |
| Ten Minute Stories, Gutenberg eBook 72928 (1914) | 29 catalogue-listed stories | not measured | not measured | Gutenberg catalogue labels USA public domain; text fetch returned 503, so no body/token total claim |

The previous edition receipts establish potential supply, not a clean arm: they
do not include this pass's source-wide near-deduplication, incumbent/evaluation
8-gram audit, or source-level panel split. The SimpleStories license decision
is now accepted by the lead: its immutable HF card and exact `license: mit`
field are captured at `sources/S16-card.md` and `sources/S17-license-field.yaml`
in the lane; both SHA-256 receipts are recorded in `D/SOURCES.tsv`. Selected
rows remain `synthetic=true`.

## Frozen clean-story continuation supply (2026-11-18)

Frozen CPU-only, at the lead's direction to stop retrieval: no public-domain
training rows were materialized, so the clean-story arm uses the audited
SimpleStories candidate only. The frozen D640 tokenizer identity is
`27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611`, inherited
from the verified D640 edition-inventory receipt; the current recipe file was
replayed with that tokenizer and the unchanged `chat()` instruction-CE template.
No truncation or inserted EOS was used.

| Source | License / locator | Arm | Records | Supervised labels | Origin |
|---|---|---|---:|---:|---|
| SimpleStories train, revision `e63b8adc3b1a1bdc7cac5b500d150b71346b0628` | MIT, HF card metadata `README.md` front matter (`license: mit`); card SHA `353d76519cce9881d95c64822e5afe647611596660bb850acfa5612324ed241e`; field SHA `79f2b3590cfbc769c76ab167c95bd04e0b0d321e18434042cf44dcc6a7258d0f` | Clean-story train | 3,832 | 999,787 | Synthetic; all rows tagged `synthetic=true` |
| Retained LR3e-5 instruction records, source file SHA prefix `b4e14d3a324e` | Internal current-recipe records; source-family and record IDs retained | Matched control | 3,823 | 994,153 | Current-recipe examples |
| ARL Creative Visual Storytelling Anthology 1.0 | CC0-1.0, repository `LICENSE`; README §License | Sealed story panel only | 60 | 11,679 | Human; excluded whole source from training |

Story arm reaches 99.9787% of the 1.0M label target. Control is 0.5635%
below the story label total. Bucket document-count deltas (story vs control)
at 64-token bins are 0% for 64–384 and 9.2784% for 448; all satisfy the
10% criterion. Context remains 512. Training and sealed panel sources are
disjoint. The screened SimpleStories candidate is 8,069 rows / 2,234,395
labels after the recorded incumbent and D640-panel 8-gram audit; deterministic
selection froze 3,832 rows. No additional human/public-domain supply was
materialized, a source-diversity limitation rather than a token-dose gap.

Frozen artifacts (private dataset storage; arm summary also lists histograms,
seed, label delta and per-bucket deltas):

| Artifact | SHA-256 |
|---|---|
| `frozen-v1/story-arm-v1.jsonl` | `6164ac406ca320d33aa660151f443f753693a7b650c6a43691dae071a22dd4a3` |
| `frozen-v1/control-arm-v1.jsonl` | `5d1353a34f9544a2d49863063f1d0edc9cc916f4ad6cc086132ef65c86615800` |
| `frozen-v1/arm-summary.json` | `39567069da3370d11b2b820aeee0c919b6a7f34453acd75ab802ad79a7d3ada2` |
| `source-samples/arl-panel-v1.jsonl` (sealed, 60 items) | `2cad69920bdaeb4384ad44a6caad1ccfbabd28f26cc1d810993722611f711616` |

Artifacts are under `/srv/wNVM/datasets/tensor64/d640-story-supply/` on WRX80
and mirrored in `/Volumes/NVM/Tensor64-Private/working/d640-story-supply/`;
large text manifests are not committed. Residual mismatch: bucket 448 differs
by 9.28% in document count; control total differs by 5,634 labels (0.5635%).
Six freeze-helper tests pass. This freezes corpus supply, not model weights or a
training launch.

## Mixed clean-story v2 refreeze (2026-11-19)

Owner-chosen mix of every surviving human US-public-domain row plus SimpleStories to
1.0M supervised tokens. `screen_human_pd.py` re-screened the ten pinned editions at
their pinned revisions with the frozen tokenizer `27ac228a...c611` and the same
50-512-token, terminal-ending, exact/normalized 8-gram near-duplicate and
incumbent/all-panel 8-gram audit; Standard Ebooks illustration `figure` nodes are
skipped rather than invalidating an otherwise prose story (this is what recovered
Potter). `freeze_story_arms.py` now takes the screened human rows and tags every row
`origin: human-pd|synthetic` plus its source id.

| Origin | Source / edition | Rows | Supervised tokens |
|---|---|---:|---:|
| human-pd | Aesop, Fables, V. S. Vernon Jones (Standard Ebooks) | 282 | 53,450 |
| human-pd | Grimm, Household Tales, Margaret Hunt (Standard Ebooks) | 30 | 10,086 |
| human-pd | Jacobs, Indian Fairy Tales (Standard Ebooks) | 1 | 458 |
| human-pd | Potter, Short Fiction (Standard Ebooks) | 2 | 651 |
| human-pd | Fantastic Fables, Gutenberg 374 | 175 | 38,700 |
| human-pd | Fables in Slang, Gutenberg 25322 | 3 | 1,400 |
| human-pd | Baldwin, Fifty Famous Stories Retold, Gutenberg 18442 | 8 | 3,130 |
| human-pd | Scudder, Book of Fables and Folk Stories, Gutenberg 45384 | 41 | 7,631 |
| human-pd | Clifford, Very Short Stories and Verses for Children, Gutenberg 30272 | 14 | 5,386 |
| human-pd | Walker, Sandman's Goodnight Stories, Gutenberg 20962 | 0 | 0 |
| synthetic | SimpleStories train, revision `e63b8adc...` | 3,355 | 878,723 |
| **Arm total** | 9 surviving PD editions + SimpleStories | **3,911** | **999,615** |

Human screen: 556 rows / 120,892 tokens kept; no kept row hit a within/cross-source
duplicate or incumbent/eval 8-gram overlap. Rejections are length-driven (Walker 27
sections all over 512 tokens; Grimm 132 body + 1 context; Baldwin 23; Fables in Slang
19; Jacobs 17; Clifford 14; Potter 1; Scudder 4; Fantastic Fables 3; Aesop 2).

Control rematch (v1 rule): 3,902 current-recipe records / 993,777 labels, 0.5840%
below the arm (5,838 labels). 64-token bucket document-count deltas are 0% at
64-384 and 9.2784% at 448 (97 story vs 88 control), all within 10%.

| Artifact | SHA-256 |
|---|---|
| `frozen-v2/story-arm-v2.jsonl` | `e06a7e7201ccca9bf8ad5994e6053ea1ff7a73331fb931784c9d95495e6f6c1d` |
| `frozen-v2/control-arm-v2.jsonl` | `d429f3bb7c340980505d0d23a48b388833ef475a9a941e55b3f4bc6551459a73` |
| `frozen-v2/arm-summary.json` | `454b356e0e46817f2b4c8df2d5307dd2842bc5993cdeedd4ce9e92a87d3b5cb8` |
| `frozen-v2/human-pd-clean.jsonl` | `6cb0e10ebdec4a056aa80670ccb2dc5f6f7333c686184edccdc6feca715e1b92` |
| `frozen-v2/human-pd-screen.json` | `70ad75c2c76fad1f064f7f4822922a06aa8e614f5fb58bb547083364e0591391` |
| `sealed-panel/arl-panel-v1.jsonl` (unchanged) | `2cad69920bdaeb4384ad44a6caad1ccfbabd28f26cc1d810993722611f711616` |

v1 stays frozen (story `6164ac40...`, control `5d1353a3...`). Training sources are
the nine PD editions plus SimpleStories; the sealed panel source is ARL only, so the
panel remains source-disjoint. Residual mismatch: 448-bucket document count 9.28%
and a 5,838-label (0.584%) control shortfall. Eight freeze-helper tests pass
(`test_story_supply_freeze.py`). Frozen artifacts live under
`/srv/wNVM/datasets/tensor64/d640-story-supply/frozen-v2/` and the Tensor64-Private
mirror. This freezes corpus supply, not model weights or a training launch.

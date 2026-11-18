# t-train.44: compare the TinyStories continuation to its exact parent

This is the user's quick one-arm continuation, not the same-update mixed-data
control in the broader coherence proposal. A gain may reflect extra CE updates;
it cannot establish that TinyStories beats equivalent mixed-data training.

Freeze before either checkpoint is scored:

- In-domain: 24 deterministic text openings from the byte-pinned 96-row
  validation sample. File `story_generation_prompts.jsonl`, SHA-256
  `41fb27ad3b03e82ef06d3fb22a82f4122a510cb8e6a1ae7223b576e6b2fa4ea2`.
  Raw BOS + unchanged opening, no EOT or chat preamble. Require the actual
  training-template token prefix. EOS is a stop, EOT/control emission is an
  error for this raw domain, otherwise cap at 128 generated IDs. This uses
  the same development stories as held-out NLL, not a third confirmation set.
  The split excludes direct normalized matches against the training shard;
  near matches and historic parent exposure are not excluded.
- Out-of-domain: run existing job-29 Fixed95+gate panel/settings on **both**
  checkpoints (same chat prompt, Q15/shared-C-QAT settings, caps and stop
  rules). Reusing a prior output is allowed only if its checkpoint, prompts,
  code, settings and result receipts match the rerun contract.
- Record both checkpoint digests and compare with identical decoder, export,
  model settings, and version for each panel. Pair by ID, blind arm/order,
  keep IDs and stop reason, and score story continuity, prompt adherence,
  repetition, and whether an ending is earned, not merely early. Report raw
  counts and paired differences with uncertainty. For chat, report complete
  correct responses, premature stops, cap hits, and runaway repetition.
- NLL improvement is neither a generation pass nor promotion evidence.
  Story-only wins count as a narrow warm-up result. A general quality claim
  needs no material regression on the console-style items and confirmation
  on genuinely unused prompts. Formal packed-C parity is separate.

## Blind raw-story review packet

After both generations and their binding receipt are complete, use
`blind_tinystories_review.py blind PARENT_JSONL CONTINUED_JSONL PANEL_JSONL
QUESTIONS_JSONL PRIVATE_KEY_JSONL`. Give the reviewer **only** the questions.
For each ID, supply `A` and `B` objects, each with four Boolean fields:
`continues_prompt` (follows the characters and events in the opening),
`consistent` (no material contradiction or unexplained change),
`no_distracting_repetition` (no repetitive loop that harms the story),
and `complete_ending` (a meaningful resolution rather than an arbitrary stop).
A blank continuation cannot pass any criterion. An early EOS does not itself
establish completeness. Score each answer independently; both can pass or fail.
Freeze reviewer ratings before accessing the private key. Use the `score`
subcommand to report paired changes, including the all-four indicator,
and to disclose stop counts independently of the review.

## Job 32: paired, single-rater result

The same blind reviewer scored 24 A/B pairs, froze the ratings, then joined
the key. Panel SHA-256 `32a0a41b…`; frozen ratings `a093f697…`. Full paired
counts and item-bootstrap intervals are retained privately. Exact parent
`38e4c269…` and continued `7720428043…` trained/evaluated as job 31/32.
The held-out TinyStories CE moved 2.547 → 1.961.

| Criterion | Parent / 24 | Continued / 24 | Improved / regressed pairs |
|---|---:|---:|---:|
| Continues the opening | 12 | 22 | 12 / 2 |
| Internally consistent | 6 | 2 | 2 / 6 |
| No distracting repetition | 22 | 22 | 2 / 2 |
| Meaningful ending | 0 | 4 | 4 / 0 |
| Passes all four | 0 | 1 | 1 / 0 |

EOS/cap counts moved from 21/3 to 11/13; no unexpected control stops.
The continuation sticks to the prompt more, but it still rarely produces a
coherent complete story. More cap stops and a lower point estimate for
consistency caution against interpreting longer output as improvement in
general coherence. This 24-item development-panel pilot, with one reviewer,
and no matched mixed-data extra-update arm,
does **not** justify replacing the parent or committing to a story-only recipe.

### Engram attribution

Both story arms compare full checkpoints, not Engram on/off. Disabling
`g3_engram_epilogue` in this harness selects the non-C Engram epilogue; it
does not mute the contribution. The model already supports
`model.engram_muted` at the injection sites. A paired same-checkpoint
inference replay with that switch can screen current dependence quickly:
first use teacher-forced per-token NLL on unseen stories and console-style
held-out text (match prefixes, positions and quantization), then blind matched
generations. A mute-time difference shows the contribution of this trained
component, not whether the architecture was worth its training and memory
cost; the latter needs matched training with vs without Engram.

The first staged replay is `eval_engrams_paired.py`: strict load of the pinned
parent only, two teacher-forced passes per unchanged story, isolated BOS/left
padding and no cross-story joins, with content CE and EOS CE separated.
The pinned console RoPE export has 256 positions. Preflight accepted 76 of
96 pinned development stories (133–254 positions, 15,101 text labels);
20 exceed the export limit and are excluded without truncation or replacement. This
is a development screen, not new unseen evidence or a console-domain replay.
Job 34 failed before scoring because the CUDA runtime lacked integer
`baddbmm`. Job 35 used the same data, checkpoint and switches with exact
binary64 dots for bounded integer code products and the same FP32 rounding.
A real GPU canary passed. On this paired panel (natural log CE):

| Metric | Engram on | Engram muted | Muted minus on |
|---|---:|---:|---:|
| Content CE, 15,101 labels | 2.490565 | 3.044274 | +0.553709 |
| EOS CE, 76 labels | 0.171163 | 0.774689 | +0.603526 |

Every scored story had higher content NLL with Engram muted (76/76).
Result SHA-256: `5f9bcf8c4ac814dacd30feebb0688b7d8baa050418bb34f83dbec16ceac311cb`.
This is strong evidence that the trained parent uses Engram to predict
held-out **development** story text and endings under teacher forcing. It
does not measure free-running coherence, unseen-source or console-domain
transfer, physical parity, or the value of retaining Engram at equal
training and memory cost.

### Fixed95 quality review contract

After the matched job closes successfully, `queue/blind_fixed95_quality.py`
checks both answer hashes and the pinned question/reference/cap sets, and
randomizes A/B independently per exact item. The reviewer sees question,
reference, any preregistered required details, and the two answers—but not
arm, stop code, token count or cohort. A correct answer can use different
wording from the reference. A complete answer fulfills the question without
an unfinished thought; a fluent wrong answer can still be complete. Rate
runaway repetition separately. A blank answer cannot pass correctness or
completeness. Freeze the rating file SHA before joining the private map.
Report correct-and-complete, its paired transitions, premature EOS (EOS with
incomplete answer), cap/EOT, and runaway repetition by cohort. Treat this as
a descriptive regression check, not a held-out confirmation of a new recipe.

### Matched Fixed95 result — do not promote

Job 33 finished both arms. A single reviewer read all 95 blinded pairs.
The full rating file was frozen (SHA-256
`326e799440e5f2b34be7b07a5d0d880ee41bdebad20f1770f875ee532ff3e957`)
before joining the private assignment and stop metadata. Correctness required
the requested result without materially false alternatives; incompleteness
included unfinished thoughts and omitted required deliverables.

| Cohort | Correct and complete, parent → continued | Improved / regressed | Premature EOS, parent → continued | Cap, parent → continued |
|---|---:|---:|---:|---:|
| Gate-labelled (20) | 0 → 0 | 0 / 0 | 3 → 8 | 11 → 8 |
| Other (75) | 1 → 1 | 1 / 1 | 15 → 16 | 31 → 35 |
| All (95) | 1 → 1 | 1 / 1 | 18 → 24 | 42 → 43 |

No runaway repetition or EOT was observed in either arm. Both arms are near
the correctness floor, so equal totals are not evidence of equivalence.
Together with poorer consistency on raw story continuations, there is no
promotion case. Keep TinyStories as an easy-domain diagnostic. For the next
recipe decision pair story-only with a vetted mixed/text curriculum at
matched seeds, labelled tokens, schedule and sampler, and freeze an independent
source-disjoint story set plus the existing general gate before training.

### Same-checkpoint Engram free-run — positive length signal, not coherence

Job 36 finished at 19:46:39Z on the isolated WRX80 3090. It held the
parent checkpoint, 24 frozen raw openings, T75, cap 128, Q15,
shared-C diagnostic and exact attention dots fixed, toggling only
trained Engram injection. The Engram epilogue was not the native C
epilogue. Verified the single terminal record, both output hashes,
configuration/prompt/tokenizer bindings, every emitted token and stop,
and separately decoded text before blinding. One reviewer rated randomized
A/B text without side, token count, or stop metadata. Ratings were sealed
before joining the key; no sample was dropped.

| Measure (24 pairs) | Muted | On | Paired wins / losses (On) |
|---|---:|---:|---:|
| Continues prompt | 14 | 14 | 5 / 5 |
| Internally consistent | 5 | 5 | 5 / 5 |
| No distracting repetition | 18 | 22 | 5 / 1 |
| Complete ending | 0 | 2 | 2 / 0 |
| Passes all four | 0 | 1 | 1 / 0 |
| EOS / cap | 23 / 1 | 21 / 3 | — |
| Median emitted IDs (including terminal) | 20 | 63 | — |
| Empty decoded output | 3 | 1 | — |

Only one pair had identical token trajectories. Rated differences are
descriptive: all paired bootstrap intervals include zero; prompt
adherence and consistency were unchanged in aggregate, 19/24 still
failed consistency with Engram on, and longer text is not itself a
quality improvement. Job 35 established predictive reliance; this small
sample does not establish a meaningful coherence lift, native parity,
or equal-budget architectural value. Don't mute Engram in the retained
parent on this evidence. Before a deploy/architecture recommendation,
compare matched training budgets on a source-disjoint story set and
the general gate; bind packed-C parity separately.

Private receipt directory: `d640-engram-free-run.V6MrJ3/`.
- on SHA-256: `b35aeada486cbf1fbc0fb4797f965206aa559e3b80bd622fe1dc098d6e3a8664`
- muted SHA-256: `a0c07b9f61e66888ec5c0287461b2170b7b5d4476306f02842113c6c3597a33c`
- binding SHA-256: `0d2196a6682b1c1f89bb3d403c1c16ed87606f6a5466715faa882de9dea9b8be`
- sealed blind ratings SHA-256: `c1865198e5e4366c14ef352924725c9369771f4d5d1d30b041dd0ee5f65d17ba`

### Which Engram order matters for teacher-forced prediction?

Job 37 reached rc=0 at 20:00:53Z. The offline audit rechecked the
exact job 35 checkpoint, data, tokenizer and numerical bindings and
reproduced **every** job 35 on/muted story loss exactly. Only the
selected order's retrieved columns entering both K and V projections
were zeroed. Lookup, tensor shapes, weights, quantization and the
rest of inference were preserved. This is an attribution on a trained
checkpoint, not a faster runtime or a retrained alternative.

| Fixed parent intervention | Story text CE (15,101 labels) | EOS CE (76 endings) |
|---|---:|---:|
| Both orders on | 2.490565 | 0.171163 |
| Remove bigram (only trigram intact) | 2.710414 | 0.390817 |
| Remove trigram (only bigram intact) | 2.597997 | 0.291478 |
| Bypass Engram | 3.044274 | 0.774689 |

With the other order still intact, removing the bigram or trigram
raised text CE by **0.219849** or **0.107432** nats/token and worsened
**76/76** or **72/76** stories, respectively. Both help, the bigram more
on this panel. The two one-order gains against complete bypass do not
add to the joint gain; the model's projections and gate interact.
Do not infer free-running coherence, packed-C equivalence, or a
cost-adjusted ranking. Retain both orders in the existing checkpoint.

The exact audit and private files are in `d640-engram-order.ElowdT/`;
job 37 raw receipt SHA-256
`8f8e5a8e6f174e92220db0c4848bce96c3d26f0b437ac1740f67d1721e7ab9f0`.
Before changing Engram for deployment, bind full-on and bypass traces
to an exact packed-C export, then use a source-disjoint generation
gate and equal-budget architecture control. Repeating this dev-panel
teacher-forced run is not a release condition.

### Native INT4 Engram intervention (t-train.43)

Three predetermined fixed95 T75 rows (indices 0, 20, 60) from the unchanged
seed-1997 CE parent were replayed in the host C harness using the byte-verified
INT4 export. The control reproduced the archived trace and signed-Q6 bytes in
all three rows. The diagnostic harness omitted only the fused Engram residual
writeback; at the first sampled step, Engram K/V CRCs matched across arms.
The independent signed-Q6 sampler check passed for every row in both arms.

| Prompt | First float-logit divergence | First sampled-ID divergence | On | Bypass |
|---|---:|---:|---|---|
| G2B-001 | 0 | 0 | 64, cap | 40, EOS |
| DGN-001 | 0 | 0 | 64, cap | 24, EOS |
| SEL-001 | 0 | 1 | 22, EOS | 35, EOS |

The active residual changed at every emitted step on these rows; the bypass
changed it at none. This verifies that the retained export's Engram path
affects native scores and sampling. Three selected rows do not measure
generation quality, training-time architectural value, N64 parity, or speed.
Do not promote the TinyStories continuation based on this check.

Replay: `python -m experiments.t64_quality.replay_d640_engram_ablation EXPORT PRIOR_NATIVE_ROOT SOURCE_RECEIPT NEW_OUT`.
Private result: `d640-seed1997-ce-int4-engram-ablation-20261118/receipt.json`,
SHA-256 `9612a3a6172723d6d16f870e043842b378962ddbf160ed8ae28f358afaff2436`.

### Same 24 story prompts, retained host C INT4 path

Replayed all 24 raw openings from Job 36 with the same CE checkpoint and
T75/cap128 settings, but using the exact retained INT4 export and the
two byte-verified native binaries from the prior three-row diagnostic.
The binaries differ only by the native Engram residual writeback
intervention. Both arms pass independent signed-Q6 token selection checks
at every emitted step. On each matched initial prompt the Engram K/V
CRCs agree between arms; the active residual changes and bypass never
writes a changed residual. The reference validation rows also reproduce
all 24 raw tokenized prefixes exactly.

| Host C INT4 | Median emitted IDs | EOS / cap | Full trajectory equal to earlier Q15 diagnostic |
|---|---:|---:|---:|
| Engram on | 64 | 22 / 2 | 4 / 24 |
| Residual bypass | 20 | 23 / 1 | 22 / 24 |

The two native arms have only one identical tape. This supports a robust
length effect under C on this panel but **not** transfer of the earlier
blind Q15 quality verdict to this export (most active trajectories differ).
Length and a terminal EOS alone do not establish coherence or adequate
endings. The public receipt contains only identity hashes and aggregate
stops; 24 new blinded pairs are frozen privately, not yet rated. This is
a previously exposed development panel, not the sealed continuation
test, an independent general-task gate, a deployment decision, or
physical N64 parity.

Replay via `python -m experiments.t64_quality.replay_d640_engram_story_panel EXPORT NATIVE_ARMS PANEL REFERENCES TOKENIZER NEW_OUT`.
Private packet: `d640-native-engram-story.UgK8vD/panel/` (question/key
hashes recorded in Beads; give reviewers only `questions.jsonl`).

#### Blinded native story review: mixed, no quality promotion

One Tensor64 Lead model reviewer used only the opaque text packet and froze
ratings before reading the intervention key or joining stop metadata.
This was a blind-arm review, not an independent human review, and the
24 prompts were already exposed in Job 36.

| Criterion | Bypass | Engram on | On wins / losses |
|---|---:|---:|---:|
| Continues opening | 15 | 20 | 8 / 3 |
| Internally consistent | 9 | 6 | 4 / 7 |
| No distracting repetition | 19 | 22 | 4 / 1 |
| Resolves a story beat | 0 | 2 | 2 / 0 |
| Passes all four | 0 | 2 | 2 / 0 |

All descriptive paired intervals include zero. Once joined to the
native stops, active has 20 premature EOS, two resolved EOS, and two
caps; bypass has 23 premature EOS and one cap. This supports neither
an overall coherence lift nor removing Engram from a checkpoint that
relies on it. Keep the incumbent and use the sealed story and general
gates for a broader quality claim. It does not establish physical parity
or the effect of training a model without Engram.

Replay the aggregate-only receipt
`experiments/t64_quality/d640_native_engram_story_blind_score_20261118.json`
with `python -m experiments.t64_quality.score_d640_native_engram_story PRIVATE_PACKET_DIRECTORY`.

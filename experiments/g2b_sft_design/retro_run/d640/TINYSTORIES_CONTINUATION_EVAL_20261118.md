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
no matched mixed-data extra-update arm, and the Fixed95 job still outstanding,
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
No GPU result yet; it must use an admitted GPU2 queue slot.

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

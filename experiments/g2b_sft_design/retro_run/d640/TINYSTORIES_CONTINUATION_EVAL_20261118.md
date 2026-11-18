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

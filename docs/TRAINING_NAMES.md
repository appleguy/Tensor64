# Training names

Use a short title first wherever a person reads the queue, launch notice or score. Include a stable label and the actual run key in the details. The title tells the reader which model is learning and what changed.

| Label | Title |
| --- | --- |
| `r1-moe29.context.128-to-128` | R1 · 2 of 29 experts · Train and evaluate at 128 tokens (control) |
| `r1-moe29.context.256-to-128` | R1 · 2 of 29 experts · Train at 256 tokens, evaluate at 128 |
| `r1-moe29.context.512-to-128` | R1 · 2 of 29 experts · Train at 512 tokens, evaluate at 128 |
| `r1-moe29.context.128-overlap32-to-128` | R1 · 2 of 29 experts · Train at 128 with 32 tokens of overlap, evaluate at 128 |
| `r1-moe29.reading.swapped-evidence` | R1 · 2 of 29 experts · Learn to follow changed evidence |
| `r1-moe29.granularity.29x512-top2.seed73` | R1 · 2 of 29 experts (width 512) · from scratch · seed 73 |
| `r1-moe58.granularity.58x256-top4.seed73` | R1 · 4 of 58 experts (width 256) · from scratch · seed 73 |
| `r1-moe116.granularity.116x128-top8.seed73` | R1 · 8 of 116 experts (width 128) · from scratch · seed 73 |
| `r1-moe29.granularity.29x512-top2.seed74` | R1 · 2 of 29 experts (width 512) · from scratch · seed 74 (noise control) |

## What changes the name?

Use three lowercase parts, `design.study.variant`. Hyphens join words. Omit project and activity prefixes.
When a study compares random seeds, append `.seedN` to distinguish repeats of the same design. The expert study keeps the total expert weight count fixed by making each expert proportionally narrower. A title gives the number used per decision, the total available and the width of one expert. Show its registered runs with `python3 tools/training_names.py --granularity`.

1. **Design.** R1 is the existing L1 architecture. At each routing decision it blends two of 29 experts. Keep `r1-moe29` across changes in training data, schedule, training window, checkpoint and evaluation. Give a material architecture fork a descriptive suffix, such as `r1-moe29-trigram2x` if the three trigram banks double. Reserve a new generation for a genuinely new family. Explain the change relative to the preceding design the first time it appears.
2. **Study.** Choose a recognizable question such as context, reading, cooldown or memory.
3. **Variant.** Say what varies and identify the control. In context studies the first number is the training length and the last is the evaluation length. A different training window alone says nothing about the shipping limit.

Give each launch its own immutable machine identity. For repeats show the date in Pacific time and seed or replica alongside the title. Include the exact parent, step, code version, data, optimizer settings, precision, and evaluator in the run record. Keep checkpoints, workflow IDs, queue syntax and receipts stable. Some runners parse short keys and some manifests are hashed. Attach the display fields separately in those cases. Never infer job status from a name.

## Current L1 campaign

`python3 tools/training_names.py T8Q t8bind t9midqat --context` prints the names. Use `--queue FILE --json --strict` for a known queue to catch missing labels. It only reads the file. Add the mapping and a test when a new short key is needed. Unknown keys pass through verbatim in the default display. For other studies, provide the descriptive title and label directly with `label(run_key, logical_name, title)`. The historical key map applies only to this R1 campaign.

A continuation learns from another segment of text. A standard finish applies the short cosine schedule with quantization-aware training. The continuation and its finish have different labels even if they refer to the same segment.

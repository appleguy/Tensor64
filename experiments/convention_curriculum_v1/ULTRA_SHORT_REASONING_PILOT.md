# Ultra: short visible reasoning vs recurrence, matched student pilot
Date: 2026-10-30. Status: proposal, no student training performed.

## Research question

Can a 10–25M-parameter INT4 Nintendo 64 student improve correct short answers
from 8–30 outward reasoning/explanation tokens, versus direct responses, without
causing hallucination or sacrificing general-language ability? Does additional
internal depth recurrence improve that trade at a fixed model-byte budget?

This is a *student* experiment. Better teacher scores do not prove benefit.

## Separate mechanisms

A. Recurrent depth: 4 shared physical loops through R passes act on hidden
states *before* each token prediction, reusing weights. This is not the same
as generation of reasoning tokens. Its latency is already included in each
student token and it needs separately bounded per-pass KV and expert routing.

B. Explicit short scratchpad: produce a brief explanation or intermediate
state as 8, 16, or at most 30 **visible** English tokens, then a final response.
Each generated scratchpad token adds a full sequential decode; 30 extra tokens
at 1–2 tok/s cost 15–30 s (arithmetic, before display/first-token overhead).
The precomputed source/gold answer must not be shown only to one arm.

C. Distillation teachers: source-grounded final-answer mode versus
reasoning-enabled source-grounded **final** text. Do not train the tiny
student on a large teacher's uncontrolled hidden reasoning trace. A teacher
can reason internally and produce a verified answer, while an authored
short explanation uses independently checked factual premises.

## Proposed study

Use the existing, exactly pinned 16K student tokenizer and identical
train/selection/confirmation source-family boundaries. Do not use current
locked confirmation to tune answer format or prompting. Source-confident,
short, checked examples first; no inherited unreviewed Nemotron/Qwen outputs.

Training arms, with matched initial checkpoint, same optimizer, train-source
families and target-token exposure, paired across >=3 pilot seeds:
  1. Direct-answer, R=4 physical loops (existing reference).
  2. Short scratchpad (8/16 token cap), R=4.
  3. Optional 30-token explanation, R=4 if 8/16 helps.
  4. R=3 versus R=4 (or R=5 if physically feasible), with direct answers,
     to isolate latent compute and total token throughput.
  5. Compute/latency control: additional teacher-generated prose without
     reasoning labels, matched on target tokens or training FLOPs (separately
     reported) to control for merely learning more tokens.

Keep the existing student task/evaluation instrumentation and small seeded
control series. Student runtime acceptance remains physical N64, not just
Windows training throughput. No GPU0 launch, new paid inference or hardware
lock acquisition from this protocol.

## Scoring

Primary for behavior: source-family-disjoint, factual/logic answer accuracy
and contradiction rate on unseen paraphrases. Report per-item pass/fail,
answer span, unqualified-claim count and source-grounded accuracy separately.
Guards: document-panel bits/byte, grammar, ordinary short-answer capability,
repetition, persona breaks, EOS completion, lengths and ROM/peak-memory.
Separate paired seed intervals from item bootstrap; no single-seed winner.
Always count all 8/16/30 scratchpad tokens against latency and output length.

For recurrence, require a paired trained/student evaluator showing that later
passes actually improve accuracy rather than converge or produce a near-identity
hidden update. Avoid assuming extra loop passes are equivalent to unique
parameters. Preserve per-pass KV and router traffic accounting; expert streams
cannot be counted once unless measured resident.

Decision: enable visible scratchpad only for query families where held-out
quality/accuracy gains are repeatable and exceed the cost of extra N64 latency,
and only after no meaningful guard regressions. If not, retain direct answers
with latent recurrent computation and optionally short visible explanations
*after* the final answer.

## Basis and caveats

Existing project:
- docs/research_notes/2026-10-10_looped_transformer_training_dynamics.md
- docs/research_notes/2026-10-10_looped_recurrent_transformers.md
- docs/research_notes/2026-10-10_moe_64mb_cartridge_optimization.md

External:
- EMNLP 2025 "Through the Valley: Path to Effective Long CoT Training for
  Small Language Models" (long CoT degradation in <=3B models).
- arXiv 2610.02383 "The Surprising Effectiveness of Shared Memory in
  Looped Transformers" (150M–1B, not automatically transferable to 10–25M).
- Google Research 2026 "From Growing to Looping" (iterative computation
  can improve reasoning with suitable training).

No claim in these publications establishes that today's Ultra student
can gain from a 30-token scratchpad. That requires the matched trial.

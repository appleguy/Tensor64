# Training recipes to get the D640 model to coherent text (for owner discussion, 2026-11-19)

Written by tensor64-lead. The DeepSeek recipe lane produced nothing (it went idle three times), so this is the lead's own synthesis of our runs plus published methods. Published methods are cited by name from memory; anything marked *not verified* has not been checked against the paper. Nothing here has been tested on D640 unless it says so.

## Summary
1. The biggest problems were in the data and the sampler, not in the architecture. The parent saw almost no stories, 2–8% of its text was math or code, and its training windows started at random points. The fresh run fixes all three, and a short story-only continuation already moved blind coherence ratings from 6/60 to 36/60.
2. Long training windows work for this model. When the parent switched from 256 to 512 tokens at step 43,924, positions 256–511 went from 1.16 nats worse than 0–255 to 0.17 nats better by step 50,000. Train long for coherence, then fine-tune short later; the console's 128-token attention limit is what needs a plan.
3. Recommended next steps, in order: (a) let the fresh run go and read its samples at each checkpoint; (b) add document masking; (c) a 128-token sliding attention window for the last part of training; (d) teacher probabilities from LFM3 on our clean text; (e) Engram timing and optimizer changes, each as an equal-token comparison.

## What the model is (from architecture.json)
- A looped-depth transformer, not a Mamba hybrid: 5 groups × 2 physical layers, each group run twice (20 layer passes from 10 layers of weights).
- d_model 640, 8 attention heads with 2 shared key/value heads, full causal attention.
- 10 experts per mixture-of-experts layer, each token routed to 1, capacity factor 2.0.
- Engram: hashed bigram/trigram lookup tables holding 805M of the 930M parameters.
- 8K tokenizer, maximum 512 positions in training. The console holds 128 tokens of attention keys and values.

## What our own runs already show
| Evidence | Source | What it means |
|---|---|---|
| Parent slots were mislabelled: the "tinystories" slot (65%) was textbook and educational web, "instruct" (30%) was web articles | lanes/t64-fresh-recipe/TRAINING_IDEAS.md §A | the parent almost never saw a story |
| About 2–4% of parent characters were code and 2–8% math | lanes/t64-fresh-recipe/CODE_MATH_AUDIT.md | broke the owner's English-only rule; wasted capacity |
| Story continuation (511 steps, about 0.9M story tokens) vs parent: coherence pass 36/60 vs 6/60, won 33–3 | PROSPECTIVE_STORY_EVAL.md (1564b8608) | story text carries the coherence signal |
| Same continuation: held-out general loss 2.13 → 2.47 | lanes/t64-d640-matched-run/RESULT.md | story-only training costs general skill; it has to be mixed |
| Every arm scored 0/60 complete endings and 60/60 stopped by the cap | same | the generation cap decided endings; the eval could not see them |
| Seq 256 → 512 switch: late-position loss went from +1.16 to −0.17 nats vs early positions | CHECKPOINT_EVALS_50000.md §d | the model uses longer context once trained on it |
| Trained-with-QAT vs float: 0.005 nats | CHECKPOINT_EVALS_50000.md §c | 4-bit training costs almost nothing at the end |
| MoE route agreement between loops is only 12–29% | CHECKPOINT_EVALS_50000.md §a | the second loop picks different experts; loops do different work |
| Projected LFM3 distillation made reference-answer loss worse by 0.012 nats | RECIPE_DECISION_20261118.md | that particular distillation setup did not help; this does not rule out distillation on clean pretraining text |
| Compiler fallback cost 14x speed (recompile limit 8) | TRAINING_IDEAS.md §D | every launch must check the log |

## Recipes, ranked by expected gain per cost

### 1. Clean data with real stories (done in the fresh run)
English only, no code, no math, a 30% share of real stories, every document wrapped in BOS/EOS. Next, see the corpus options doc (2026-11-20_corpus_options.md): more human stories and licence-cleared dialogue, then possibly a story-heavy final stage if general loss holds.

### 2. Windows that start at a document's beginning (done: `--doc-start-frac 0.5`, commit 2036f9c4a)
Half the windows start at a BOS. *Still open:* document masking inside a window, so text after an EOS cannot attend to the previous document. `experiments/t64_quality/document_masked_sampler_v2.py` already does document-aware loading on the v2 path; reuse its span index. Expected gain: cleaner openings, and endings the model learns to finish with EOS.

### 3. Longer windows now, short ones later (owner question)
- **Answer: yes.** Train at 512 now (the fresh run does). 1,024 is possible: attention cost grows with length but is a small part of this model's compute, and peak memory at 16×512 is 19.8 GB of 24. Doubling the length means halving the batch per forward pass, so tokens per update stay at 131,072.
- **Short-then-long schedules** (for example SkyLadder, *not verified*) report that starting short and growing the window trains faster than fixed long windows. A cheap version is 256 for the first 10% of steps, then 512, then optionally 1,024.
- **The console limit:** attention there holds 128 tokens. A model trained only with full 512-token attention may lean on far-back tokens it won't have on the console. Two fixes: (a) in the last ~15% of training (the cooldown), switch attention to a 128-token sliding window while keeping 512-token sequences, so the model learns to carry context through its own layers and the Engram tables; (b) train short-answer data at 128 at the end, after coherence exists. I recommend (a). It is a mask change and matches the console exactly.
- **Carrying state across windows** only applies to recurrent models (Falcon-H1's Mamba layers), not to D640, which has no recurrent state. For D640 the equivalent is a memory or summary token, a larger design change; it is not proposed now.

### 4. Learning from a teacher (LFM3) on the clean corpus
Store LFM3's top-k token probabilities (thinking off, per the standing rule) for a slice of the clean pretraining text, and add a KL term against the student's predictions. For small models, published reports (MiniLLM and similar, *not verified*) say this gives a denser signal per token than plain next-token loss. Our failed distillation was a different setup: projected, on chat answers, started late. This needs one equal-token comparison before use. Cost: LFM3 scoring time on a GPU.

### 5. Mixture-of-experts health
- At step 1 of the CPU smoke test, 34% of tokens overflowed their expert, and 10–50% of experts got nothing. The fresh run's real numbers: 0.4% dropped at step 50 and 0.0% at steps 100 and 500. The load-balancing term is working.
- Options if drops or dead experts rise: balancing with a learned per-expert bias instead of an extra loss (aux-loss-free, DeepSeek-V3 style), keeping a small router z-loss; capacity factor 2.0 is already generous.
- Watch per checkpoint: dropped share, dead-expert share, route entropy.

### 6. Engram (805M of 930M parameters)
- Today it trains from step 0 at 5x the base learning rate with dense AdamW. Options: switch it on 10–20% into training, or warm its learning-rate multiplier up, so the dense layers learn structure first; use a sparse or row-wise optimizer (memory and step time go to Adam state for rows that are rarely touched).
- Needs an Engram-off control at equal tokens. The existing same-checkpoint ablation tools (eval_engrams_paired.py) can measure Engram's share of generation quality, not just loss.

### 7. The looped layers
- Random loop count per step (the trainer has `train_loops_*` options), so each loop gives a usable output; optional small loss on the first loop's output.
- Scale the looped residual (LayerScale or 1/sqrt(depth) init) and consider `loop_inject` (re-adding the input embedding each loop), so repeated passes don't drift.
- Lower priority: the parent trained stably with two loops; this is for robustness and console speed (fewer loops on easy tokens), not coherence.

### 8. 4-bit training late (done: QAT from 75% of steps)
The parent trained with QAT from step 0 and lost only 0.005 nats against float. Starting it late should keep that and let coherence form first. Worth one check: compare float vs QAT loss at the last checkpoint.

### 9. Ending supervision
Up-weight the loss slightly (for example 2x) on EOS and the last ~16 tokens of complete stories. Cheap; it targets the 0/60 complete-endings result directly. Test after the eval can see endings.

### 10. Evaluation that can see coherence (done)
`experiments/t64_quality/sample_checkpoint_panel.py` (commit 4011ce313): 20 story openings and 20 prose prompts per checkpoint, console decoding, up to 300 tokens, saved for the owner to read. Add: share of stories that end with EOS within 300 tokens, a repetition rate, and loss per source.

## Proposed sequence (each step one equal-token comparison against the fresh run)
1. Now: fresh run to completion (about 18 h on the flux 3090), reading samples every 1,000 steps.
2. Next run, the same corpus plus: document masking, a 128-token sliding window in the cooldown, and ending up-weighting.
3. Then: LFM3 top-k teacher probabilities on clean text (needs scoring time).
4. Then: Engram timing and optimizer, and the aux-loss-free MoE bias, only if checkpoint telemetry shows a problem.

## Decisions for the owner
- Is 30% stories right, or should the next run be story-heavier (for example 50%), accepting some general-knowledge loss?
- Should the cooldown use the 128-token sliding window to match the console exactly? (recommended)
- Is GPU time for LFM3 teacher scoring worth spending now, or after the next run?

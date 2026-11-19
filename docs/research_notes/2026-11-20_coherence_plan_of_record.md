# Plan of record: a coherent D640 through better data and long-document training (tensor64-lead, 2026-11-19)

Durable plan for the owner's priorities. Read it at every restart, next to `goal show --seat tensor64-lead`.

## Owner's words (2026-11-19, in order)
1. "Ideally we would have a significantly improved training plan / methodology to try, on a fresh checkpoint with a curated corpus."
2. "libdragon N64 headers are code… English-only, no code or math… figure out if we have been violating this in past training runs — maybe that's one reason our tiny models are not coherent."
3. "Priority for today is training data corpus options (not necessarily starting training runs until you discuss the options with me), including datasets we may not have downloaded yet… And in parallel, training recipes that could help us converge a model with this recurrent, MoE, Engram architecture."
4. "Can't we train the model on more of the text or a way to train spanning beyond a 64-token window to allow coherence to build up, even if we later want it to optimize for short responses?"
5. "Start a new training run as soon as you can with the improved plan… chase towards coherence on the limited subset I've asked for."
6. "Keep evaluating what could help training a model of this type and save your ideas; review our research too… Profile and optimize the training runs for throughput too."
7. "Ensure you are really working towards the top goal… training data corpus and refinement of training recipe, the whole token continuity and coherence thing."
8. "I want to be able to train on larger web documents too, since we were really messing up with having only 64-token windows."
9. Standing rules: Web Extra High, not Pro, unless the brief is very strong and has an attachment. Don't delete things prematurely.

## What "coherence" means here (corrected after owner feedback 2026-11-19 15:55 PST; owner to confirm exact wording)
The owner said coherence does NOT mean "the same characters keep their names". The working definition until the owner states theirs: **text that holds together as a whole across many tokens.** Each sentence follows from everything before it, the line of thought builds across the whole document (hundreds to thousands of tokens), and the text reads as one piece rather than locally fluent fragments that drift. The model should get this from training on whole, long documents (token continuity), not 64-token pieces. Name or pronoun consistency, endings and repetition are at most symptoms. They are not the definition and not the target.
Measurement: the owner reads the per-checkpoint samples (`sample_checkpoint_panel.py`). Loss at late positions versus early positions inside long documents measures whether the model uses long context (the parent's 512-token run showed this). `panel_continuity.py` counts are a side signal only.

## Where we are (2026-11-19 15:45 PST)
- **Corpus:** a clean English, no-code, no-math corpus of 6.67B tokens (`/Volumes/NVM/Tensor64-Private/working/fresh-run-20261119/MANIFEST.md`).
- **Fresh run:** D640 run1 on the flux 3090 (`~/t64/fresh/run1`), 512-token windows, half the windows starting at a document's beginning, about 47k tok/s, about 18 h.
- **Step 1,000:** 20/20 stories ended on their own (the parent: 0/60). 5/20 switched character names, almost always to Mia, Leo or Lily. These dominate SimpleStories (Mia 9.8% of stories, Tom 22 stories in 2.1M).
- **Docs:** corpus options `2026-11-20_corpus_options.md` (options A–D plus the name addendum); recipes `2026-11-20_convergence_recipes.md`; ideas log `lanes/t64-fresh-recipe/TRAINING_IDEAS.md`.

## Long web documents (owner item 8)
Measured from the shipped token files, the share of FineWeb-Edu documents that fit whole: 34% at 512 tokens, 90% at 2,048. P2: 30% and 89%. Cosmopedia: 7% and 99.6%. So 2,048-token windows hold about 90% of web documents whole; 512 holds about a third.

Plan:
1. **Doc-start windows at every length** (already on, at 50%). A window that opens on a document's BOS sees its real beginning, and at 2,048 usually its end too.
2. **Document masking:** a block-diagonal causal attention mask built from BOS positions, so packed documents don't attend across boundaries. Reuse the span index in `experiments/t64_quality/document_masked_sampler_v2.py`. Needed before long windows, because a 2,048-token window holds several short stories.
3. **Length ladder:**
   - **512:** the current run.
   - **1,024:** batch 8 per forward, about the same memory.
   - **2,048:** batch 4 per forward.

   Accumulation keeps 131,072 tokens per update. Positions use RoPE (rope_base 10000) with max_seq_len 512 today, so longer windows need max_seq_len raised; no learned position table blocks it. A short-to-long ladder (for example 512 for most steps, then 1,024, then 2,048) is cheaper than starting long. Measure tok/s at each length on the flux 3090 first (attention is a small share of compute; expect a modest slowdown).
4. **Console gap:** the console attends over 128 tokens. In the last ~15% of training, keep long sequences but use a 128-token sliding attention window. The model then learns to carry long-range state through its layers and Engram, as the console must. A final short stage on whole units under 128 tokens follows if short answers need it.
5. **Long-document sources:** FineWeb-Edu up to 2,048 tokens (on disk; 3.73B tokens), P2 (on disk), Cosmopedia (on disk). If Option D is chosen: PG-19 / Standard Ebooks split at chapter boundaries.

## Ordered work
1. **Now:** run1 continues. Score a panel at every 1,000 steps with `panel_continuity.py` and report the trend to the owner.
2. **Build for the next run, without launching it:**
   - document mask in the trainer, with a CPU test that a token cannot attend past its document's BOS;
   - `--seq-len` 1,024/2,048 support plus a throughput probe at each length;
   - a sliding-window option for the cooldown;
   - per-story name substitution in the story slot;
   - EOS / ending up-weighting.
3. **Owner discussion:** corpus option (B recommended, or B vs D), P2 share, share-alike licences, story share, the sliding-window cooldown, LFM3 teacher scoring.
4. **Next run (after the owner's answers):** chosen corpus + name substitution + doc mask + length ladder to 2,048 + sliding-window cooldown + late QAT. It is an equal-token comparison against run1, judged by blind coherence ratings and general-loss retention.
5. **Throughput:**
   - one compiled graph for the MoE router (removes the recompile risk);
   - a sparse or row-wise optimizer for the 805M Engram parameters;
   - asynchronous checkpoints;
   - read the step-300 profile.
6. **Keep the Falcon P0 lanes moving** (b-5fbif.22/.26/.27/.4/.15), but they do not displace this plan.

## Rules carried
- English only, no code, no math, in every training source (filter `fresh-run-20261119/filter/main.go`).
- Don't start a new training run before the corpus discussion with the owner. run1 was the owner-approved exception.
- Compiled, profiled training; check every launch log for "recompile_limit".
- Don't delete unmerged or unreceipted work.
- Use Web Extra High for hard design questions; use Pro only with a strong brief and an attachment.

# Short-horizon, full-coverage KD pilot: preregistration (Lead, written before any pilot run)

**HOST / UNCLEAN, no independent review.** Residuals carried from `experiments/teacher_transfer_v1/sco140_kd_seed1996_recipe_v1.json`: 178 train + 4 validation legacy locked-eval hits unresolved; 297 train + 2 selection lexical candidates excluded but not independently dispositioned; no semantic, source-family or SFT all-turn overlap scan; FineWeb, TinyStories and instruct validation arrays are byte-identical; no clean-data, held-out independence, packed-arithmetic or physical fit claim. The lockbox role is never trained on or scored.

## Why this pilot exists

The SCO-140 / SCO-165 recipe distils over 1,526 updates, but the teacher cache is produced in replay order at about 2,450-2,700 positions per second, so at 50,003,968 attempted positions it covers micro-batches 0-6,103 of 24,416 (the first 25% of the run, `PLAN.json` `n_micro` 6,104). At the 12:00Z freeze it covers about 12%. The primary KD arm therefore distils for the first quarter of training and is plain cross-entropy for the remaining three quarters ("CE elsewhere" in the recipe). That is a legitimate warm-start test but a weak, slow test of whether distillation from this teacher through the 16K projection works at all. This pilot spends about an hour of GPU time to ask the sharper, cheaper question first: **with every position covered, does KD beat CE at equal updates?**

## Design

- **Horizon H = 190 updates** (3,040 micro-batches, 24.9M positions, 76 chunks), the same replay windows as the first 190 updates of the primary run. Required coverage at freeze: chunks 000-075 complete. If fewer are complete, wait; do not shorten H after seeing any result.
- **Common arguments** (new trainer in `E:\Tensor64\sco165\source_v1`, eager): the primary recipe's flags with these scaled for H: `--steps 190 --warmup 13` (6.8% as in the primary 100/1,526), WSD cooldown 10%, QAT start 20% (update 38), `--compile off`, `--val-every 190 --val-seqs 128` (all 128 sequences of each of the three validation families in `val.npz`; there are no more), `--log-every 10`. B32 x S256 x accum16, AdamW, tokenizer `b6f63c50...`, replay `seed_1996` (pins as in the CE manifest), architecture draft `e86cfa93...`.
- **Arms** (each one run): CE and KD with init seed 1996, CE and KD with init seed 1997 (same replay windows and same teacher targets; the seed changes initialisation and any stochastic ops only). KD = recipe objective: per-position top-32 + tail bucket, temperature 1, lambda ramp 0 -> 0.5 over the first 10% of H, hold to 90%, back to 0 (`ramp-10-90-v1` at H), CE elsewhere. CE = `--kd-lambda 0 --kd-lambda-schedule constant`, no cache. Optional fifth run if time allows and nothing above failed: KD with peak lambda 1.0, seed 1996.
- **Teacher targets:** a new immutable snapshot of chunks 000-075 frozen once by a copy of the SCO-165 freezer (same checks), written to a new path; the primary recipe's snapshot path is not touched.

## Predictions (frozen now)

1. KD final held-out loss is lower than CE at both seeds. Predicted gap 0.03-0.15 nat/token (ANALYTIC/JUDGMENT: dense teacher signal usually speeds early learning, but the projection drops about 11% of positions and the tail bucket is coarse).
2. Seed-to-seed spread of the CE arm is below 0.03 nat.
3. KD costs 10-40% more wall time per update than CE.
4. No arm runs out of memory (CE peaks at 23.86 GB allocated; KD adds target gathers, so this is the main risk; a KD out-of-memory is reported, not retried with changed settings without a note).

## Readouts and decision rule

- **Primary:** held-out loss at update 190 on the 128 validation sequences (32,768 target tokens) of each family in `val.npz` (identical tokens for every arm, so the KD-minus-CE difference is paired), reported per arm and family and as the paired KD-minus-CE difference per seed. The three families are byte-identical arrays per the recipe residuals, so they are one sample, not three.
- **Secondary:** mean training CE over the last 50 updates; wall seconds per update; peak allocated and reserved memory; realised lambda-weighted exposure from the run log.
- **Rule:** "KD better" only if the KD-minus-CE difference is at most -0.02 nat/token at both seeds and larger in magnitude than the CE seed-to-seed spread. Differences below 0.02 or with disagreeing sign are "not resolved". A pilot cannot establish a long-horizon, Stage-B panel or N64 result.

## What this does not show

Long-horizon behaviour (the early advantage of KD often shrinks with more updates), quality on the frozen Stage B panel, any effect of the Engram tables absorbing distillation signal, quantised-deployment quality, throughput on the console, or any clean-data claim.

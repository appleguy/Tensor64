# 10B-token WSD run on G1 (L256) - run spec v1 (2026-10-19, T64 Lead)

Owner-approved exception to the 6 h job rule (one 10B run). Decisions below are the Lead's; the integration work is delegated
(Luna task `2026-10-19_luna_task_10b_integration_v1.md`).

## Question this run answers
Does 3.5x more training on 4.4x more unique general text (G1 capped view, 4.26B tokens) beat the best 2.8B base (L255,
val_rescore_v1 3.0917) on every scored dimension, and by how much per token? A matched-token decay branch (phase 2) separates
the data effect from the token-count effect.

## Fixed recipe (identical to L255 unless listed)
- Arch: L255 exactly (`queue_long_v2_append_wave27_l255_wsd.json`): d_model 512, 3 physical layers x 4 loops, GQA 8/2, shared FFN 1024,
  Engram v2 orders [2,3], 4 heads x 64, rows [147456, 245760] (1.5x), INT4 table. Measured size: 11.4M unique dense params + 100.7M
  Engram table params.
- Schedule: WSD, warmup 1,000, cooldown 10% (last 7,629 steps), qat_start_frac 0.85, max_exposure 4.0.
- Steps: 76,294 = 10.0B tokens / 131,072 positions per step. One 4090 (Gloo DDP rejected: 18% scaling, 2026-10-18 receipt).
  Expected ~15 h at 187k tok/s.

## Data (changed vs L255)
- `general` = G1 superset root `g1_root_20261018` (4,001,395 docs, 4.59B tokens, SHA256SUMS verified) through the Data Lead's
  deterministic capped TRAIN view `/Volumes/NVM/Tensor64-Private/working/t64-corpus/g1_view_capped_20261018/train/`
  (splitmix64 PPS by source, seed 20261018; receipt train_general.view_receipt.json; index sha256 796d1fe8...c23b9, spec sha256
  b1fa9247...baf55a3): 4,261,668,118 tokens = FW 42.11% / DCLM 39.87% / Cosmopedia 8.03% / Wikipedia 9.99%, persona included.
  The caps bind because the train split has only 3.49B FW+DCLM. Cosmopedia 8.03% is a nominal PPS overshoot of the 8% cap
  (0.03 pp, accepted, stated here). VAL view: `.../g1_view_capped_20261018/val/` (receipt val_general.view_receipt.json, index
  val_general.view_doc_ordinals.npy, index sha256 7cd311ad...36f2fb9, spec sha256 03434de6...520f8228): 99,941,136 tokens,
  88,087 docs, same mix (FW 42.17 / DCLM 39.92 / Cosmo 7.96 / Wiki 9.95%), holdout bit 0 only, 0 locked-eval hits.
  Train and val are split views over the same root (holdout bit 0 = val). Locked-eval hits (holdout bit 1, 24 docs) are excluded
  from both.
- Knowledge families (simplewiki, facts from knowledge_v1): per-family EXPOSURE must not exceed L255's (repeated facts hurt:
  3x facts upsampling was worse on 2026-10-17). Compute their shares from the actual family token counts so that absolute
  facts/simplewiki tokens seen = L255's (2.8B x 0.16 and 2.8B x 0.06); `general` takes the rest. Record the computed shares.
- Expected general epochs ~2.2 (about 9.4B general tokens over 4.26B unique; vs ~3.6 of 0.96B for L231/L255). 10B tokens does NOT
  need 10B unique: 2.2 epochs is well inside the regime where repetition costs little; G2 is for the following run.

## Checkpoints
- ckpt_every 5,000, keep all (15 + final; check T: free space first).
- Extra kept checkpoints: step 20,600 (2.7B tokens: phase-2 branch point) and step 68,665 (cooldown start).

## Scoring (graded numbers; nothing from receipt final_val)
1. val_rescore_v1 fixed 1,024-seq set (same as every prior base) on final + the 20,600 and 68,665 ckpts.
2. G1 val view NLL (new held-out set; report alongside, never mixed with 1).
3. factual_likelihood_v1 (MC600 + free-form) on final.
4. SFT transfer: the current best SFT recipe (L97k ifc1 e1) on the final, IFEval-lite 5-seed pool + 48x128 efficiency.
Gate to adopt as the new base: val_rescore_v1 better than L255 by more than 3x the seed spread (0.006 -> > 0.018) AND MC600 not
worse than L255 beyond CI.

## Phase 2 (after the run; needs cooldown-from-checkpoint support, not built yet)
Decay branch from step 20,600 for 2,136 steps (10% of 21,360) = a 2.8B-token G1 model with matched schedule shape vs L255:
isolates G1 data quality from token count. ~25 min on one 4090.

## Risks / checks before launch
- Sampler v2 + view index path has CPU tests but no GPU run yet: the integration smoke (200 steps) must match the old-format
  tok/s within 5% and show sane loss.
- F: is ~31% slower than E: for big sequential reads (GLM test); training reads ~0.4 MB/s, so either is fine. Prefer E:/T: if
  space allows; WRX80 Lead decides the drive.

Done: (a), leaning — held-out answer facts are mostly present in the 81bf07a6 pretraining data and per-item coverage does not predict NLL (Spearman +0.15 [0.00,0.30] base, wrong sign for (b)); N64-specific facts are thin, so (b) is not excluded.
Commit: 3fa5e843

## What trained (ground truth)
- Base 81bf07a6 = g2b seed-1996-main final.pt, step 21900, 2.87B tokens seen, data `g2b-prod-frozen/p2` = P2 TRAIN: 789,952 docs, 3.62 GB, 851.8M unique tokens, ~3.4 epochs. 100% `dclm_edu0` (DCLM-edu web text); topic `retro_games_hardware` is 7,892 docs / 6.8M tokens = 0.8% (target was 35%).
- Scanned text: /Volumes/Vault/Agentic/Tensor64/working/corpus_admission_p2_v1/TRAIN.utf8.bin (sha in receipt.json). Base has no chat data (EOS 8.19 nats).
- chat1m SFT: chat1m_records.jsonl, 23,074 records (WRX80 T:/b-vi34-sqresume/), scanned as a second corpus.

## Method (cover.go, 22 s for the full pretrain scan)
Key words = answer content words not in the question (stemmed); anchors = question content words/bigrams; words in >20% of docs dropped. Coverage = docs where a 40-token window holds an anchor plus >= need of the key words (need = 50% or 100%), or a key answer 2/3-gram (CovNg). Null control: anchors borrowed from another item's question; Excess = Cov - Null.

## Results (pretraining corpus; held-out 200, 191 with usable keys; own-answer NLL nats/token)
| metric | items with cov>0 | median cov | rho vs base NLL [95% CI] | rho vs chat1m NLL | NLL by cov 0 / 1-9 / 10+ (base) |
|---|---|---|---|---|---|
| half the key words | 84% | 5 docs | +0.17 [0.02,0.30] | +0.10 [-0.05,0.24] | 3.56 (30) / 3.55 (79) / 3.94 (82) |
| all key words | 30% | 0 | +0.15 [-0.01,0.30] | +0.09 [-0.08,0.25] | 3.60 (133) / 3.70 (14) / 4.09 (44) |
| all keys, excess over null | 26% | 0 | +0.18 [0.02,0.32] | +0.14 [-0.02,0.30] | 3.60 (132) / 3.68 (15) / 4.23 (34) |
- Covered items have equal or higher NLL, not lower (higher-coverage items are generic/common-word answers). (b) predicts a clear negative rho; none found.
- By source (base NLL): fixed95 N64/persona items (86): half-keys 95% covered, all-keys 64%, 15/95 have zero doc coverage on both CovUni and CovNg; rho +0.06. panel391 general knowledge (105): half-keys 75%, rho -0.13 (half), -0.04 (all). NLL 4.03 fixed95 vs 3.47 panel391.
- Specific N64 facts are thin: e.g. G2B-002 RDRAM 12 docs, VR4300 clock 0, Transfer Pak 0.
- Sanity: train200 in the SFT corpus is 100% covered (half keys, 187/187), and chat1m NLL falls with that coverage (rho -0.77, NLL 0.78 at 10+ vs 1.78 at 1-9) while held-out is 24% covered in SFT with rho ~0. Train200 in pretraining: 47% covered, rho +0.07 base.
- The scanner is a bag-of-words proxy and over-counts; real coverage is at most what is reported.

## Decision
(a): the next lever is learning more from data already present (KD+CE t-train.5, tokens/epochs). Coverage is not the discriminating variable for item difficulty. Caveat for (b): the retro slice is 0.8% of pretraining tokens and exact N64 spec facts have 0-12 docs, so adding retro/N64 knowledge data may still help that slice; this test does not show it would.

Files: cover.go, analyze.py, results.json; raw per-item in /Volumes/NVM/Tensor64-Private/results/b-913l3-know-cover/.

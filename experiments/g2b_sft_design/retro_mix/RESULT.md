Done: (a) continued pretraining from 81bf07a6, 600M seen tokens, retro 35% (~560M est. unique retro tokens exist, ~21.5M N64-explicit); N64 slice capped at 4 epochs; ~2.5 GPU-h on a 4090 / ~4.2 h on a 3090 (est.). Gated on a rights/decontamination admission pass.
Commit: see git log (count_supply.py + RESULT.md)

## 1. Why P2 had 0.8% retro (ground truth)
- Cause: supply was never admitted, not a wiring bug. P2 selection drew only from the G1/G2 DCLM-edu pool: pool_receipt.json candidate_documents 986,494, all `dclm_edu0`; selection_receipt.json by_source {dclm_edu0: 789952}, by_topic retro_games_hardware 7,892 (0.80% of 851,765,788 tokens). Target stop was a token count (850M), not topic shares.
- corpus_admission_p2_v1/ADMISSION.md residuals: "Only DCLM source coverage; target curriculum shares not reached"; "Non-DCLM finite-English/rights candidates are unavailable in this indexed passing pool."
- extend_train.py (P1 lineage) keeps P1's 43,778 docs and fills to 850M with the rights-gated, G2-verified pool; topic_bp from CURRICULUM_SPEC_v1.json (retro 3500) is only reported in mix_report.json, never used as a sampling quota.
- The retro scrape (retro_20261020, 2026-10-20/21) was never registered in the admission pool; its rights note is "no blanket training licence", so the rights gate excluded or never saw it.
- Paths: /Volumes/Vault/Agentic/Tensor64/working/corpus_admission_p2_v1/{receipt.json,ADMISSION.md,mix_report.json,selection_receipt.json,pool_receipt.json,extend_train.py}; contract_v1/CURRICULUM_SPEC_v1.json. Beads: b-913l.8 is the only retro hit.

## 2. Supply (unique tokens; chars/4.2 estimate, frozen tokenizer not run on Mac; count_supply.py)
| source (private, /Volumes/NVM/Tensor64-Private/working/t64-corpus/) | est tokens | N64-explicit | rights |
|---|---|---|---|
| retro_20261020/scrape/gamefaqs/normalized.jsonl (166,003 passages, policy-screened) | 552.4M | 21.3M (path/title has N64) | author-owned guides, no blanket training licence; private only |
| retro_20261020/screened/*.jsonl (IA mags/manuals: GamePro, EGM, Ultra64 Programming Manual, SM64 guide, ...) | 2.4M | 0.25M | IA scans, per-item; private only |
| P2 retro_games_hardware (already in base) | 6.8M | few | DCLM |
| nintendo_power (catalog 618, 156 issues selected) | 0 (metadata only, no text) | 0 | not cleared |
| scrape/bbs_text (textfiles.com 7z, 416 MB), community_wiki + datacrystal (24+76 MB), ocr pilot, retro_magazine_scans (2.5 GB) | not counted (archives/not normalized) | n/a | private only |
- Retro total ~560M est. unique >= 100M (the (a) bar); N64-explicit ~21.5M < 30M. The N64 count is path-based and undercounts the "title" archive; true N64 is probably higher but unmeasured.
- GameFAQs is walkthrough/move-list prose, not hardware spec facts (RDRAM, VR4300 clock, Transfer Pak). Spec facts need synthetic/curated text. Not counted; none found as ready corpus.

## 3. Corrected run
- Start: continue from 81bf07a6 (a), not fresh. 3.4 epochs of general text are already paid for, and the know_cover test shows retro exposure, not general data, is the gap. Fresh (b) would cost 2.87B tokens, ~11.8 h (4090) / ~19.9 h (3090 est.) for the same retro content.
- Seen 600M tokens = 4,578 updates (131,072 tok/update: 16x32x256, bundle.json). Mix:
  - N64-explicit 86M (21.5M x 4 epochs, the cap) = 14.4%
  - other retro (GameFAQs non-N64 + IA text) 124M, ~0.23 epoch = 20.6% -> retro total 35%
  - replay from P2 (science 25 / narratives 20 / conversation 15 pro-rata) 390M = 65%, <0.5 epoch of the 851.8M unique
  - persona 5% stays out: P2 has 14 persona docs and none in supply; Q&A comes from SFT.
- LR: base ended at 2e-4 (lr 0.002, min_lr_frac 0.1, WSD cooldown 15%, QAT int4, warmup 100). Continuation: re-warm 100 updates to 4e-4 (0.2x peak), hold, WSD cooldown over the last 15% to 4e-5; QAT on from step 0 (base finished QAT); AdamW state reset, seed 1996.
- GPU-hours: measured 67,386 tok/s at step 200 of g2b-canary-200-gpu0-v2 (WRX80 E:\Tensor64, RTX 4090, 16x32 micro-batch, cumulative incl. compile). RTX 3090 not measured; assume ~0.6x = 40k tok/s (assumption). 600M = 2.5 GPU-h (4090) / 4.2 h (3090).
- Needed first: a row-4 admission pass for the retro sources (rights note, English filter, decontamination against fixed95/panel391/sealed items; GameFAQs may hold answers to N64 items) and a Mac-side token count with the frozen tokenizer.
- Control arm: same 600M tokens with the P2-proportional mix at the same LR, to separate extra training from retro content (2.5 GPU-h more).

## 4. Evaluation
- Held-out answer NLL with experiments/g2b_sft_design/cond_gap/cond_gap_nll.py (own/mismatched), reported separately for fixed95 (N64/persona, base 4.03) and panel391 (general, base 3.47), for 81bf07a6, control arm, retro arm.
- Pass: fixed95 own-NLL down >= 0.30 nats vs control and panel391 not worse than +0.05 vs control; mismatched-question gap does not shrink.
- Then the sealed scorecard once, on the winning arm. Fail on fixed95 with supply confirmed means the facts are absent, so go to (c) and synthesize spec text.

## Decision
(a). Supply is ~560M est. retro (above 100M) but N64-explicit is only ~21.5M, so cap at 4 epochs and treat spec-fact text as the open gap. Flip to (c) if the admission pass leaves under 30M clean N64-relevant tokens. Rights: all sources private, no release.

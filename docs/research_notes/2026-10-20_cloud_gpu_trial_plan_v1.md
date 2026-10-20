# Cloud GPU trial plan v1 (T64 Lead, 2026-10-20 00:15 PDT; NO SPEND AUTHORIZED YET)

Owner words (verbatim, 2026-10-20 ~00:05, mid-turn): "Would it help our training effort in any appreciable way if I added my two 8GB 3070 and an 8GB 2080 to a machine? What about AMD cards? I have multiple Vega units, an RX 5700XT, multiple RX 580, etc. Alternatively, is there a cloud GPU offering that could be compelling for the type of performance we need?"
Selector (verbatim): "Scope a cloud trial plan, I'm asking without the hardware install being the issue. I have plenty of PSUs and PCIe switches if there is benefit."
Earlier decision (2026-10-18 owner questions Q10): "not yet; revisit when a run > ~2 days" (H100 ~$3.99/GPU-h, B200 $6.69-7.99 then). This plan is the scoped test that would tell us when that rule should flip.

## 1. What the trial must answer
1. Tok/s per GPU and per dollar on OUR recipe (112M-817M params, bf16 autocast, QAT INT4, looped core, Engram) on RTX 4090 vs H100 (vs B200 only if H100 earns it). Small models may not saturate an H100: the cloud only pays if H100 tok/s >= (H100 price / 4090 price) x the 4090's tok/s, roughly 4-9x at the 2026 snapshot prices.
2. Reproducibility: does a Linux cloud run land within the local seed-noise band on the same data and seed?
3. Operational cost: minutes from "approved" to first step, upload time, what the queue would need to treat cloud lanes as lanes.
Decision it feeds: whether cloud lanes (many cheap 4090s for parallel proxy arms, or one multi-GPU node for a final-quality run) replace or add to local GPUs, and the new threshold for the 10-18 "run > ~2 days" rule.

## 2. Design (small, paired, no new science)
- Reference arm: W5 X0 control (L255 recipe, 112.1M params, 200M tokens = 1,526 steps at 64 x 256 x 8; local 126k tok/s, peak 8.81 GB). Local fixed-val NLL (val_rescore_v1, seed 1996, n1024): 3.4332 (train seed 1996) and 3.4318 (seed 1997), so seed noise is ~0.0014 at 200M tokens (0.0089 at 50M).
- Step A, throughput (about 100 steps each, no full runs): X0 (112M), X2 (817M, 20.1 GB) and one mid arm, on RTX 4090 and H100 80GB; B200 only if H100 >= 3x the 4090 tok/s. Record tok/s, peak GB, steps to first batch.
- Step B, paired repro: X0 200M run on a public-only token stream (section 4), same argv, seed 1996, on the cheapest GPU that fit step A, and the same run locally on the WRX80 3090 from identical bytes. Pass = |delta fixed-val NLL general| <= 0.01 (looser than the 0.0014 seed floor on purpose: Linux attention kernels differ from the Windows build), with both curves archived.
- Pre-register pass/fail before launching; negative results are kept.

## 3. Cost (estimate from the Oct 2026 search snapshots; prices spread widely, re-quote at launch)
RTX 4090 about $0.34-0.74/h; H100 about $2.5-5/h; B200 about $3.7-8/h. Plan: about 1 h 4090 + 1.5 h H100 + optional 1 h B200 = about $5-15. Proposed hard cap $20 prepaid, per-second billing preferred, instance destroyed at the end of each step, a kill rule at 1.5x the estimated runtime.
Parallel-lane arithmetic if step A is good: 8 rented 4090s for a day is about $65-140, i.e. 8 extra proxy lanes with no hardware.

## 4. Data and provenance
Upload only: repo at a commit SHA, the frozen 8K tokenizer (SHA-256), and a public-only token stream (about 1-2 GB: FineWeb-style web text and TinyStories, plus a val slice cut from the same public stream). Per-source license and "may leave the building" check by the Lead before any upload. Never upload: the locked-eval sets and exclusion lists, the persona/teacher-generated corpora, anything from Tensor64-Private or the private n64-research mirrors. Return: logs, checkpoint, SHA-256s; then delete the instance and any bucket.
Credentials: the owner creates the account and the prepaid cap; the key lives outside git under /Volumes/NVM/AI Agent Runtime/state/ and is never printed.

## 5. Provider pick
Luna research-survey (owner 2026-10-20: route research to Luna with goals): shortlist RunPod, Vast.ai, Lambda and any per-second-billed 4090+H100 provider on Linux containers with SSH and object upload; criteria = price, availability, data-egress terms, upload bandwidth, reliability, account friction. No signup or spend by Luna.

## 6. Local 8 GB cards (owner: install is not the issue; only benefit counts)
Benefit is real but modest and class-limited. X0 peaks 8.81 GB at micro-batch 64, so on 8 GB it needs micro-batch 32 with accum 16 (config only). Estimate (spec ratios, UNMEASURED): a 3070 runs about 0.25-0.4x a 4090, so about 35-50k tok/s and about 1.2-1.6 h per X0 200M run vs about 26 min on a 4090: useful for seed replicates, X0-size proxy arms, fixed-val rescoring, IFEval/MC600 generation and Qwen 0.8B-2B scoring; not for 800M-class arms or 10B-token runs. 2080 (no bf16) and AMD (no ROCm support for Polaris/Vega/RDNA1, no bf16) are out. Two 3070s add about +0.6 4090-equivalents. A 30-minute benchmark once a card is in a machine would replace these estimates. Not started: owner did not select the install check.

## 7. Gate before any spend
A selector whose option text states the cap, providers and steps; right before the paid run I re-read that text verbatim (fleet rule 9ec4fde) and run only if its conditions hold. Execution by Luna under a task file with the kill rule and an authorized receipt to the Lead. Nothing is spent by this document.

## 8. Cheaper lever to try first (no spend)
Training is eager PyTorch (no torch.compile, no CUDA graphs; only fused AdamW). A profile of the 112M looped step on a local GPU may show launch-overhead-bound kernels; a 1.3-2x tok/s gain would multiply every GPU we own. This is the open "optimize the kernels for the MoR training" ask (cursor O-052); next step = Luna profiling task when a GPU slot is free, gate = 100-step loss equivalent within noise.

# Next actions — toward a coherent model at ≥1 token/second on the physical N64

VERIFIED-AT: 2026-12-01T03:55Z (UTC, Mac Studio 10.0.1.200). Repo HEAD: da39ace7f5aa4a5e8114f20d3bd4479008015d3f. Companion: state-of-model.md (same dir) for the numbers these actions act on.
Citation style: `repo:<path>:<line>` = /Users/tech/NVM/workspaces/Tensor64/repo (main); `handoff:<path>:<line>` = /Users/tech/NVM/workspaces/Tensor64/handoffs/.
Feasibility key (Studio-only rule, PROTOCOL rule 0): **[S]** = doable on this Mac Studio alone; **[H]** = needs another host (Mac Pro console/SC64, Flux GPU, WRX80) or an owner physical action; **[S+H]** = mixed.

Ranking rationale: the ≥1 tok/s speed bar is already met or near-met physically (1.284995 tok/s measured on the current model, repo:docs/research_notes/2026-11-11_path_to_2toks/05_plan.md:7; Pebble-25M 1.031 tok/s analytic, repo:docs/research_notes/2026-11-26_n64_upsized_design.md:18). **Coherence is the binding failure** (G2-A 7/20 < 10/20, repo:docs/research_notes/g2a_sampler_decision.md:5; shipped model loops 32/32, repo:docs/research_notes/2026-11-14_model_quality_focus_plan.md:239). So coherence levers rank first, with the single cheapest physical measurement (Pebble mode C) kept at #1 because it converts the whole plan from analytic to measured and is blocked only on an owner power cycle.

## 1. Power-cycle the N64 console and physically run the staged Pebble-25M demo ROM (mode C)
- **What:** one console session running the already-built/staged Pebble-25M ROM (W6 pack `65a59682…`, ROM 20,414,464 B, 8 MiB pak required) with PEBBLE_* telemetry; report measured tok/s and RDRAM high-water against the frozen 0.969924 s/token (1.031 tok/s) prediction.
- **Why / evidence:** cheapest path from ANALYTIC to MEASURED-PHYS and calibrates every TN estimate (repo:docs/research_notes/2026-11-26_n64_upsized_design.md:264-266, :18); host demo is coherent-but-repetitive at 28.797 ms/token (repo:docs/research_notes/2026-11-26_n64_upsized_design.md:17,:24-28); both 2026-11-27 physical attempts failed because the console is not executing — "power cycle needed" (repo:docs/research_notes/2026-11-26_n64_upsized_design.md:30-40).
- **Prerequisites:** owner physical power cycle of the console (it is on the Mac Pro); SC64 hold/lease free (last released 2026-11-26T08:46Z); ROM identity pins unchanged (repo:docs/research_notes/2026-11-26_n64_upsized_design.md:15).
- **Feasibility:** **[H]** — console + SC64 sit on the Mac Pro (rule 0) and the power cycle is an owner action; Studio can only prepare/verify afterward.
- **Effort:** S — one ≤45-min console session + power cycle; prep already done.
- **Success readback:** `ls /Volumes/NVM/Tensor64-Private/results/2026*/pebble25*/run_receipt.json` (on Mac Pro) shows a receipt with `physical_measurement_taken: true` and PEBBLE_* tok/s lines; then a repo doc lands it: `git -C /Users/tech/NVM/workspaces/Tensor64/repo grep -n 'MEASURED-PHYS' -- 'docs/research_notes/*pebble*'` returns ≥1 line.

## 2. First real SFT pilot on the shipped lineage (fix the no-SFT root cause)
- **What:** run the planned first SFT pass on all existing chat labels from the stable checkpoint, score on the frozen panels; this attacks the diagnosed root cause of incoherence.
- **Why / evidence:** root cause found 2026-11-14 (b-913l.2, fd676915): "the shipped `81bf07a6` never got SFT. The stage was skipped because the chat supply was empty … 0/32 greedy answers stop and 32/32 loop … the model is effectively a base model, so area D (chat supply) is the first lever" (repo:docs/research_notes/2026-11-14_model_quality_focus_plan.md:235-243); gate context repo:docs/research_notes/g2a_sampler_decision.md:5.
- **Prerequisites:** stable checkpoint + bundle pinned (lead); existing chat labels (~38k produced vs 5M design, repo:docs/research_notes/2026-11-14_model_quality_focus_plan.md:12,:96); GPU0 4090 lease per owner policy; fixed95/panel391 panels sealed and untouched.
- **Feasibility:** **[H]** — needs WRX80/Flux GPU (rule 0); Studio-only prep (recipe, scripts) is possible.
- **Effort:** M — ~1–3 days (SFT pass ≈1.8 h on a 4090 per plan :35, plus scoring).
- **Success readback:** new checkpoint row in the bpb harness showing stopped/95 > 0 and loop rate down vs the 0/95 baseline: `git -C /Users/tech/NVM/workspaces/Tensor64/repo grep -n 'stopped/95' -- docs/research_notes/tiny_published_quality.md` gains a row, or a new scorecard doc: `git -C /Users/tech/NVM/workspaces/Tensor64/repo log --oneline -1 -- docs/research_notes/ | head -1`.

## 3. Build the quality scorecard + two-judge blind eval baseline for `81bf07a6`, D640 step 50000 and Pebble-25M host
- **What:** implement area A of the quality plan: one scorecard with separate dimensions (coherence, correctness, relevance, persona, length/format, EOS/loops), two independent local judges + small blind owner sample, κ per dimension, paired-seed CIs; score the three candidates as baseline rows.
- **Why / evidence:** "No quality score exists for this ROM" (repo:docs/research_notes/2026-11-14_model_quality_focus_plan.md:13); rubric frozen ≥10/20, κ≥0.60 (repo:docs/research_notes/2026-11-14_model_quality_focus_plan.md:44); judge protocol fixed 2026-11-19: "judge is DeepSeek max or Web High, not LFM3 (owner: too weak)" (commit adb5793cf; repo docs under docs/research_notes/); candidates' bpb baselines repo:docs/research_notes/tiny_published_quality.md:17,:20,:21.
- **Prerequisites:** console-identical integer outputs or host greedy outputs per candidate; sealed panels (fixed95/panel391/ARL) accessible — they live in Tensor64-Private (Mac Pro NVM, rule 0); two judge endpoints (W680 Sabi / WRX80 DeepSeek).
- **Feasibility:** **[S+H]** — harness code and scoring math can be built on Studio, but panels/checkpoints and judge hosts are off this Studio, so execution needs another host or lead-run access.
- **Effort:** M — 2–4 days.
- **Success readback:** a committed scorecard JSON/doc with per-dimension scores and κ: `git -C /Users/tech/NVM/workspaces/Tensor64/repo grep -rn 'kappa' -- 'docs/research_notes/*scorecard*' 'docs/research_notes/*blind*'` returns ≥1 line.

## 4. Freeze and run the D640 clean-story continuation (t-train.48, PREREG draft)
- **What:** lead freezes the DRAFT preflight (pin start checkpoint + bundle, decide seen-token target, approve arm S supply, decontamination scan) and runs the matched 1M-token story vs current-data arms on the D640 lineage.
- **Why / evidence:** prereg staged 2026-11-26 with decision rule (repo:docs/research_notes/2026-11-26_d640_clean_story_preflight_prereg.md:1-6,:75,:89-101); D640 step 50000 (7.35B tok) is the strongest D640 checkpoint on record (repo:docs/research_notes/tiny_published_quality.md:21); story-ending probe is the sensitive discriminator (repo:docs/research_notes/2026-11-26_d640_clean_story_preflight_prereg.md:83-84).
- **Prerequisites:** lead-owned pins (R1 seen-token target — 7.63 updates is thin; R3 start checkpoint; R2 human-heavy redraw option), decontamination scan vs fixed95/panel391/ARL, 4090 lease (repo:docs/research_notes/2026-11-26_d640_clean_story_preflight_prereg.md:73-95).
- **Feasibility:** **[H]** — GPU 4090 run (WRX80/Flux); Studio can do the CPU preflight steps (a)–(d) if data access were available, but the frozen supplies live off-Studio.
- **Effort:** M — ~1 GPU-day + eval.
- **Success readback:** matched-arm result doc with the decision rule applied (story-ending 448-bucket fraction up; fixed95 Δ≤0.05; panel391 Δ≤0.10): `git -C /Users/tech/NVM/workspaces/Tensor64/repo grep -rn 'arm S' -- 'docs/research_notes/*d640*'` returns a result (not just the PREREG draft).

## 5. Build TN-1M int8 CPU-resident: host oracle → pack → ROM → mode A physical run
- **What:** train TN-1M (1.13M params, 1024 BPE, 1 epoch on the 851.8M admitted corpus + ~10% narrative replay), pass the bit-exact host-oracle gate, pack, and run mode A (CPU-resident, 64 greedy tokens, three sessions) on the console.
- **Why / evidence:** lowest-risk N64-native path with ≥1 tok/s headroom: ANALYTIC 1.50–3.75 tok/s across the two measured CPU GEMV rates (repo:docs/research_notes/2026-11-26_n64_upsized_design.md:107,:115-117); training cost 0.09 GPU-hours (repo:docs/research_notes/2026-11-26_n64_upsized_design.md:207-216); console run plan with acceptance gates already written (repo:docs/research_notes/2026-11-26_n64_upsized_design.md:225-249).
- **Prerequisites:** 1,024-token BPE trained on TRAIN bytes only (repo:docs/research_notes/2026-11-26_n64_upsized_design.md:198-200); host C == PyTorch int8 bit-exact gate; pack sha pinned; console power restored (see #1).
- **Feasibility:** **[S+H]** — tokenizer/training on a GPU host (minutes–hours), ROM build host-side with the N64 toolchain, mode A physical run on the Mac Pro console.
- **Effort:** L — ~1 week end-to-end including eval and physical session.
- **Success readback:** mode A session with bit-exact ids/CRCs vs oracle and median tok/s ≥1 recorded in a repo doc: `git -C /Users/tech/NVM/workspaces/Tensor64/repo grep -rn 'MEASURED-PHYS' -- 'docs/research_notes/*tn1m*' 'docs/research_notes/*tiny*'` returns ≥1 line.

## 6. Verify the run2 final checkpoint (fresh load/content) + Stage A BPB/KL
- **What:** load `final.pt`/`latest.pt` (step 23,000) fresh, confirm optimizer/sampler/RNG state, then run Stage A BPB/KL and the teacher comparison with disclosed known matches.
- **Why / evidence:** handoff action #1: "Fresh load/content verification of the final checkpoint has NOT been done" (handoff:tensor64-lead-packet-2026-11-30.md:13,:20,:167); run2 complete at 3,014,656,000 tokens with zero nonfinite (handoff:tensor64-lead-packet-2026-11-30.md:77); also resolves contradiction 4 in state-of-model.md (is run2's checkpoint the shipped/D640 lineage?).
- **Prerequisites:** Flux access opened by owner (rule 0); do not repurpose the 3090 without owner direction (handoff:tensor64-lead-packet-2026-11-30.md:13,:136).
- **Feasibility:** **[H]** — Flux W680 only.
- **Effort:** S–M — hours.
- **Success readback:** a repo doc recording the load receipt (step/optimizer/sampler/RNG confirmed) and Stage A BPB/KL: `git -C /Users/tech/NVM/workspaces/Tensor64/repo grep -rn 'Stage A' -- 'docs/research_notes/*run2*'` returns ≥1 line.

## 7. Register production Q6 multi-position decode as a timing result (calibration + Tick registration + production schedule)
- **What:** run the defined calibration route (N arm at M=1/2/4/8, SP-DMA fits per direction/size/address class, exact production-Q6 group timing, held-out cells), then register the Tick prediction and run the production-shaped PI+SP+RSP schedule.
- **Why / evidence:** Q6 correctness passed physically 2026-10-29 but "NOT YET REGISTERABLE as a timing result" and "no production-shaped (PI + SP + RSP) schedule has run" (repo:benchmarks/n64/rsp_multipos_i4_probe/RESULT.md:3,:32); the calibration route and missing costs are enumerated (repo:benchmarks/n64/rsp_multipos_i4_probe/RESULT.md:65-71); multi-position RSP decode is the speed path for the current model.
- **Prerequisites:** console access (Mac Pro) + SC64 lease; calibration ROM runs before any registration (repo:benchmarks/n64/rsp_multipos_i4_probe/RESULT.md:67-71).
- **Feasibility:** **[H]** — physical console on the Mac Pro.
- **Effort:** M — 2–3 console sessions.
- **Success readback:** strict verifier accepts a registered receipt (status line in the probe RESULT flips from NOT YET REGISTERABLE): `git -C /Users/tech/NVM/workspaces/Tensor64/repo grep -n 'REGISTERABLE' -- benchmarks/n64/rsp_multipos_i4_probe/RESULT.md` shows an accepted/registered entry.

## 8. Scale chat/persona supply to ≥1M labels and fix the corpus mix targets (the data lever behind #2/#4/#5)
- **What:** scale the Q&A factory (Sabi reviewer + DeepSeek/GLM beside it) to the 250k then 1M label shards, ground answers in TRAIN sources, add multi-turn conversations; rebalance admission toward the unmet curriculum targets.
- **Why / evidence:** labels at ~0.8% of the 5M target (repo:docs/research_notes/2026-11-14_model_quality_focus_plan.md:96); "bulk chat supply to at least 1M labels (b-913l.6)" is the named next step (repo:docs/research_notes/2026-11-14_model_quality_focus_plan.md:243); all five mix targets unmet — retro 0.798% vs 35%, persona 0.001% vs 5% (repo:docs/research_notes/2026-11-26_n64_upsized_design.md:180-187); matched score confirms "data and capacity matter more than teacher choice" (repo:docs/research_notes/2026-11-14_model_quality_focus_plan.md:29).
- **Prerequisites:** factory scaling with local-model review; rights-cleared sources; lead admission sign-off (admission is lead-owned); corpus bytes live in Vault/NVM (rule 0) for any re-encoding work.
- **Feasibility:** **[S+H]** — label generation/review can run on Studio local models (Sabi/DeepSeek-class), but admitted-corpus access and admission decisions are off-Studio/lead-owned.
- **Effort:** L — multi-day, continuous.
- **Success readback:** admission record showing ≥1M labels and mix targets met (or the explicit accepted shortfall): `git -C /Users/tech/NVM/workspaces/Tensor64/repo grep -rn '1M labels\|targets' -- 'docs/research_notes/*admission*' 'docs/research_notes/*corpus*'` returns an updated row.

## Parallel cheap lever (not ranked, do alongside #2/#3)
Sampler re-tune on the dedicated selection panel per new checkpoint — "It costs nothing on the console and is the fastest quality lever" (repo:docs/research_notes/2026-11-14_model_quality_focus_plan.md:200-204); keep C-sampler bit-exactness. CPU-only, **[S+H]** (needs the checkpoint outputs), effort S.

## Not recommended now (and why)
- INT3 numerics: demoted under the quality focus (repo:docs/research_notes/2026-11-14_model_quality_focus_plan.md:186-192).
- Thinking tokens: keep off at ~1 tok/s (30 reasoning tokens ≈ 30 s/answer) (repo:docs/research_notes/2026-11-14_model_quality_focus_plan.md:206-209).
- Diffusion/mamba2: parked — no K=M cell beats the 2.825 tok/s AR baseline (handoff:tensor64-lead-packet-2026-11-30.md:80).
- Repurposing the Flux 3090 or any GPU lease without owner direction (rule 0 + handoff:tensor64-lead-packet-2026-11-30.md:136).

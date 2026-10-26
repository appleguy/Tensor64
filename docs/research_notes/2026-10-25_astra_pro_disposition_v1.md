# Astra reports at GPT-6 Extra High: disposition (v1, in progress)

Scope and authority. Owner go relayed by fleet-operator 6:17 PM PDT (three prompts, in order, at most 3 messages plus 2 follow-ups); level changed from Pro to GPT-6 Extra High (level 4 of 5) and the daily cap overridden for these three prompts by the owner's selector answers about 7:2x PM PDT on 2026-10-25. Sent with zd from the zagent-lead worktree at commit b95d84bf (exact model and level recheck at send time; page-checked model GPT-6, level Extra High). The ChatGPT and fleet pause stay in force outside these three.

Rule for every answer: a proposal until each cited fact is re-read against the repository note it names. Claim labels are the answer's own (DATA, CITED, DERIVED or INFERENCE); the verdict column is mine (verified, wrong, unverifiable). Times come only from Tick or the console, never from the answer.

Prompts and packets: `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/astra_pro` (prompt files 01, 02, 03; send outputs send1b, send2, send3). No packet was attached to any prompt; prompts 2 and 3 are self-contained summaries.

## Threads
| order | prompt | zd task | thread | sent (PDT) | model / level | turns used | state |
|---|---|---|---|---|---|---|---|
| 1 | CPU stage cost bend, FFN 1152 to 960, console probes | 20261025-192350-85b5 | https://chatgpt.com/c/6adeb9bf-40e4-83e8-b8c6-07f811d8ab8b | 7:23 PM | GPT-6 / Extra High | 1 | answered by 7:50 PM (answer.md, 105 lines) |
| 2 | Trial flaw audit and statistics re-derivation | 20261025-192432-a9ba | https://chatgpt.com/c/6adeb9e8-7318-83e8-9d8e-f31d69230d2a | 7:24 PM | GPT-6 / Extra High | 1 | answered 7:43 PM (review.md; result.json) |
| 3 | Architecture slate with kill tests | 20261025-194611-19f1 | https://chatgpt.com/c/6adebefc-0f08-83e8-bcd4-3b9f81c4a8a4 | 7:46 PM (first try refused 7:24 PM by the cap of 2 threads at once; sent when answer 2 freed a slot) | GPT-6 / Extra High | 1 | waiting |

Budget used: 3 of 3 messages, 0 of 2 follow-ups.

## Known wording flaw in prompt 1 (sent; the answer resolved it, no follow-up)
Prompt 1 says "10 blocks (5 groups x 2 layers x 2 loops)". The model has 10 unique blocks (5 groups x 2 layers) applied twice, 20 applications (the same loose phrase is in the two Tick console result notes). Stage times are per token summed over all applications. A follow-up is worth its cost only if the answer divides stage times by 10 or by 20 per block in a way that changes a mechanism's prediction.

## Answer 1: CPU stage cost bend (zd 85b5, answer file state/zd/20261025-192350-85b5/answer.md)
Answer's top finding (INFERENCE, its label): first suspect VR4300 direct-mapped D-cache set conflicts between the FFN scratch buffers, GEMV output and quant state (a gate+up pair that stops fitting 8 KiB is part of it, not a stand-alone 4 KiB rule); second suspect an instruction-cache layout interaction (lrintf history); then code-generation threshold at F/64 = 16, bus phase with DMA, RDRAM placement. Its own strongest counterdatum: ACT saves 11.67 then 11.10 ms (near linear) although it reads gate and up and writes ff, which argues against a pure "vectors fit" story. It resolved the block-count wording itself ("10 unique layers, potentially 20 applications").
Six probes in its order: F1024 unchanged; F960 with an unused 4096 B pad between gate and up; same with 8192 B; F960 text pad +2048 B; F960 with one independent DMA start retimed; F1088 unmodified, held out (registered signature: quant 34.99, epilogue 28.90, norm 36.97, QEN 100.86, CPU 332.24 ms; tolerances +-2 ms are engineering, not intervals). Tick form: access-schedule cost (elements, chunks, clean misses, dirty evictions, I-cache conflicts, bus term) with a cache-tag simulation; interim fallback keeps linear scaling plus a labelled -6.30 ms stage event; no general threshold F <= 1024.
My re-read (7:51 PM, against the prompt tables and the repo):
| claim | verdict |
|---|---|
| CPU saves 18.68 then 23.94 ms (extra 5.26); RSP 44.92 and 44.89; residuals +1.92, -0.32, -7.81 | verified from my tables (my prompt said -7.82: unrounded) |
| stage deltas and extra second-step saving per stage (gemv -1.33, act -0.57, quant +1.84, epilogue +3.20, norm +1.26; sum 6.30) | verified |
| gate+up pair 7,680 / 8,192 / 8,704 / 9,216 / 10,752 B; width shifts 768 / 1,536 / 2,304 B = 48 / 96 / 144 lines; F/64 = 15, 16, 17, 18, 21 | verified |
| every number in the 1024 and 1088 upper-cost and relieved table (quant, epilogue, norm, QEN, CPU 326.02 / 320.76 / 332.24 / 326.98) | verified by re-deriving the stated slope rules |
| probe 2 overlap 3,584 B; probe 3 no overlap | verified (up starts 3,840 + pad after gate) |
| linear high-water crosses the strict tier at about F=1118 | verified (1,117.9) |
| e_state holds gate, up, ff as consecutive float arrays (e2e_core.h 59-66); swiglu and norm_quant call sites (e2e_core.c 370-388) | verified in the files |
| norm_quant uses lrintf | verified (kernels/norm_quant.c 39-41) |
| builder has --ffn and --text-pad but no generic data-pad flag | verified (scripts/build_heldout_x5_v6.py 898 and 904; no data-pad flag found); probes 2, 3 and 5 need new builder work |
| SKILL.md sections "Workflow" and "Key CACHE operations" | verified (n64-vr4300-cache-management/SKILL.md 22 and 33) |
| runtime base addresses of gate/up/ff/q6 | unverifiable here (the answer says so too; needs ELF/runtime addresses) |
No claim found wrong. Disposition: a proposal. It matches the existing plan (1024 and 1088 first) and adds three new probes that need builder changes; paused with the rest of the console work. Nothing changed in Tick. No follow-up spent.

## Answer 2: trial flaw audit (zd a9ba, answer file state/zd/20261025-192432-a9ba/review.md)
Verdict (its label): REVISE BEFORE GPU SPEND. Statistics: F_k values right; sigma_plan = sqrt(2) x sigma_run x F_k is right only if the KD/CE SD ratio and correlation give sqrt(2); CE-only seeds do not identify the paired KD-minus-CE SD; delta = max(0.010, 3 x sigma_run) WRONG as a practical-importance bar (keep 0.010 fixed, judge resolvability separately); exact one-sided sign flip at 5 pairs rejects only if all five favour KD (1/32), at 8 at most 4 of 256 assignments (4/256 = 0.015625); alpha 0 at 3 pairs and total 0.05 coherent under sign-exchangeability; document-level bootstrap is not seed-level noise. Ranked risks: teacher test contamination, cached-target replay, first-piece projection semantics, mask selection, LR-lambda coupling, GPU card and restart confounding, scoring window, the 79 flagged documents, early looks, equal tokens vs GPU hours. It also proposes copy-ready replacement text, 200-step drill gates and near-free diagnostics, and cuts (no descriptive arms, no unproven-lineage Gemma scoring, retire old synthetic powers).
My re-read (7:51 PM):
| claim | verdict |
|---|---|
| F_k = 2.116936, 1.727587, 1.557575, 1.353273 (chi-square 0.20 quantiles 0.446287, 1.005174, 1.648777, 3.822322) | verified (scipy) |
| 0.8^(1/5) = 0.9563525; z = 1.709843 | verified |
| sign-flip floors 1/8, 1/32, 1/256; 0.01875 x 256 = 4.8 so at most 4 assignments | verified |
| 0.45 x 0.81 = 0.3645; 0.45 x (0.88 to 0.91) = 0.396 to 0.4095 | verified |
| old synthetic powers (27.5 and 72.0 percent) cannot be reproduced without the generator | agrees with my own record: those came from assumed SDs |
| sigma_G formula sqrt(1 + r^2 - 2 rho r) x sigma_CE | verified (standard) |
| ranked risks and replacement text | INFERENCE; not checkable as numbers. Cross-check against draft v3 (2e0590ef) is the next step |
Conflict with my draft v3: the answer says delta must NOT scale with sigma_run (draft v3 has delta = max(0.010, 3 x sigma_run)). Both can be right for different questions: the draft's rule protects against calling a within-noise gain practical; the answer's point is that a practical-importance bar should not move with noise and that resolvability is a separate check. Not decided here: t64-training and the owner own the freeze. Proposed edits worth taking at once (cheap, no cost): call the KD term a projected-target KL surrogate until common-event semantics are shown; add the mask-rate and difficulty audit; add the LR and lambda overlay; require exact cache-target identity in the drill. Others (cutting the descriptive arms, removing the early 5-versus-8 selection) change the owner-approved design and wait for them.

## Answer 3: architecture slate
Pending. Facts to check: RDRAM high-waters 8,126,704 / 7,677,408 / 7,228,056 B against the 7,597,480 B tier; the MAC counts in the prompt against the Tick geometry notes; the INT3 24.8 percent tile claim (kernel tile 1,032 B).

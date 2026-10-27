title: Tensor64 overnight report, 27 October
summary: The Lightning-teacher plan is written, reviewed and partly measured on a stand-in model, but no teacher run has started because wrx-lead has not given a start time. The student champion does not fit the strict memory budget in any of eight modelled variants. The console boots our test ROMs but sends nothing to the host. ChatGPT Web works at High; Pro and Extra High are locked on the account.

Status at 8:20 AM Pacific. Plain words; the exact evidence is in the linked notes. Anything marked "proposal" came from a ChatGPT Web thread or a Luna desk study and has not been confirmed by a measurement. Numbers marked "host" were measured on the Mac CPU, not on the console.

## 1. The short version
- **Teacher match:** the plan for matching the Nemotron-3.5-Lightning-30B teacher on our 16K tokenizer is written, independently reviewed and partly measured on a 4B stand-in model. No teacher quant has run and no logits are collected, because wrx-lead has not given a start time. Every Lightning measurement waits on that.
- **Student fit:** the MoE plus Engram champion does not fit the strict RDRAM budget in any of eight modelled variants. The closest is 20,976 bytes over (context 128, head streamed, half-size expert staging). It needs another lever before it can claim a fit.
- **Console:** after your power-cycle, reseat and four colour tests, the N64 runs our ROMs but nothing reaches the host over USB. The multi-position kernel measurement is blocked on that.
- **ChatGPT Web:** works at High. Pro and Extra High are locked on the account. Twelve new threads and three follow-up turns ran; every answer is archived and checked.
- **Mistakes:** a reviewer lane found real errors, two of them mine, and they are fixed.

## 2. What I need from you
1. **TV readout.** The console shows a screen titled "SC64 M path + ROM_WRITE A/B". Type, in chat, rows A1 to A4 and B1 to B4 (the C+ old, Cmode old, C- restore and M sr values), U before and after, u before and after, and the original ROM_WRITE value. Do not cycle power. Default: the multi-position measurement stays blocked.
2. **ChatGPT account.** Unlock Pro and Extra High, or say High is fine. Default: High.
3. **First Lightning quant build.** advisor-lead told wrx-lead both 4090s are authorized; a direct nudge to wrx-lead would help. Default: it waits.

## 3. Teacher match on the 16K tokenizer
- **Fact:** our 16K vocabulary is an exact subset of the teacher's (16,382 of 16,384 entries). The first-piece projection map is built: 130,073 of 131,072 teacher rows map, checksum c4400d84.
- **Measured, tokenization only:** on the 64 evaluation documents, 14.48 percent of student rows have no teacher state (85.52 percent aligned). My first count said 14.31 and the reviewer corrected it.
- **Stand-in model Dory (4B, same tokenizer), host:**
  - It scores 0.9756 bits per byte against 0.8259 for Qwen3.5-35B on the same 64 documents.
  - Copying the 16K rows with no training costs +0.369 bits per byte (16 documents).
  - Loops 1, 2 and 4 on those 16 documents: 0.9960, 0.9885, 0.9877, so loops barely change raw text.
  - **Head-only healing** on about 30,000 training tokens did not recover anything: 1.3600 against 1.3575 untrained, native 0.9885. Unaligned rows improved by 0.010 and aligned rows lost 0.013. The damage sits in the hidden states, not the head. Embedding healing is untested; a state-divergence diagnostic is running.
- **Decision proposal** (ChatGPT High and Sol agree): first-piece projection plus normal training loss is the single confirmatory arm. A chunk-likelihood loss is exploratory, and healing the teacher is a diagnostic, not the first trial. A 0.010 bits-per-byte gain needs about 0.258 bits of improvement per unaligned row, a demanding bar.
- **Freeze:** the independent review of t64-training's freeze packet is NO-GO for any data, executable or GPU freeze. Two executable blockers it found were fixed overnight (the architecture-file argument and the KD weight schedule). Still open: the leakage reruns, re-encoding the Q16 data with the 16K tokenizer, and a cache format decision. t64-data finished the Q16 provenance table; it is not a disjointness receipt, and the cross-scans against Stage A and B are still running.

## 4. Quant and logits
- **Why the existing file does not fit:** the 25.43 GB Q4_K_M quant came from Q4_K falling back to a bigger type on our expert rows (2688 and 1856 are not multiples of 256).
- **Proposal:** IQ4_NL on the routed experts and BF16 elsewhere, 20.96 GB without the unused multi-token block, predicted peak 20,789 MiB against the 21,504 MiB gate (a 715 MiB margin; analytic only).
- **Ready for wrx-lead:** a package with the build order, a private disjoint calibration text, a cache writer (its math tests pass on the Mac CPU, and its validator now checks stored probabilities) and the measurement plan.
- **Not done:** no quant built, no teacher run, no logits. The 3090 also needs a GLM-offline window you agree.

## 5. Student design and physical fit
- **Memory:** the champion with a 256-token context and a resident rank-128 head is about 9.55 MB in the additive estimate, against 7.60 MB strict and 8 MiB physical. All eight modelled combinations are over strict. Levers: context 128, streaming the head, smaller expert staging, the 8K head, or dropping the separate 16K input embedding.
- **Cartridge image:** with the 16K input embedding it is 970,880 bytes over its envelope.
- **Engram:** 805,317,632 parameters, 427.8 MB on SD, eight sector reads per token. Proposal: pack 15 rows of 34 bytes per 512-byte sector, with a physical pass line of 8,000 microseconds at the 95th percentile.
- **Red-team (proposal):** reopen the champion's exclusivity by adding a matched plain-dense and a matched shared-loop comparator. If only two arms are trained, keep the champion and the shared-loop one. t64-training accepted the three-arm slate.

## 6. Multi-position decoding (your diffusion question)
- **Ranking, from the Luna Max study and an independent ChatGPT audit:** a multi-token head with exact verification, a resident drafter, a resident looped block, diffusion last. For the champion, expert loads and Engram reads grow with the number of positions.
- **Correction to what I told you:** tile-level multi-position probes already existed from 2026. Only a production-shaped kernel was never measured.
- **Host replay:** a prompt-lookup drafter is weak (at most 0.29 accepted tokens per step). A student multi-token head would cost 17 to 41.5 KB.
- **Tick** can now price several positions per weight pass (opt-in, with the expert-union and per-position Engram terms). The physical probe is blocked by the console fault.

## 7. Console
- **Colour tests:** magenta (boots), green (8 MiB RDRAM passes), green (USB init true), green and cyan alternating (the guest sends). The host receives only status bytes, never a guest packet.
- **Ruled out:** host environment, macOS version, listener choice, RDRAM, video. The 10-26 positive control captured 2,150 lines with the same flow, but its deployer version was not logged.
- **Proposal from the source audit:** the cartridge's USB output may be resetting or in power-save and discarding packets. The best remaining comparison is the missing 10-26 deployer binary.

## 8. ChatGPT Web test
- **Route:** advisor-lead's `chatgpt-web` front. High works. mac-lead added Extra High and a Pro alias to the driver; the account page still shows them as "Locked, opens access options", so nothing above High can run until you unlock it.
- **New threads (12):** cross-tokenizer match, quant recipe, leakage review, program red-team, cache codec, QAT with KD, head residency, domain mixture, freeze-packet review, multi-position audit, console debug diagnosis, plus the pre-registration follow-up re-asked as a new thread. Follow-up turns worked on the quant, leakage and red-team threads.
- **Useful returns:** the Q4_K_M root cause, a NO-GO list with two executable blockers, leakage patches (20 tests pass in a scratch copy, applying to t64-training), a cache codec (50 passing tests), the matched-comparator design and Engram I/O pass line, and a ranked test list for the console fault.
- **Pro:** no Pro or Extra High answer exists, so your "choose the Pro ones wisely" question is open. I held the Pro-intended packs and sent them at High.

## 9. Who did what tonight
| Lane (model) | Produced |
|---|---|
| Study seat (Luna max) | Multi-position study, host acceptance replay, student multi-token head design |
| Tick lane (Luna xhigh) | Multi-position pricing, loop sweep, champion byte map, eight-cell RDRAM matrix, expert-union and Engram terms |
| Console lane (Luna max) | Probe ROM, failed captures, a set of diagnostic ROMs, screen-readout ROM, all raw evidence kept |
| Pipeline lane (Luna xhigh) | WRX quant and cache package, validator and writer fixes |
| Healing lane (Luna max) | Healing package, first head-only run, diagnostic in progress |
| Reviewer lane (Luna xhigh) | Verified or corrected plan claims, probes and commits; found the evaluation-panel training mistake |
| Sol seat (Sol High) | Two bounded answers: teacher-match decision and two-card healing feasibility |
| t64-training, t64-data | Freeze packet and trainer fixes; provenance table for the Q16 data |

## 10. Mistakes caught
- My unaligned share (14.31 percent) was wrong; the correct value is 14.48 percent.
- I said the 16K tokenizer was identical to the Super VL one; it differs at 12 entries.
- I said multi-position had never been measured; tile-level probes existed.
- The healing package trained on the evaluation panel; fixed.
- The cache validator did not compare stored probabilities; fixed.
- One ChatGPT thread's second turn was blocked by a stale draft; re-asked as a new thread.

## 11. Next 24 hours (default plan)
1. wrx-lead: flat IQ4_NL fit probe, then the quant ladder, then the three first teacher measurements.
2. t64-training: apply the leakage patch, re-encode Q16 with the 16K tokenizer, rerun the audits, ready the CE-only control request.
3. Console: continue only after a guest packet is captured.
4. ChatGPT Web: Pro and Extra High packs when unlocked; otherwise Pro-intended questions at High.

## Spoken
Overnight we wrote and reviewed the plan for matching the Lightning teacher on our sixteen thousand word tokenizer, but nothing has run on the teacher yet because the W R X machine has not given a start time. The student champion does not fit the strict memory budget in any of eight variants, and it needs another change. The console runs our test programs but sends nothing back to the Mac, so the multi position measurement is blocked. Chat G P T works at the High level, and Pro and Extra High are locked on the account. I need you to read one screen on the console, unlock Pro if you want it, and nudge W R X to start the first quant.

# Tensor64 overnight report for the owner, 27 October 2026

Written by t64-codesign. Status at 07:40 AM Pacific; the final lines are filled in at 8:12 AM. Plain words; the exact evidence is in the linked notes. Everything marked "proposal" came from a ChatGPT Web thread or a Luna Max desk study and has not been confirmed by a measurement.

## 1. The short version
- The teacher is settled in plan and not yet in practice: the plan for matching the Nemotron-3.5-Lightning-30B teacher on our 16K tokenizer is written and reviewed, but no teacher quant has run yet. The WRX side (wrx-lead) did not give a start time, so every Lightning measurement is waiting on it.
- Student design: the MoE + Engram "champion" does not fit the strict RDRAM budget in any of eight modelled variants; the closest is 20,976 bytes over (context 128, head streamed, half-size expert staging). It needs another lever or a smaller option before it can claim a fit.
- The physical console is still not producing guest debug output after your power-cycle, reseat and three colour tests; the guest runs, the host receives nothing. The multi-position kernel measurement is blocked on that.
- ChatGPT Web works at High. Pro and Extra High are locked on the account ("Locked, opens access options"). Thirteen new threads and six follow-up turns ran; the answers are archived and checked.
- A reviewer lane found real mistakes, including two of mine, and they are fixed.

## 2. What I need from you
1. Unlock Pro and Extra High on the ChatGPT account, or say High is fine. Default: High.
2. Type the TV readout when you are up (the console-runner staged a screen ROM; instructions below). Default: the report lists the multi-position measurement as blocked.
3. Tell wrx-lead (or advisor-lead) to start the first teacher quant build on the 4090, if advisor-lead's relay did not already reach it. Default: it waits.

## 3. Teacher match on the 16K tokenizer
- Fact: our 16K vocabulary is an exact subset of the teacher vocabulary (16,382 of 16,384 entries). The first-piece projection map is built (130,073 of 131,072 teacher rows; checksum c4400d84).
- Measured (tokenization only, 64 evaluation documents, host CPU): 14.48% of student rows have no teacher state to learn from (85.52% aligned). My first count said 14.31%; the reviewer lane caught it.
- Dory proxy (4B, same tokenizer), host CPU: it scores 0.9756 bits per byte against 0.8259 for Qwen3.5-35B on the same 64 documents. Copying the 16K rows with no training costs +0.369 bits per byte (16 documents). Loops 1, 2, 4 on 16 documents: 0.9960, 0.9885, 0.9877. First CPU head-only healing run (about 30,000 training tokens): no recovery (1.3600 vs 1.3575 untrained, native 0.9885); unaligned rows improved by 0.010, aligned rows lost 0.013. The damage sits in the hidden states, not the head; embedding healing is untested.
- Decision proposal (ChatGPT High and Sol, consistent): first-piece projection plus CE is the single confirmatory arm; the chunk-likelihood loss is exploratory; healing the teacher is a diagnostic, not the first trial. A 0.010 bits-per-byte global gain needs about 0.258 bits per unaligned row, a demanding bar.
- Pre-registration draft, QAT/KD arm spec and matched three-arm slate are in the freeze packet drafted by t64-training; the review verdict is NO-GO for any data, executable or GPU freeze until the leakage fixes, the 16K re-encoding and the teacher measurements are done.

## 4. Quant and logits (the thing you asked for first)
- Why the existing teacher file does not fit: the Q4_K_M quant is 25.43 GB because Q4_K falls back to Q5_0 on our expert rows (2688 and 1856 are not multiples of 256). Proposal: IQ4_NL on the routed experts and BF16 elsewhere, 20.96 GB without the unused MTP block, predicted peak 20,789 MiB against a 21,504 MiB gate (a 715 MiB margin; analytic only).
- Ready for wrx-lead: a package with the build order, a private disjoint calibration text, the cache writer (math tests pass on the Mac CPU), and the measurement plan (commit 0d629780 and fixes).
- Not done: no quant built, no teacher run, no logits collected. The 3090 additionally needs a GLM-offline window agreed with you.

## 5. Student design and the physical fit
- Champion at context 256 with a resident rank-128 head: about 9.55 MB RDRAM in the additive estimate, against 7.60 MB strict and 8 MiB physical. The full eight-cell matrix is in the plan note; nothing fits strict. Levers: context 128, streamed head, smaller expert staging, the 8K head, or dropping the separate untied 16K input embedding.
- The cartridge image with the 16K input embedding is 970,880 bytes over its envelope.
- Engram: 805,317,632 parameters, 427.8 MB on SD, eight sector reads per token; proposal for a sector-aligned layout (15 rows of 34 bytes per 512-byte sector) and a physical pass line of 8,000 microseconds at p95.
- ChatGPT's red-team (proposal): reopen exclusivity of the champion by adding a matched plain-dense and a matched shared-loop comparator; if only two arms, keep the champion and the shared-loop one.

## 6. Multi-position decoding (your diffusion question)
- Luna Max study ranking: multi-token head with exact verification, a resident drafter, a resident looped block, diffusion last. An independent ChatGPT audit agrees and adds that, for the champion, experts and Engram reads grow with the number of positions.
- Correction to what I told you earlier: tile-level multi-position probes already existed from 2026; only a production-shaped kernel was never measured.
- Host replay: a prompt-lookup drafter is weak (at most 0.29 accepted tokens per step). A student multi-token head would cost 17 to 41.5 KB.
- Tick can now price several positions per weight pass (opt-in); the physical probe is blocked by the console fault.

## 7. Console
- You power-cycled and reseated the SC64 and Expansion Pak. Colour tests: solid magenta (boots), green (8 MiB RDRAM passes), green (USB init true), green/cyan alternation (guest sends). The host receives only status bytes, never a guest packet.
- ChatGPT's source audit (proposal): the cartridge's USB output may be resetting or in power-save and discarding packets; the missing 10-26 deployer binary is the best single comparison. A screen-readout fallback ROM is staged; it needs you to read the TV once.

## 8. ChatGPT Web test, in numbers
- Route: advisor-lead's `chatgpt-web` front over the old driver. High works. mac-lead has since added 'Extra High' and a Pro alias to the driver (zagent 4a82c852, fail-closed); the account page still shows them as 'Locked, opens access options', so nothing above High can run until you unlock it.
- Threads (new): cross-tokenizer match, quant recipe, pre-registration follow-up (as a new thread), leakage review, program red-team, cache codec, QAT with KD, head residency, domain mixture, freeze-packet review, multi-position audit, console debug diagnosis. Follow-up turns worked on the quant, leakage and red-team threads; the first thread could not take a second turn (stale composer draft) and was re-asked as a new thread.
- Useful returns: the Q4_K_M root cause, the NO-GO list with two executable blockers (now fixed), ready leakage patches (20 tests pass in a scratch copy), a cache codec with 50 passing tests, the matched-comparator design and the Engram I/O pass line.
- Not Pro: no Pro or Extra High answers exist, so the "choose Pro wisely" question is open; I held the Pro-intended packs and sent them at High.

## 9. Luna and Sol lanes tonight
(table filled at 8:12)

## 10. Mistakes caught (mine and others)
- My unaligned share (14.31%) was wrong; correct value 14.48%.
- I said the 16K tokenizer was identical to the Super VL one; it differs at 12 entries.
- I said multi-position had never been measured; tile-level probes existed.
- The healing package trained on the evaluation panel; fixed.
- The cache validator did not compare stored log-probabilities; fixed.

## 11. Next 24 hours (default plan)
1. WRX: flat IQ4_NL fit probe, then the quant ladder, then the three first teacher measurements, once wrx-lead starts.
2. t64-training: apply the leakage patch, re-encode the Q16 data with the 16K tokenizer, rerun the audits.
3. Console: continue only after a guest packet is captured.
4. ChatGPT Web: Pro/Extra High packs when unlocked; otherwise Pro-intended questions at High.

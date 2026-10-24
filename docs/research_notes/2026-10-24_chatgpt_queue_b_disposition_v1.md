# ChatGPT queue B (d01-d11) disposition table (t64-codesign, started 2:26 PM PDT 10-24)

Queue: `chatgpt_tasks_20261024b/` (11 task files, owner authority 1:3x PM: "Use 10 dispatches to help the distillation work, question assumptions, go deep, start building, make sure we haven't missed any more modern models"; "Prioritize bottoming out the distillation ones, but don't let any of them drop"). Driver: `zd_thread_driver.py --workers 2` (cap 2 live threads), results in `/Volumes/NVM/AI_Agent_Runtime/state/zd/<task id>/`; repo-work arrives as a diff on a leased worktree, reviewed here and cherry-picked with `-x`.
Rule: a ChatGPT result is a proposal until I re-read its cited facts. **accepted** = fact re-read (or reproduced) and the change is right; **rejected** = fact wrong or change not wanted; **open** = not yet checked, or needs another lane. EXTERNAL-UNVERIFIED = d-thread's outside citation that I did not fetch.

## Status

| id | thread (zd id) | state at 2:26 PM PDT | disposition |
|---|---|---|---|
| d01 model sweep | 20261024-132159-702d | first answer + turns 2-6 done (STATUS: CONTINUE), turn 7 running | **partly harvested** (below); re-open for turns 7+ |
| d02 arms evidence | 20261024-132159-d740 | first answer STATUS: DONE; follow-up turns 2-6 CONTINUE, turn 7 running | **amended** into both arm drafts (Amendment 1); turns 2-7 not yet read |
| d03 cross-tokenizer fixtures (repo-work) | queued behind d01/d02 (2-thread cap) | not started | open |
| d04 assumptions audit | queued | not started | open |
| d05 tokenizer assumptions | queued | not started | open |
| d06 MoE/Engram teacher use | queued | not started | open |
| d07 soft-label cache audit (repo-work) | queued | not started | open |
| d08 paired-seed power (repo-work) | queued | not started | open (arm drafts get Amendment 2) |
| d09 Tick arm pricing (repo-work) | queued | not started | open |
| d10 independent review of my v3 deliverables | queued | not started | open |
| d11 dual-issue gap + stopwatch ROM (repo-work) | queued | not started | open |

## d01 findings (`model_sweep_v1.md`, `model_sweep_v1.json`, turns 2-6; evidence `state/zd/20261024-132159-702d/`)

| # | Finding | Check I made | Disposition |
|---|---|---|---|
| 1 | Add LiquidAI/LFM2.5-24B-A2B-Base to the base candidate manifest | Hub API (read-only): exists, rev 9156f24f, created 2026-10-09, not gated, tokenizer.json present (sha c4687c00..., identical to LFM2.5-8B). Stage "Base" is the repo name; I did not read the card. Q4 fit is ChatGPT arithmetic only | **accepted as candidate**; runtime (Lfm2Moe on WRX), Q4 residency and full-logit speed UNVERIFIED |
| 2 | Add inclusionAI/Ling-3.0-tiny-base (7.9B stored / 1.3B active, KDA + gated MLA MoE) | Hub API: rev bab7297f, created 2026-08-11, tokenizer.json present (sha 69b270ec...). Compat measured (tokenizer note Part 2): 81.40% / 89.79% boundary coverage at 8K / Qwen-mix 16K | **accepted as candidate**; kernel/runtime support for KDA/MLA UNVERIFIED |
| 3 | Dory1.0-4B-BF16 only on a separate post-trained behaviour track, never mixed into base BPB rank | Hub API: created 2026-10-16, 3.98B params, tokenizer present. Track split matches v3 base-only policy | **accepted as proposal**; t64-training decides whether the track exists |
| 4 | LFM2.5-8B-A1B-Base has an upstream tokenizer.json (my Part 1 disqualification was a local-cache gap) | Hub API + fetched with owner OK (selector "Yes, tokenizer files only"): sha256 equals the Hub LFS hash | **accepted; disqualification reversed** (tokenizer note Part 2) |
| 5 | OLMo-Hybrid-7B tokenizer is byte-identical to OLMo-3-1025-7B's (the "PROXY" row was the real tokenizer) | sha256 of my local proxy file == freshly fetched Hybrid file (73fd5254...) | **accepted; PROXY label dropped** |
| 6 | Gemma-4-26B-A4B Base and -it tokenizer.json differ; do not attribute Gemma BPB without tokenizer revision | My local Gemma file sha == Hub Base-repo hash (12bac982..., rev 24548b62); Qwen (fe000e3e..., rev 0f081307) and Nemotron (623c3456..., rev 434456c9) also match | **accepted fact, no change** to the measured rows |
| 7 | LFM boundary coverage 81.44% (8K) / 88.55% (16K) via the unchanged compat script | Re-ran the script on the same 1,920 excerpts: identical to ChatGPT's numbers (also teacher kept 97.94/98.89%, exact occ 81.86/90.14%) | **accepted, reproduced** |
| 8 | Large models fail the one-24GB-GPU rule on stored size (Kolibri-1 78B, Ling-3.0-flash-base 124B, Step-3.5-Flash-Base 197B and no tokenizer file there, Trinity Large 398B, MiMo-V2.5 310B/1T, DeepSeek V4 ...) | Spot-checked 3 of ~15 against the live API: Kolibri-1 78.1B, Ling flash 127.49B, Step-3.5-Flash-Base 197.76B with no tokenizer.json; Apertus-8B gated=auto, Mellum2 12.15B | **accepted on size (3 re-read, rest not re-checked)** |
| 9 | Apertus-v1.5-8B-base, Mellum2.1-Thinking, Cohere/IFM/Tencent/Gemma-E2B/E4B items are WATCH, not additions | Not re-read except Apertus (gated auto) | **open**: WATCH list only; a gated fetch needs an owner decision (access friction, not a licence gate) |
| 10 | P1 special-token hazard: under `shared-specials-v1` the LFM teacher PAD (124893) maps to student PAD id 1 and `<|endoftext|>` (124895) to student id 0; config EOS is `<|im_end|>` 124900 | Ran the repo's `teacher_p1_map.py` on the pinned LFM tokenizer and the frozen 8K student, logits dim 128,000, with `--eos-pair 124900:0`: shared kept {124893:1, 124895:0, 124900:0}, 124,896 mapped rows, 2,983 padded rows, sha dbb39d2a... = ChatGPT's reported digest | **accepted: hazard reproduced.** Proposed opt-in policy `lfm-eos-only-v1` (drop PAD and secondary endoftext, keep config EOS; expected digest 812a6c02...) is **open**: not implemented; historical maps untouched |
| 11 | Matched-tokenizer paired test LFM8 vs LFM24 (same tokenizer sha) as the cleanest new causal question; the intervention is checkpoint selection, not parameter count | Tokenizer identity verified; the experiment itself is a hypothesis | **open, mailed to t64-training as a candidate; GPU admission and the KD pause gate it** |
| 12 | Methodology: judge teachers on target-domain held-out text, KD-minus-CE gain per end-to-end GPU-hour, keep post-trained track separate | Agrees with v3 protocol | **accepted** (t64-training owns the protocol) |
| 13 | Turn 4: `marginalization_fixture.py:marginal_next` is not a general exact marginaliser; `whole_token` vs `first_piece_P1` naming; canonical-prefix stability is a diagnostic | Not yet re-read against the source | **open** |
| 14 | LFM2.5-24B "release" is Oct 13 (announcement), Hub createdAt Oct 9 | EXTERNAL-UNVERIFIED | **open** (provenance wording only) |

Artifacts: compat result JSON in Private `teacher_landscape_20261023/tokenizer_compat_v3_20261024/result_new_teachers_d01.json` (sha 400eb709...); pinned tokenizer files in `AI_Agent_Runtime/tmp/t64-codesign/tokx/tk/pinned_20261024/` (scratch); P1 maps built for the check are scratch in `tmp/t64-codesign/harvest-b/p1/`, not admitted anywhere.

## d02 findings (`arms_evidence_v1.md` + turn files)
Full claim table and the changes proposed are in Amendment 1 of `2026-10-24_arm_prereg_draft_instruction_mix_v1.md` and `2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md`. Summary:

| # | Finding | Disposition |
|---|---|---|
| 1 | SmolLM cooldown: instruct data + Cosmopedia upsampling "no significant improvements" | **accepted, downgraded**: verbatim at blog line 170, but the sentence does not name a model size, so "at <=200M" is not established |
| 2 | Branch all arms from the 160 M-byte checkpoint with optimizer state (2.5x cheaper: 320 vs 800 M bytes per seed, ANALYTIC) | **accepted as proposal** to t64-training |
| 3 | Low-dose arm (1% of total bytes in the last 20%) alongside the 10% arm; placebo of equal non-dialogue prose | **accepted as proposals** |
| 4 | Copy-span (16/32/64/128), needle and format diagnostics; host state-precision oracle for the SSM before any N64 claim | **accepted as proposals** (new eval work) |
| 5 | Eight-block d512 hybrid geometry (Mamba2 in blocks 2, 6) | **rejected**: frozen trunk has 5 physical layers (compact trunk manifest) |
| 6 | Third seed 1998, +-1% parameter matching, ctx 512/2K transfer checks | **open** (seed count waits for d08) / **not adopted** (matching, contexts) |
| 7 | Falcon "3.2 s/token" is Ares guest time, not physical | **accepted, re-read** (HANDOFF_FALCON_RSP_SCAN line 43) |
| 8 | "SSM ranked 4th" could not be located | **resolved**: `T64CS_HYBRID_DESIGN_AND_50K_STUDY_2026-10-11.md` lines 108-117, an author-ranked option list, not a measurement |
| 9 | Turns 2-7 (design corrections, scorer/exposure invariants, assistant-score fixture) | **open**: not read yet |

## Update log
- 2:26 PM PDT: d01 + d02 first-pass rows written; d03-d11 not started.

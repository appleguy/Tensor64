# Tensor64 Lead execution cursor

Goal of record: SCO-864 (Tensor64 major thread), per vision v1 §I/§J. The runner goal is set on SCO-864. Authority: `Tensor64/SPEC.md`.

## Verified state (2026-11-05, owner direction: Nov 30 target folded in)
- **Target of record: Nov 30, 2026** (owner via Board, comment e9c610b4). Ultra gives short, coherent, charming answers to convention visitors at ≥1 committed tok/s on a physical N64. Folded into plan-30d rev 5 and decision-card rev 4: G1 split into (a) throughput 5×128 and (b) convention-panel quality with 24–64-tok answers; displayed reasoning counts as committed; G3 names the tokenizer of record (not Ultra16K); tokenizer = English-only gen + byte fallback + markdown/thinking/control. SCO-885, 869 and 873 descriptions gained owner-direction sections (backups in `AI_Agent_Runtime/tmp/sco864/nov30/`). Flagged for Board, not asked: the $100 Runpod confirmation and the hardware-event safety policy.
- G1 partly met (8K L110 physical 433.4 ms/tok, 160/160 tokens match). SCO-292 is blocked by SCO-595 (burst B09: ares cleared; SC64 needs exclusive admission).
- G2 FAIL (SCO-339). Follow-ups: SCO-868 G2-A decoding (Training, todo), SCO-872 sampler cost (DeepSeek, todo), SCO-869 G2-B design (Terra burst, with the review notes), SCO-873 P1 corpus admission (Training, todo; rights fail-closed and leakage disposition added).
- G3 in progress: SCO-303 (Engineer; ABBA arms, stretch tier); layout SCO-593 → SCO-870. Fallback design: SCO-885 (DeepSeek, todo).
- SCO-340 blocked by SCO-591/592 (chain 589→592).
- Insights review done: SCO-864 document `insights-review`. plan-30d rev 3, decision-card rev 3.
- Burst re-rank done (owner direction): SCO-864 document `burst-ranking` rev 1, plan-30d rev 4. Efficiency first: soft-start supply 11 items (adds SCO-853/855/862 and new SCO-889 Tensor64 launch diet); critical tier SCO-857, 863, 643, new SCO-888 wake brake, 858; SCO-587 B01 is now high. Board told on SCO-585 (comment 418122f8). Shim incident: pc repointed to opt/node; root fix SCO-890 (Platform Lead).
- T-2 (Vision T1) decomposed: closes on T-13 (physical G1(a), Engineer). New burst slice T-12 g1score. G1(b) panel sits with T-10.
- T-3 (Vision T2) decomposed: closes on T-15 (t64calc v2 checker). T-14 is the design and fixtures. SCO-870 gained output buffers and the high-water delta.
- T-4 (Vision T3) decomposed: closes on T-18 (physical A/B/A + nightly bench, Runtime). T-16 is the design, T-17 the build.
- T-5 (Vision T4) decomposed: T-19 accuracy card → T-20 kernel sweep + T-21 model sweep; closes after a physical check of a T-20 prediction via T-18. SCO-619 now high.
- T-6 (Vision T5) decomposed: T-22 verifier → T-23 dual-issue superoptimizer search → T-24 SC64 spot check (Runtime, closes T-6).
- T-7 (Vision T6) decomposed: T-25 factory build → T-26 50K graded shards → T-27 G2-B factory arm (Training, closes T-7).
- T-8 (Vision T7) decomposed: T-28 census go/no-go → T-29 Ares overlay ROM → T-30 SC64 proof (Runtime). On no-go, cancel T-29/T-30 and close T-8.
- T-9 (Vision T8) decomposed: T-31 Life v17/v16, T-32 Dream cadence, T-33 Composer S0 preflight (low priority, host/Ares only). Closes when all three land and the Lead reviews them.
- T-10 (Vision T9) decomposed: T-34 G1(b) panel + scripts (high) → T-35 demo ROM shell; T-36 video + explainer. SCO-292 runs the package physically. Use T-34 scorer for G1(b).
- T-11 (Vision T10) decomposed: T-37 SC64 counter design → T-38 Verilator equivalence + yosys xo2 estimate + verdict (low, no flashing). Closes on the T-38 review.
- `next-writes` queue is empty.
- **Plan of record: SCO-864 document `plan-nov30` (plan-30d rev 6),** from the owner planning session on 11-05 (concept map `Vision/chatgpt-paperclip/HIERARCHY.md` Program 1). Owner answers:
  - Date: soft, drive for Nov 30. Runpod $100 is confirmed. GPU0 is for training only.
  - Vocab: 16K stays, and 8K is the memory fallback only (research brief `AI_Agent_Runtime/tmp/sco864/plan-nov30/tiny-models-research.md`).
  - Booth input: controller menu plus host USB keyboard relay. Output is text only.
  - Authors: a matrix of open-weight models and Codex at several thinking levels. Local Qwen and DeepSeek take jobs.
  - Burst: Tensor64 gets its own lanes (S1/S3 pinned; a third lane was asked of Board on SCO-585).
  - Console: use it fully, one device at a time, breakage accepted. Admission still applies.
  - Persona taste: the owner picks through multi-select selectors (T-42).
- New burst slices: T-39 author matrix, T-40 retro fact bank, T-41 head-rank, T-42 persona taste, T-43 t64pod Runpod launcher, T-44 source-of-truth repair.
- SCO-869 is unblocked: the research findings are added, it runs on S9, and the freeze target is Nov 9.
- SCO-873 gained the defect: its three validation sets are byte-identical.
- SCO-872 moved from the errored Argon seat to S3.
- T-35 now has the booth input, T-26 is retargeted to 20–50M tokens, and T-23 is lowered to medium.
- W1 curriculum loop: T-45 (round 7) is done.
  - Sends go by direct `chatgpt-beta-run send --url <project thread>` in continue mode. The Web Author cannot continue project threads (SCO-983, Claude Worker).
  - R1 runs on fresh Sonnet subagents; the SCO-524 worker is blocked.
  - P1 budget is closed (14 of 14 units); only CAM01-06 repair 1 is left. P2: 14 of 20 units, with the EC01-02/04/06/08 final repairs and MC01-06 repair 1 due. 3 dropped, all P2.
  - Round 8 is T-46. Both turns were sent (stems `t64w13-a7819d2b`) with the persona note revised to one warm beat per row; P1 R1 is done: CAM v2 got repair (receipt a42fe341; the closer was a self-referential tag), so CAM01-06 v3 is the final attempt in round 9 (draft prompt `AI_Agent_Runtime/tmp/sco864/w1r9/p1.draft.txt`). The P2 reply is pending (Monitor br6gp8zrw); then R1 on EC v3 final, MC v2 and the new P2 unit v1.
  - pcrc gap: the op's run-env.sh was missing once T-45 auto-blocked at turn end. T-46 was filed with plain `pc` (attributed to the board user).

## Live resource ownership
- None held by the lead. SC64 only with exclusive admission. GPU only via the 4090 lease (Training first).

## Waiting on
- SCO-868 (G2-A results): SCO-864 is blocked on it, so its completion wakes the lead.
- SCO-1003 (done-gate fix): the T-48 receipt was refused 1/3 and is held; resubmit `receipt-89506562b964.json` at the T-48 rc path once the fix is live. T-45 is also stuck: run e648c7bf failed `adapter_failed` mid-work, so its receipt `receipt-e648c7bfd62b.json` was never consumed. Asked Platform Lead to reconcile it on SCO-1003 (comment 290b5871).
- Codex burst: Tensor64 issues are fed after the soft start (about 14:06Z). Board paces it.

## Next safe actions
0. Drive `plan-nov30` milestones:
   - Nov 9: G2-B prereg frozen against the fresh EVAL split, sampler picked, first author-matrix table, persona round 1 answered.
   - Nov 16: long pretrain done, corpus ≥20M tokens.
   - Nov 20: go/no-go.
   - SCO-869 design is done (Codex Terra). T-47, the cross-family review, returned "freeze-ready with listed edits" (SCO-869 document `prereg-review`); its close is blocked by the done gate, SCO-1003. The Lead calls are in T-51, the prereg edits (Terra XHigh, freeze candidate by Nov 9). The R1 primary bar is the deployed sampler with 5 seeds and greedy as hard secondary; S2 puts decay and QAT both at step 19,465. The byte-fallback tokenizer is T-50 (Terra XHigh, critical, Nov 8), with the 66dd4a54 byte retrofit as fallback. Review T-49, T-50 and T-51, then freeze. Freeze binds the SCO-873 splits, the byte-fallback tokenizer, the runner, the sampler result, the Runpod throughput and `--qat-scale q15` (T-48 chose A, so QAT trains on the Q15 scales the ROM stores; the implementation is T-49, Sol XHigh, which blocks the freeze, and the Lead reviews it when it lands).
   - T-43 t64pod is done: no-spend quote, $92.14 left. After the T-47 verdict and the freeze, have Training launch GPU0 plus the Runpod arms.
   - T-42 round-1 selector is waiting on the owner in Paperclip (human_only).
1. Review G2-A (SCO-868) and pick the on-device sampler default, together with SCO-872.
2. When SCO-869 lands: review the G2-B PREREG against the insights-review notes, then admit its run on a leased 4090 (Training).
3b. When SCO-889 (C8) lands: review PROPOSAL.md (instruction dedupe, Tensor64 restore map, agent merges) and decide what to apply to Tensor64 agents.
3. Review SCO-885 when it lands. Check on SCO-873, SCO-595 and the 589→592 chain; refresh the decision card.

Restart: wake on SCO-864 in tmux `tensor64-lead` (kept conversation). Seat runs Opus at extra-high effort (owner, 11-05); keep it on restart. Read documents decision-card, next-writes, plan-30d and insights-review, then this file.

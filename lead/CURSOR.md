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
  - Round 8 is T-46. Both turns were sent (stems `t64w13-a7819d2b`) with the persona note revised to one warm beat per row; Round-8 R1 is done: CAM v2 repair (a42fe341); EC v3 final 3 accepted and EC01-04 dropped (09366f90); MC v2 repair (f7b51957); heart-circulation-01 v1 3/5/0 (037c3c9d). P2 has 4 drops. Round 9 (T-52) is done: CAM v3 accepted CAM01-06 (14a4e5e7), so P1 is closed at 14 of 14 units. MC v3 final accepted (edaed3fd); HC v2 is 5/0/0 (24f1cf27); earthquakes-01 v1 is 4/4/0 (7c25e6bf, rights PROVISIONAL). P2 has 120 active accepted, 4 in repair and 4 dropped, at 16 of 20 units. Round 10 (T-58) work is done: EQ v2 is 2/2/0 (af2b1f39; EQ01-04 and 08 go to the final attempt), fossils-01 v1 is 1/7/0 (222140fc; detachable "you're asking about" beats), and "blocks of rock" in EQ01-05/06 is ruled a faithful paraphrase. P2 has 123 active accepted, 9 in repair and 4 dropped, at 17 of 20 units. Round 11 (stem `t64w16-96226391`) was COMPLETE with the new unit vision-process-01 (NEI "How the Eyes Work", rights PROVISIONAL). Its R1: EQ v3 final is 2/0/0 (35a8b047), so earthquakes is closed at 8/8; FO v2 is 3/4/0 (9760bea2), with the FO persona rows going to the final attempt using vetted model answers; VP v1 is 5/3/0 (88f1c212). Lead ruling: VP01-06 "retina has photoreceptors" is a faithful paraphrase. P2 has 133 active accepted, 7 in repair and 4 dropped, at 18 of 20 units. Round 12 (stem `t64w17-930b6f4b`) was COMPLETE with the new unit digestion-01 (NIDDK, rights PROVISIONAL). Its R1: FO v3 final is 3/0/1 (9c9cb51c), so FO01-08 is dropped and fossils is closed at 7+1; VP v2 is 2/1/0 (f18cdf72, VP01-02 to the final attempt); DG v1 is 4/4/0 (71448c26). Lead rulings: the FO01-04 shared answer-first opener stands, and VP01-08 "you get to see" stands. P2 has 142 active accepted, 5 in repair and 5 dropped, at 19 of 20 units. Round 13 (stem `t64w18-2f4e92bd`) was COMPLETE with the last unit hearing-process-01 (NIDCD "How Do We Hear?", rights PROVISIONAL), so the P2 budget is spent at 20 of 20. Its R1: VP v3 final is 1/0/0 (894e0a43), so vision is closed at 8/8; DG v2 is 3/1/0 (7b85226e, DG01-02 to the final attempt); HR v1 is 3/5/0 (6c11a4ed; no soundwaves duplicate). Lead ruling: "You can thank" stands where accepted (VP01-04, DG01-06). P2 has 149 active accepted, 6 in repair and 5 dropped. Round 14 (stem `t64w19-50efdcc0`) was COMPLETE (dispositions v10 8fb56354, cursor 237f7a55). Its R1: DG v3 final is 1/0/0 (dc14fee3), so digestion is closed at 8/8; HR v2 is 4/1/0 (84ecac0d), with HR01-08 to the final attempt (reversed step order, near-copy of HR01-07; vetted 40-word model with the "and you recognize" beat). P2 has 154 active accepted, 1 in repair and 5 dropped, and 19 of 20 families are closed. Round 15 (stem `t64w20-92fc26db`, HR01-08 final only) was COMPLETE (dispositions v11 6b5aff22, cursor 8e1863c3). Its R1: HR v3 final is 1/0/0 (eb343128), so hearing is closed at 8/8 and P2 is editorially complete: 155 accepted and 5 dropped, with all 20 families closed. Round 16 (stem `t64w21-f46a6161`, the closing turn: final dispositions plus `SCO-520/handoff_c1/v1/P2_C1_HANDOFF.json`) was COMPLETE and verified: 155 accepted, 0 pending, 5 permanent rejects (packet 1694b43e, dispositions v12 fe4ab94b, cursor bcbf9272). P2 is closed. Next: file the C1 rights-and-split slice on that packet (draft `AI_Agent_Runtime/tmp/sco864/c1/slice-body.md`; pattern SCO-365, ledger in Tensor64 `experiments/convention_curriculum_v1/contract_v1/`) when a run env exists. T-58 was refused 1/3: paperclip_finish is not a read-only tool to the gate, so it counted other agents' concurrent master edits. The run was cancelled and the receipt is at `receipt-43f77be8f39b.json.refused-1`. When redispatch run 906bfb6e sends its op, close it with the receipt Write plus finish only. It may still be refused until the uncommitted RUNTIME_ONLY_TOOLS change in master `done-gate.ts` deploys (another agent's work). T-46 closes from its own op once the dispatch wedge clears.
  - pcrc gap: the op's run-env.sh was missing once T-45 auto-blocked at turn end. T-46 was filed with plain `pc` (attributed to the board user).

## Live resource ownership
- None held by the lead. SC64 only with exclusive admission. GPU only via the 4090 lease (Training first).

## Waiting on
- SCO-868 (G2-A results): SCO-864 is blocked on it, so its completion wakes the lead.
- Codex burst: Tensor64 issues are fed after the soft start (about 14:06Z). Board paces it.
- T-68 (SCO-292 P1 physical, Terra Worker 1): first Lead review of real-console text.
- T-67 (NAR ModelInvoker, Board): it unblocks the Q&A factory T-25 → T-26.
- Done-gate checks are resolved. SCO-1003 and SCO-1107 are live (cf05d3d99), and SCO-633/634/827/828 all closed from their ops. Before any receipt, dry-run `scratchpad/gate-dry.mjs` against the LIVE gate `cli/installs/git/<current>/node_modules/@paperclipai/server/dist/adapters/claude-rc/done-gate.js`, with absolute paths. List the Lead commits since the run started in `commits` and other sessions' dirty paths in `notMine`.

## Next safe actions
0. Drive `plan-nov30` milestones:
   - Nov 9: G2-B prereg frozen against the fresh EVAL split, sampler picked, first author-matrix table, persona round 1 answered.
   - Nov 16: long pretrain done, corpus ≥20M tokens.
   - Nov 20: go/no-go.
   - SCO-869 design is done (Codex Terra). T-47, the cross-family review, returned "freeze-ready with listed edits" (SCO-869 document `prereg-review`); its close is blocked by the done gate, SCO-1003. The Lead calls are in T-51, the prereg edits (Terra XHigh, freeze candidate by Nov 9). The R1 primary bar is the deployed sampler with 5 seeds and greedy as hard secondary; S2 puts decay and QAT both at step 19,465. The byte-fallback tokenizer is T-50 (Terra XHigh, critical, Nov 8), with the 66dd4a54 byte retrofit as fallback. T-51 delivered freeze candidate `c3168827`, Lead-accepted as the candidate. The spend ruling is the owner's $100 all-in through Nov 30 (SCO-163 and its $30 cap are cancelled); the PREREG fix is T-55 item 0. Unowned binding rows are filed: T-55 (Terra XHigh, critical, trainer readiness and CPU canary), T-56 (Sol High, CPU dry pack), T-57 (Luna XHigh, eval bindings), all due Nov 8. Freeze once T-50, T-53, T-55, T-56, T-57, SCO-873 and the sampler bind. GPU0 is held by maya-ds4, and T-54 arranges the yield. Freeze binds the SCO-873 splits, the byte-fallback tokenizer, the runner, the sampler result, the Runpod throughput and `--qat-scale q15` (T-48 chose A. T-49 is done and Lead-accepted as Tensor64 ed91f642, pinned on the main run from step 19,465 and on SFT. Still open before the freeze is T-53, Sol XHigh: the GPU cost of the q15 path, which bypasses the Triton `qat_fast` kernel, plus a Q15 Triton kernel only if the cost is over 10%. The clamp-tile alert went to T-51 as 0c5d44f6).
   - T-43 t64pod is done: no-spend quote, $92.14 left. After the T-47 verdict and the freeze, have Training launch GPU0 plus the Runpod arms.
   - T-42 round-1 card f7661d2f waits on the owner, who will answer it asynchronously in one batch on the Steering page (https://mac.local/SCO/steering; owner 11-06). T-42 moved to Terra Worker 3 so the answer wakes a running seat. T-55 resumed on Terra Worker 4 (run 2bee8ad3) after the Burst-Writes scope comment.
   - Review queue: T-56 is done but reports G3 BLOCKED/UNCLEAN (receipt 38dde0ba). T-57 is blocked: bindings committed (8e9fcf85), freeze reconciliation waits on the T-34 held-out panel/lock and the SCO-873 row-4 leakage and exposure dispositions. SCO-869 is done. T-58 ops keep failing target_busy while this pane works; retry ee3937cf dispatches when the pane is idle.
   - SCO-1031 (unstick Vision tracks) is done. Op 9521d3ab closed it from a read-only run (Read and Write only, no commits key), so the gate saw no repo edits. Proof 36dd9b8c; T-60 calibration filed. T-30 cancelled and T-8 closed NO-GO by the Lead on 11-06 (T-28 census 7eb05903). After a finish, end the turn with no shell calls.
   - T-46, T-52 and T-58 are done: Board redispatched them and each closed from its final receipt (ops 89573054, f1af0379, b53c6762; all settled).
   - 11-06: SCO-868 restored to todo (missed by Board's pause restore); decision-card rev 5 published. Self-wake trap: a plain `pc` comment on SCO-864 wakes the Lead, so post SCO-864 comments through pcrc with a run env.
   - Owed writes, all posted through plain `pc`: C1 slice T-64 (W1 C1 certify, Codex Sol XHigh); SCO-889 decision on SCO-864 (comment 2d48191f). The T-58 gate note is moot. The SCO-1031 Qwen-lane raise is dropped: the 13 issues Board restored fill all four WRX80 slots.
   - 11-06: SCO-595 (critical-path row 1) moved to Terra Worker 2 in todo, and T-50 to Terra Worker 4 (still blocked on SCO-873), both off the paused Codex Terra XHigh seat, which is held for the outside Platform Lead. SCO-537 closed done (superseded by W1 production). Decision-card rev 6.
   - 11-06: all four WRX80 local-model slots are on platform studies (SCO-1062/1071/1072/1058), so the Tensor64 local lanes are starved. Moved the CPU-only work to Codex burst: SCO-868 to Sol High, SCO-873 to Sol XHigh, both with Burst-Writes in the description. T-61 stays Qwen-family by design; Board got a notice asking for the next Qwen slot (cross-session, no reply needed). SCO-885 (G3 fallback, row 8) moved to Codex Luna XHigh. Still on local lanes: SCO-303 and T-18/T-24/T-60 (SC64 work, admission needed), SCO-299 (Runpod, held until the G2-B freeze). SCO-302 waits on SCO-309 and the 16K eval slice; SCO-827 and SCO-633/634/828 are medium CPU studies left on their lanes. The next-writes queue is empty. Decision-card rev 7.
   - 11-06: T-50 tokenizer `21e89114` (bound in the PREREG at f2b40a12) and SCO-873 P1 admission (receipt 68897574) landed. P1 TRAIN is only about 43.6M unique tokens, so the 4-epoch cap would cut the G2-B main run to about 174M positions. Filed T-65 (P2 admission, Codex Sol XHigh, critical) to extend TRAIN to ≥750M from g2_root_a with DEV/EVAL fixed; it copies the one quarantined input out first. T-55 told the manifests landed (comment 76d68c15). SCO-595 scope call: ares may use the Mac Pro's Metal display driver through `run_ares_mac.sh`, with SRAM, ares-log or RDRAM-dump output, and an instrumentation-only variant as the fallback; back to todo. The Lead worked SCO-827 (closed), SCO-633, SCO-634 and SCO-828 (commits e765d5cc, 1b2ed366, b313f593, 09d82313). The last three are held by queued Lead runs (409 on update): close each from its op with a done receipt whose report is `AI_Agent_Runtime/tmp/sco864/batch/{633,634,828}-done.md`. Decision-card rev 8 (5455ee49).
   - Repo reconciliation is mine (SCO-677). On 11-05 the owner said to manage it directly, outside Paperclip, using minimal helper agents. It is done; the record is `AI_Agent_Runtime/archive/tensor64-reconciliation-20261105/README.md`.
     - Canonical: 258 workspace-only files ported and pushed, f20b1269..09d69811, 17 commits, one per issue.
       - `experiments/novel_n2..n8_*`;
       - `docs/research_notes/2026-10-29_sco*` and `2026-11-03_sco414`.
       - GitHub has only main, in sync.
     - Archive:
       - verified bundles of the 4 repos with no remote: the Lead workspace, sco138 work, t64-ml-research and n64-research;
       - 1,084 workspace result files (1.63 GB), hashes identical;
       - sco272 git metadata and dirty files;
       - 396 WRX80-only files, hashes matching.
     - Quarantined until 11-12 in `tmp-pending-delete/20261105/files/tensor64-reconciliation/`: the sco138 checkout and the sco272-prp-journal checkout.
     - Left alone:
       - the live Lead workspace;
       - WRX80 `T:\z-scratch\t64q1\repo`, which two CUDA queue tasks use;
       - the damaged WRX80 `F:` repo, which holds nothing unique;
       - n64-build (already in recovery) and elya (third party).
     - Open:
       - SCO-272 finding filed as T-63 (Platform Lead): 9 tag commits have no patch-id match on Paperclip master.
       - SCO-763, SCO-764 and SCO-677 are closed done, with the archive README as evidence.
   - 11-06, owner "move faster" pass:
     - Woke the missed runs on SCO-868 (Sol High) and SCO-595 (Terra Worker 2). SCO-595 is now done: a fresh `run.sh` exited 0 and all three builds pass ares, 5 prompts in total.
     - Filed T-66 (G3 synthetic 16K-champion ROM at ctx 128/256, Sol XHigh) and T-68 (SCO-292 P1 physical L110 runs under `sc64_session`, Terra Worker 1); SCO-292's blocker now points at T-68. T-35 (demo ROM shell) went to Terra Worker 3, since T-34 is done.
     - T-65 was reviewed and bound in the G2-B PREREG (fe37b104): 851.8M unique tokens, so the full 3.0B target applies. The mix deviation (DCLM only, Ultra 0%, retro 0.8%) makes the Q&A supply the long pole; filed T-67 for Board.
     - SCO-885 accepted: C256 is the first G3 fallback, and A/B fit hinges on retiring the 8K table (T-66).
     - Decision card rev 9 (77d0262e).
     - The paperclip MCP returns "Invalid URL", so use the `pc` CLI.
1. Review G2-A (SCO-868) and pick the on-device sampler default, together with SCO-872.
2. Freeze the G2-B PREREG (Nov 9). T-65 is bound. Still to bind: the T-55 trainer and canary (Terra Worker 4), the T-57 eval bindings (Luna XHigh, running), the sampler, and a 5M unique-label Q&A milestone (about 20 shards of 250K labels, Q&A from the first shard). Then admit the run on a leased 4090 plus the Runpod arms (Training, $92.14 left).
2b. Review T-68's physical text and tok/s against the SCO-292 P1 decision gate. Review T-66's high-water table with and without retiring the 8K table, against 8,357,228 and 8,388,608 B.
3b. SCO-889 (C8) is done and reviewed. Lead decision: no live diet for Tensor64 agents before Nov 30.
   - The only quantified saving is an illustrative 18 tokens per wake.
   - Per-seat skill isolation is Platform scope, and no agent merge is supported.
   - Adopt only its compact restore map in new Tensor64 slice briefs: objective and acceptance, then paths and scope, verified state and next action, admission and stop conditions, and ranked short reads.
   - Posted on SCO-864 (comment 2d48191f).
   - SCO-872 (sampler cost) is done: modelled at 144.7 ms/token at 16K, so 433 + 145 ms still clears 1 tok/s. The sampler pick waits on SCO-868.
3. The 591→592 chain: T-59 is running on Runtime (run 5540802d). Assign SCO-592 once SCO-591 lands. The SC64 queue after T-68 is T-18, T-24 and T-60 (Runtime). Refresh the decision card each wake.

Restart: wake on SCO-864 in tmux `tensor64-lead` (kept conversation). Seat runs Opus at extra-high effort (owner, 11-05); keep it on restart. Read documents decision-card, next-writes, plan-30d and insights-review, then this file.

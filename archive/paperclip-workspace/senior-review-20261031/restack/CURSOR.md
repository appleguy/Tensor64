# SCO-335 senior adjudication + restack — cursor

Seat: Claude Opus 5.5 (claude-opus-5-5) in owner's Claude Code CLI on Scotts-Mac-Pro.local, session_01QMN4wcQxfzkvShyfcEBYEx. Local shell (native host), pc CLI as owner user (isInstanceAdmin) — not Board key.
Assignment SHA verified 356a0b75…; packet 4b0af354…; six review bodies hash-match inventory.

## Done
- before/ snapshot: project_issues.json (125: 97 done/18 cancelled/6 blocked/3 in_review/1 todo), company_issues.json (338), agents.json, goals_all.json, projects_all.json, issues/SCO-*.json (+comments, docs), docs335/*.md (all SCO-335 docs).
- Read: AGENTS, README, OPERATING_MODEL, T64 SPEC/AGENTS, packet, all six reviews, rubric, protocol, compute-tool addendum, DS/Opus status.

## Decisive findings so far (verified in source)
1. Q6 "sample" = ONE 32x512 INT4 tile (8 cmds x 64 cols, 16,384 MACs, 8 KiB codes) — q6_candidate_contract.json, main_q6.c:236-246. Small-command rate ~61.6 MMAC/s; RSPQ per-command overhead dominated (ledger L178: one-tile/command 28-29 MMAC/s; production GEMV 120-129 MMAC/s).
2. Packet omitted the physical full-token record. Ledger (docs/research_notes/ULTRA_DECISION_LEDGER.md):
   - L37/L60 SOL5 accepted 439.8 ms/token synthetic decoder.
   - L352 CDB3 g5l2 + real SD Engram 950.99 ms PHYS strict, HW 8,117,872 B.
   - L357 MoE-8 streaming bit-exact 748 ms (CPU-tail bound), expert load 93.37 ms.
   - L381 fast PI DOM1 19.46 MB/s byte-exact 128 MiB.
   - L385 CDB3 g5l2 + real Engram FAST PI 835.50 ms/token (1.197 tok/s) n=3 strict PASS; event-sim held-out err 0.22%; RDRAM HW 8,126,704 B (stretch OK, strict +529,224).
   => All six reviewers' "first full-token physical harness" proposals are already done for synthetic weights. Gap = trained 16K student quality, 16K head/RDRAM, trained-weight parity, text on console.
3. Reviewer errors: DeepSeek "20 tiles/token ~5.3 ms" (wrong ~170x); Argon Alt B "3.5 MB resident 5x d_ff1344" (actual ~10.2 MB at 6b); GLM xhigh "248,320 not in packet" (it is, L11); GLM low treats stale Astra M>=2 NO-GO as standing; Opus RSP 0.51-1.00 s used small-tile rate (production ~0.45 s, hidden under PI per L352).
4. Student: only 1 QAT step profile (16K Global-mass CE control); no trained 16K student.

## Next
- Verify remaining arithmetic with script (scratch calc), read Sol/Astra/SCO-334, T64 LOG tail, CURRENT_PROGRAM_STATUS, nonterminal issue comments; GPU/SC64 live state.
- Retrospective + tool audit (OpenCode logs).
- Restack mutations + crosswalk + publish 4 docs to SCO-335.

## Update (after source + issue audit)
- CORRECTION: 16K CE seed1996 + KD students DID train 1526 steps/200,015,872 pos (SCO-165/167): CE E:\Tensor64\runs\lightning16k_ce_control_seed1996_20261029\final.pt sha 0fffd9c7…, KD …lfm8b_lightning16k_kd_seed1996_20261029_v1\final.pt sha 260add3a…; NLL 3.9346/3.9248 on byte-identical val arrays (not quality). SCO-228 eval prepared, never run.
- L110 trained 8K ran on console 433.4 ms/token, 6.89 MiB, 160/160 tokens match (ledger L47/L59).
- Strict = SOL5 HWM; owner +10% stretch 8,357,228 (ledger L231). CDB3 fast ROM HWM 8,126,704 within stretch.
- SCO-173 (N1) done = NEGATIVE verdict: parity FAILS, ABI MISSING (Q15 3276 vs 3277; router tie rule). Unowned.
- t64calc committed d22669a9 (Tensor64 main, not pushed); go test pass.
- WRX GPU2: DeepSeek Maya-S long-context matrix (started 19:43 PT) 22.7 GB 99%; GPU0/1 idle. SC64 lock free. No live Paperclip runs. Lead paused (OAuth).
- Plan: update 292/303 (->Runtime), 301/309/295/299/296 priorities, 302 +blocker E1, cancel 330, 335->owner; create E1 eval-16K, E2 ABI v2 (Runtime), E3 tool A/B (Agent Tool proj, Model Research).

## Final (restack applied and published)
- Published to SCO-335: senior-adjudication-v1, senior-retrospective-v1, senior-restack-plan-v1, senior-restack-execution-receipt-v1 (rev2), senior-restack-crosswalk-v1. SCO-335 -> owner user, in_review.
- Mutations: see mutations/log.tsv; ROLLBACK.sh. New: SCO-339 (Training), SCO-340 (Runtime), SCO-341 (Model Research).
- Next: review gates G1-G3 at 2026-11-07; SCO-341 verdict 2026-11-14. Owner decision pending: WRX per-GPU concurrency (SCO-301).

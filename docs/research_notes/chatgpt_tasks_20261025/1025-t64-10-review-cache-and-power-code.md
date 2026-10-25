class: deep-review
decision: Whether the soft-label cache audit and paired-seed power code that were accepted last night can be trusted for the next pre-registration; t64-codesign applies the confirmed fixes, t64-training relies on the modules.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
power: High

# Independent review with failing tests: soft-label cache audit and paired-seed analysis code

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Read first: experiments/teacher_transfer_v1/{soft_label_cache_audit.py,soft_label_cache_audit_RESULT.md,paired_kd_analysis.py,paired_kd_power.py,PAIRED_KD_ANALYSIS_README.md} and tests/. You did not write this code; treat it as a stranger's.

Do, in order:
1. Write at least eight review hypotheses (numerical stability: log-sum-exp, fp16 clipping, zero retained mass; off-by-one in top-k and tail handling; paired-design assumptions; multiplicity; power under non-normal seed effects; unit mix-ups in storage-size arithmetic).
2. For each hypothesis write the failing pytest FIRST, run it, then either fix the code minimally (test passes) or refute the hypothesis (test documents the behaviour as correct).
3. A findings table: hypothesis, outcome (CONFIRMED, REFUTED, INCONCLUSIVE), severity, commit.
Done when: every hypothesis has a test, confirmed ones are fixed in your worktree with before and after pass counts quoted, and the table is in RESULT.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
- Repo-work: work only in your locked worktree; the canonical checkout is never touched. Commit small, logical units in the worktree; never push; keep generated outputs small. Run `python3 -m pytest` on the touched test directories before every commit and quote the pass counts in RESULT.

class: deep-review
decision: Whether the fast-PI capacity and headroom numbers can be used for architecture choices; t64-codesign corrects the notes and scripts with every confirmed finding.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
power: High

# Independent recomputation with failing tests: capacity plan v2 and fast-PI headroom notes

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Read first: docs/research_notes/2026-10-22_capacity_plan_v2_fast_pi.md, docs/research_notes/2026-10-24_fast_pi_headroom_v1.md, docs/research_notes/2026-10-22_capacity_pareto_v4_dense_predict_6292411e.csv, codesign/event_sim/{capacity.py,engram_capacity.py} and their tests.

Do, in order:
1. Recompute every numeric claim in the two notes from the constants they cite, with an independent script (not the repo's code path).
2. Hunt specifically for: MB versus MiB mix-ups (19.46 MB/s against MiB figures), double counts, wrong bound classification (PI versus RSP), cases with and without the SD Engram hold, and hidden extrapolation beyond the measured range.
3. For every discrepancy write the failing pytest first, then fix the script or correct the note; for every claim that checks out, record it as CONFIRMED with the recomputation.
4. A verdict table per claim.
Done when: each claim has a verdict, failing tests were seen failing before fixes, and counts before and after are quoted.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
- Repo-work: work only in your locked worktree; the canonical checkout is never touched. Commit small, logical units in the worktree; never push; keep generated outputs small. Run `python3 -m pytest` on the touched test directories before every commit and quote the pass counts in RESULT.

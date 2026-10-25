class: repo-work
decision: Whether the zero-initialised value projection in Engram v2 delays table learning and which init the next Engram training run uses; t64-codesign reviews the diff, t64-training adopts the init if the toy supports it.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
power: High

# Engram v2 cold start: gradient dynamics of the zero-initialised value projection on a tiny CPU model

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Context: engram_v2.py initialises the value projection to zero (nn.init.zeros_ near line 150), so the first-step gradients for the table and the key projection are zero by construction. The claim that table gradients become non-zero after the first updates, and how long the delay lasts, was accepted from code reading but never run.

Read first: experiments/t64_quality/{engram_v2.py,test_engram_v2.py}, docs/research_notes/2026-10-14_engram_v2_diagnosis_and_design_v1.md.

Do, in order:
1. A CPU-only script (under 10 minutes on a Mac): train a model of about 2M parameters with an Engram v2 module on a small synthetic or public-domain text; log per-step gradient norms of the table, key projection and value projection.
2. Compare zero init, small-random init and zero init with a warm-up of the table learning rate, at least three seeds each; report the dynamics and final held-out loss with intervals. Label everything TOY: this is not evidence at 90M scale.
3. Tests for the instrumentation (norm logging is correct, seeds reproduce). Recommend an init and say what would be needed to confirm it at real scale.
Done when: script and tests pass in your worktree, results table in RESULT.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
- Repo-work: work only in your locked worktree; the canonical checkout is never touched. Commit small, logical units in the worktree; never push; keep generated outputs small. Run `python3 -m pytest` on the touched test directories before every commit and quote the pass counts in RESULT.

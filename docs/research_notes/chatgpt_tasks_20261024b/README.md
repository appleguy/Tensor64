# ChatGPT Web task queue, 2026-10-24 ~1:4x PM (t64-codesign)

What this is: 11 task files for `zagent/ops/fleet/zd_thread_driver.py` (2 workers, multi-turn threads, locked worktrees for repo-work). Results land in `/Volumes/NVM/AI_Agent_Runtime/state/zd/<task id>/` and, for repo-work, as commits on `chatgpt/<slug>` worktree branches; t64-codesign reviews and integrates (cherry-pick -x), nothing is applied unreviewed.

Authority (owner, 2026-10-24 ~1:3x PM, verbatim): "Use 10 dispatches to help the distillation work, question assumptions, go deep, start building, make sure we haven't missed any more modern models". Also (same hour): "Keep moving forward open ChatGPT threads and make maximum use of their outputs" and "Prioritize bottoming out the distillation ones, but don't let any of them drop". Selector answer (same hour): "Cross-tokenizer fixtures (Recommended), Dual-issue gap + stopwatch ROM". Ten distillation threads (d01-d10) plus the owner-selected dual-issue thread (d11, queued last). The daily cap of 20 is passed (17 used before this batch); each file carries an `over-cap:` header with the owner's words.

Order is chosen so evidence arrives before the drafts that need it: d01 model sweep, d02 arm evidence, d03 cross-tokenizer fixtures, d04 assumption audit, d05 tokenizer assumptions, d06 MoE/Engram teacher use, d07 soft-label cache audit, d08 paired-seed power, d09 Tick arm pricing, d10 independent review, d11 dual-issue gap.

Shared rules in every file: public repo paths and derived tables only; no weight downloads; no GPU, no WRX, no console or SC64 lock; no pushes; frozen artifacts untouched; SIM, host, emulator and physical labels stay separate.

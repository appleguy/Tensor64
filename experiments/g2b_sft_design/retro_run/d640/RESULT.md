Incomplete: saturation, authoritative M1 reply/review, M2 and integration b-913l.9 remain pending; ticket df8d70 remains queued, sent:false.
Pass 37: added LoopMoE and adjacent routing evidence; 198 source rows and 39 search rounds (duplicates included); new relevant source resets saturation streak.
Commits: f48227bc, 2b23e8b9, 32b55f2c; targeted `git diff --check` passed; no GPU/training jobs.
Current recommendations: retain aux=.01 and CF=2 pending expertwise counts/quality; verify balance scope; keep speculative prefetch separate from route execution; measure per-pass route turnover before changing loop/router design.
Next-difficulty: 4.5 — continue unsaturated source searches, resolve M1/review and M2, then integrate with t64-train-recipe.

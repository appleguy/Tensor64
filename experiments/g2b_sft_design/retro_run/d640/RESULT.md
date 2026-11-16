Incomplete: saturation, authoritative M1 reply/review, M2 and integration b-913l.9 remain pending; ticket df8d70 remains queued, sent:false.
Pass 38: added a weak under-review 150M/200M top-2 routing source; 199 source rows and 40 search rounds (duplicates included); saturation streak remains zero.
Commits: abc39a61; `git diff --check -- experiments/g2b_sft_design/retro_run/d640` passed; no GPU/training jobs.
Current recommendations: retain aux=.01 and CF=2 pending expertwise counts/quality; verify balance scope; keep speculative prefetch separate from route execution; per-loop route-turnover measurement before router changes.
Next-difficulty: 4.5 — continue unsaturated searches and resolve M1/review and M2 before integration with t64-train-recipe.

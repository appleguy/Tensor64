class: repo-work
decision: The pre-registered analysis (paired-seed CE versus KD, equal-step and equal-GPU-hour) and how many seeds the pilot needs; t64-codesign reviews the diff and integrates, t64-training uses the analysis script when results exist.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
power: High
over-cap: owner 2026-10-24 ~1:3x PM: "Use 10 dispatches to help the distillation work, question assumptions, go deep, start building, make sure we haven't missed any more modern models"

# Paired-seed CE-versus-KD analysis and power simulation (repo-work, locked worktree)

Owner words (2026-10-24 ~1:00 PM): "use controlled paired-seed CE-versus-KD experiments and physical Nintendo 64 measurements to select the winner". v3 report section 1: "Pilot 3 paired seeds; finalist >=5 paired seeds if variance warrants; sequential trial registered before unblinding". Section 10: publish equal-step and equal-total-GPU-hour families.

Read first: docs/research_notes/2026-10-24_teacher_selection_v3_fresh_eval_report.md sections 1, 10, 11; docs/research_notes/2026-10-24_q16_trial_prereg_freeze_packet_v1.md; the exact-once scorer in the canonical checkout (read-only, untracked): /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/t64_quality/{q16_exact_once_scorer.py,q16_score_checkpoint_v1.py,q16_screen_verdict.py,Q16_EXACT_ONCE_SCORER_README.md}; search the repo for earlier seed-to-seed spread (A2 seed 1996/1997 comparisons, the KD+CE band of +-0.0079 bits per byte quoted for trainer rev 4aae878c, ledger docs/research_notes/ULTRA_DECISION_LEDGER.md) to calibrate variance.

Do, in order:
1. experiments/teacher_transfer_v1/paired_kd_analysis.py (numpy, CPU): input per-document bits-per-byte scores from arms (CE control, KD arms) over seeds; output paired differences with a nested bootstrap (documents within seed, then seeds), a seed-level paired permutation test, a confidence interval for the mean paired gain, equal-step and equal-GPU-hour comparisons (given measured throughput per arm), and the verdict rule against a pre-declared minimum practically meaningful gain. No peeking: the script takes a frozen config JSON and refuses to run on a different config hash.
2. Power simulation: using the variance components you can extract from repo evidence (state each with its source and uncertainty), simulate detection probability of gains from 0.002 to 0.02 bits per byte at 3, 5 and 8 paired seeds and 1,024 versus 2,500 held-out documents; output a power table and the seed count you recommend, with the assumption it hinges on.
3. A sequential-testing option (alpha spending) registered before unblinding, with its false-positive rate checked by simulation under the null.
4. Tests: synthetic data with a known gain, null data (false-positive rate within tolerance), refusal on config change, deterministic outputs.

Definition of done: commits in the worktree only; tests pass with existing tests unchanged; RESULT.md with the power table, variance sources and UNKNOWNs. No frozen or real evaluation data used in tests.
Never touch: the canonical checkout, any push, console/SC64, GPU or WRX hosts, downloads, writes under /Volumes/NVM/Tensor64-Private, running processes, other agents, the t64-training untracked files named above (read only).

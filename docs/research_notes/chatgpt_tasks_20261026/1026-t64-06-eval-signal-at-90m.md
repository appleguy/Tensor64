class: writeup
decision: Which evaluations and how many items give a usable signal for 90M-class students (and when a difference is below the noise floor), so the common evaluation set for architecture and KD comparisons is chosen by measurement, not habit; t64-training adopts the set.
power: High

# Evaluations that carry signal at 90M parameters: noise floors, item counts and metric choice

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: public multiple-choice benchmarks are near chance for most 90M models; bits per byte on held-out text is stable but does not show factual or instruction ability; the repo has factual-likelihood items and an English-facts audit chain.

Read first: experiments/t64_quality/{build_factual_likelihood_items_v1.py,audit_english_facts_v1.py,build_ifeval_paraphrase_v1.py,bpb_perdoc_diag_v1.py}, experiments/teacher_transfer_v1/paired_kd_power.py, docs/research_notes/2026-10-24_q16_trial_prereg_freeze_packet_v1.md.

Do, in order:
1. Evidence table (EXTERNAL, URL and date) on benchmarks that discriminate at 50M to 200M parameters (cloze and likelihood forms, BLiMP-style, small-model suites such as those used by BabyLM and Pythia-class studies), with reported chance-level behaviour.
2. For each candidate eval, derive from the repo's own paired-seed machinery the number of items needed to detect a 0.5 and a 1.0 point difference (ANALYTIC, formulas shown).
3. Choose a common set of at most six evals that together cover language modelling, facts, grammar and instruction following, with the metric and the item count for each, and mark which already exist in the repo.
4. Flag any eval whose items overlap the planned training corpora (state how you checked).
Done when: report of at least 3,000 words and the table of evals with item counts.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.

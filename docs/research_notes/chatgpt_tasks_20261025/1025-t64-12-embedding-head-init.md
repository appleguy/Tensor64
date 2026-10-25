class: writeup
decision: Which embedding and output-head initialisation arms the 16K Qwen-derived student trial includes (random, teacher-projected, or rank-128 head with projected input); t64-codesign amends the trial draft.
power: High

# Initialising a teacher-derived 16K student's embeddings and head from the teacher

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Read first: experiments/teacher_transfer_v1/transfer_init.py, docs/research_notes/2026-10-23_tokenizer_design_packet_v1.md, docs/research_notes/2026-10-20_vocab_cost_n64_v1.md, docs/research_notes/2026-10-24_q16_head16k_prereg_review_v1.md, docs/research_notes/2026-10-24_q16_compact_trunk_manifest_v1.md.

Do, in order:
1. Evidence (EXTERNAL) on initialising student embeddings from a larger model (projection or PCA of teacher embeddings, WECHSEL and FOCUS-style methods) for from-scratch students of about 90M parameters. Report what transfers at this scale and what does not.
2. Measure from public repo artifacts, or specify the measurement if the data is Private: the share of student 16K tokens that have a one-to-one identical-string teacher token, and the dimension mismatch (student d=512 against the teacher's width) with the projection it forces.
3. Interaction with the rank-128 output head (parameters 2,162,688 at d=512 from the repo ledger): which init arms are even defined for it.
4. Propose at most two init arms and one CPU-only probe (for example initial CE of random versus projected embeddings on a frozen tiny trunk, labelled TOY) that separates them.
Done when: a report of at least 3,000 words, the probe script as a draft in your task output directory, and the arm list.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.

class: deep-review
decision: Whether the frozen evaluation sets and the document-disjointness claims survive an independent leakage review against the planned training corpora and the teacher's likely pretraining data; t64-training fixes confirmed leaks before the next freeze.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
power: High

# Independent leakage and disjointness review of the evaluation builders

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: several builders and audits claim disjointness (document-disjoint corpus v2, SFT external-prompt disjointness, contamination audits). A single leaked eval set silently invalidates a KD-versus-CE comparison.

Read first: experiments/t64_quality/{build_document_disjoint_corpus_v2.py,certify_sft_external_prompt_disjoint_v1.py,audit_contamination_independent_v1.py,audit_eos_document_overlap.py,audit_english_facts_sft_overlap_v1.py,audit_compiled_english_facts_eval_leakage_v1.py}, docs/research_notes/2026-10-24_q16_trial_prereg_freeze_packet_v1.md.

Do, in order:
1. For each script list the exact disjointness claim it makes and the matching rule used (exact, normalised, n-gram, fuzzy); mark claims you verified in code and claims you could not.
2. Find ways a leak survives the matching rule (case and whitespace, unicode normalisation, near duplicates, translation or paraphrase, shared boilerplate, sharded duplicates).
3. For the three highest-risk gaps write a small failing test on SYNTHETIC documents in your worktree, then the minimal fix.
4. A one-page risk table (likelihood, effect on a KD comparison, fix cost).
Done when: tests pass (quote counts) and RESULT includes the risk table.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
- Repo-work: work only in your locked worktree; the canonical checkout is never touched. Commit small, logical units in the worktree; never push; keep generated outputs small. Run `python3 -m pytest` on the touched test directories before every commit and quote the pass counts in RESULT.

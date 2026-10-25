class: writeup
decision: How the domain mixture of the 50B-token student set is chosen and which CPU-cheap proxy experiments set the weights before GPU time is spent; t64-data owns the corpora, t64-codesign hands over the method and the first mixture to test.
power: High

# Choosing domain mixture weights for a 90M student: proxy-run methods and a first mixture

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: the data lead is fetching, screening and deduplicating corpora toward a 50B-token set; the student is tiny, so mixture effects are large and proxy runs are cheap compared with the main run. The N64 target favours short factual and instruction-like text over long web prose, but that preference is HYPOTHESIS.

Read first: docs/research_notes/2026-10-22_distillation_tokenizer_action_v1.md, docs/research_notes/2026-10-24_arm_prereg_draft_instruction_mix_v1.md, docs/research_notes/2026-10-24_retro_peer_sources_decision_v1.md, docs/research_notes/2026-10-24_repo_artifact_inventory_v1.md, experiments/t64_quality/build_document_disjoint_corpus_v2.py.

Do, in order:
1. Evidence table (EXTERNAL, URL and date) on mixture optimisation: DoReMi-style group DRO, RegMix-style regression from small proxy runs, data-mixing laws, and online mixing; note which methods survived replication.
2. Choose ONE method that fits a 90M proxy on one GPU in hours and state its inputs, its outputs and its failure mode.
3. Propose the first mixture over the corpora listed in the repo inventory (shares as numbers, with the reason for each), and the evaluation set that scores it.
4. State how teacher-covered tokens (KD) and CE-only tokens should be mixed differently.
Done when: report of at least 3,000 words, the mixture table and the proxy-run plan.

## Latest evidence (added 2026-10-25 00:2x AM PDT, after this task was drafted; read before the steps above and use it)
- The teacher-evaluation panel is fixed at five domains of about 500 documents each (web-edu, books, StackExchange question-answer, science, recent encyclopedic), retro gaming MISSING by design: docs/research_notes/2026-10-24_v3_stageB_final_receipt_v1.md. Your proxy experiments should be able to say how the training mixture relates to those five evaluation domains, and the held-out evaluation documents must stay disjoint from whatever training mixture you propose.
- Landed 10-25 (what-to-distill-on thread, rows T5-5/T5-7 in 2026-10-25_chatgpt_queue_c_disposition_v1.md): the data inventory was re-read against docs/research_notes/2026-10-18_data_lead_cursor.md and matches (root_c2 9.54B tokens, root_d 15.84B, root_h 14.78B with a ~4% mix cap, retro root_i 423M, Stage B manifest 2,499 documents with the retro evaluation domain MISSING). Source roots are not additive unique-token budgets until dedup and disjointness are verified. That thread's mix (65% filtered FineWeb-Edu/DCLM, 12% books, 8% Wikipedia-style, 10% education/science QA, 3% retro, 2% G4a) is an untested HYPOTHESIS: its 12% books bin has only one source I found, PG-19 inside the G4a pool, which the data lead caps at about 4% at mix time. Do not use it as the baseline; derive weights from per-domain loss evidence and require a disjoint document-to-stratum manifest.
- Token-budget thread landed (docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md rows T7-1..T7-9; report docs/research_notes/2026-10-25_token_budget_full_report_chatgpt_v1.md): the first acquisition is capped at 50M attempted distinct positions (about 39.71M usable if the old 8K alignment held), then 100M-200M only on measured gain per paid teacher hour; the books bin (12%) exceeds the G4a ~4% cap and the 50B eligible-token count is UNVERIFIED, so a mixture change needs the disjoint document-to-stratum manifest from t64-data before any weights are compared.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.

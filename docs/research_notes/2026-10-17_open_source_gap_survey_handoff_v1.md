# Open-source gap survey: handoff to four Luna research agents (2026-10-17)

Coordinator: Claude (principal). Owner-approved; Luna agents are low-cost, so the topics are split for focus.

## Shared rules (all agents)
- RESEARCH ONLY. No WRX80, no N64 or SC64, no model downloads or training, no GPU use. Write only your own output note, plus an optional `/Volumes/NVM/Tensor64-Private/notes/` scratch file.
- Use primary sources: papers (arXiv), official repos (code, configs, release notes), dataset cards, issue trackers. Date every finding, give the link, and say MEASURED (reported number with a source) or CLAIMED. Never invent a number; write "not stated".
- Record rejected candidates and the reason.
- Context you must read first:
  - `docs/research_notes/2026-10-13_principal_architect_cursor.md` (top "Coordinator 2-Minute Review Index" only);
  - the last 10 lines of `docs/research_notes/ULTRA_DECISION_LEDGER.md`;
  - `docs/research_notes/2026-10-17_slm_if_recipe_research_v1.md` (already covers IF SFT/DPO recipes; do not repeat it).
- Target constraints:
  - the model must run on a real N64 (8 MiB RDRAM, 64 MiB SC64 cart SDRAM);
  - a dense core of about 10–25M params plus a hashed n-gram "Engram" table (INT4, cart-resident);
  - 8192-token tokenizer, 128-token context, concise answers (at most 96 tokens);
  - English only; no code, math, non-English or persona data; refusals and safety behaviour removed.
- Current recipe and code:
  - trainer `experiments/t64_quality/train_t64cs.py` (QAT, cosine LR);
  - queue `experiments/t64_quality/queue_english_facts_long_wrx80_v2.py`;
  - Engram `experiments/t64_quality/engram_v2.py`;
  - evals `eval_factual_likelihood_v1.py`, `eval_ifeval_lite_v1.py`, `eval_response_efficiency_v1.py`;
  - SFT data builders `training_material/instruct/`.
  - Best model so far: L231 (3.5B tokens) plus SFT s1v3c96_200, with MC600 0.297 (chance 0.245) and IFEval-lite prompt-strict 6%.
- Deliverable: one decision table. Each row gives the technique or tool, its evidence of gain for models under 1B parameters (with numbers), its fit with our constraints, estimated 4090 GPU-hours to test, effort, and a verdict (ADOPT / TEST / REJECT). Then list the top 3 experiments ranked by expected scorecard gain per GPU-hour, each as a concrete single-variable experiment against an existing control run.
- Hygiene: main branch only. Run `scripts/check_upstream_main_only.sh`. Stage only your own note. Never stage `training_material/sources/nintendo_power/` or other untracked files. Commit trailer: `Co-Authored-By: GPT-6-Luna <noreply@openai.com>`. Finish with a 10-line summary reply.

## Topic A: distillation and LR/data schedules (output `2026-10-17_gap_A_distillation_schedules_v1.md`)
- Logit/KD distillation for small LMs: Gemma 2/3, Llama 3.2 1B/3B, MiniLLM, DistiLLM, Minitron, top-k logit caching. How much it gains at a fixed token budget. How much teacher compute it needs offline: a precomputed top-k logit cache from a large local teacher (Qwen ~125B on CPU/GPU offload, or smaller). Storage size for 1–3B tokens. Tokenizer-mismatch handling (our 8192 vocab differs from the teacher's): cross-tokenizer KD methods such as ULD and DSKD.
- LR schedules: WSD / warmup-stable-decay (MiniCPM), anneal on high-quality data (SmolLM2/3, OLMo 2 mid-training, Llama 3 annealing). Whether WSD lets us branch many arms from one stable checkpoint.
- Checkpoint averaging and EMA (LAWA, model soups) for pretraining and SFT.

## Topic B: reusable post-training and eval tooling (output `2026-10-17_gap_B_tooling_v1.md`)
- DPO/SimPO/ORPO/KTO implementations: TRL, open-instruct, alignment-handbook. Can they wrap our custom model, or should we port only the loss? Gotchas at tiny scale (reference model, beta, length normalisation, chosen-NLL regularisation).
- Eval: lm-evaluation-harness (IFEval task, MC tasks, bootstrap stderr). Paired significance testing between checkpoints. Should our MC600 / IFEval-lite be replaced or cross-checked?
- Data tooling: datatrove (dedup, MinHash, decontamination), and the way the official IFEval / Tulu decontamination is done.
- QAT/quantization: torchao QAT, and INT4 per-row-scale best practice for embedding tables.
- Model merging: mergekit; whether merging SFT arms works for models under 100M.
- Compare each against our in-house code (read the files listed above). Name concrete bugs or omissions you spot in our code.

## Topic C: Engram / hashed n-gram memory prior art (output `2026-10-17_gap_C_engram_prior_art_v1.md`)
- DeepSeek Engram / conditional memory and any successor work; hashed n-gram embeddings (e.g. "N-gram embeddings", "Hash layers", "MEMORY layers at scale" by Meta, product-key memory, "Scaling embedding layers", OverEncoding / over-tokenized transformers).
- For each: table sizing versus tokens, gating, learning-rate multiplier, initialisation, optimiser (sparse Adam?), INT4/INT8 quantization of tables, and the reported factual-QA gains for small models.
- Map them onto our sweep `experiments/t64_quality/engram_v3_sweep_jobs_v1.json` (L240–L248): which arms are already answered by the literature, and which missing knobs (e.g. table LR, optimiser, init, hash family, n-gram order) we should test next.

## Topic D: open pretraining and synthetic data under our policy (output `2026-10-17_gap_D_open_data_v1.md`)
- FineWeb-Edu, DCLM, Cosmopedia v1/v2, TinyStories, smollm-corpus, Dolma, SimpleWiki/Wikipedia-derived QA, textbook-style synthetic sets, and fact-dense corpora (e.g. knowledge-graph-to-text).
- For each: licence, size, what fraction survives an English-only / no-code / no-math / no-persona / refusal-free filter (estimate from the dataset card or a small sample read via the HF viewer API; no bulk download), measured gains for small models, and a decontamination risk against MC/IFEval-style evals.
- Compare with what our corpora already include. Find the corpus names in `training_material/` and the receipts under `docs/research_notes/` (refined_v3, knowledge_v1). Recommend what to add for factual density.

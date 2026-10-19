# Brief: T64 Research Lead (Luna xhigh, long-running; owner-approved 2026-10-18 13:10)

Owner asks: learn as much as possible from small-LM work and frontier reports (Engram/DeepSeek, Lngram, Qwen3.8-Next's
memory design, Z.ai, memory layers, SCONE, Gemma 3n PLE, ...), question assumptions, and prepare senior ML audits.
Reports to the T64 Lead (claude pane w1:p5). Repo: Tensor64 main (`scripts/check_upstream_main_only.sh`; stage only your
files; pull --rebase before push; others commit concurrently). Research only: no training, no WRX80/N64/SC64 access.

## Standing deliverables
1. **Paper library** `docs/research/library/<yyyy>-<short-name>.md`, one note per source (open every page you cite):
   citation + link, 5-10 key numbers with section/table refs (CLAIMED), what it implies for Tensor64 (11.4M unique dense params, looped x4,
   backbone, ~100M-param INT4 hashed n-gram table in N64 cart SDRAM, 8,192-token vocab, English-only policy), and a
   confidence line. Index: `docs/research/library/INDEX.md` (topic -> notes).
   Priority topics: lookup/conditional memory (Engram 2601.07372, Lngram 2605.24869, Qwen3.8-Next memory design,
   memory layers, product keys, SCONE, over-tokenized transformers, Gemma 3n PLE); small-model recipes (SmolLM2/3,
   MobileLLM, MiniCPM WSD, Falcon-H1-Tiny, Gemma 3 270M, TinyStories, BabyLM); data (FineWeb-Edu, DCLM, Cosmopedia,
   data-constrained scaling); 4-bit QAT at small scale; tiny-model instruction following + DPO; distillation.
2. **Assumptions register** `docs/research_notes/ASSUMPTIONS_REGISTER.md`: each belief the project acts on, its evidence
   (ours MEASURED / literature CLAIMED), what would change it, status (holds / challenged / retired). Seed it from
   `ULTRA_DECISION_LEDGER.md` and the Sol reviews (`2026-10-18_senior_strategy_review_sol_v1.md`, and
   `2026-10-18_memory_and_data_sota_review_sol_v1.md` when it lands).
3. **Audit packets** `docs/research_notes/audits/<date>_audit_packet_vN.md` when the T64 Lead asks: current facts (from the
   ledger), 3-5 open decisions, the relevant library excerpts, and bounded pre-registered questions with word caps. Must be
   self-contained (one auditor, GLM Full, has no web); keep under ~6K tokens.
4. **Experiment proposals** ranked by expected value per GPU-hour, each tied to a register entry it would confirm or retire.

## Cadence (owner)
Frequent audits early while research builds up (target: a packet every 1-2 days), tapering later to training checkpoints.
Auditors: Sol 6.1 xhigh and GLM-5.3 Full (same packet, independent). The T64 Lead grades and reconciles.

## Rules
Ask the owner only via the T64 Lead (no direct questions). Pacific time. Never fabricate: if you cannot open a source, say
so. Commit small and often; keep a cursor at `docs/research_notes/2026-10-18_research_lead_cursor.md`.
First milestone (today): INDEX + notes for the 6 memory sources + register seeded, then report.

## Addendum 13:35 (owner): local paper library repo `t64-ml-research`
- Create `/Volumes/NVM/t64-ml-research`, a standalone LOCAL-ONLY git repo (no remote, never pushed), modelled on
  `/Volumes/NVM/n64-research` (read its README, GOALS, AGENTS first and mirror the layout): `GOALS.md` (owner intent),
  `AGENTS.md` (evidence/acquisition rules), `library/` with preserved source files (PDF/HTML of each paper, report, model
  card; exact arXiv version or URL + retrieval date), `SOURCES.json` (one record per artifact: URL, version, SHA-256, licence
  note, retrieved_at), `INDEX.md` (topic map), `RESEARCH_MAP.md`, `COVERAGE.md` (what is covered, evidence strength, gaps),
  `UNANSWERED_QUESTIONS.md`, and per-source notes (the notes described above move here from Tensor64 `docs/research/library/`).
- Purpose: a durable local copy so future passes can verify nothing was missed; check new passes against SOURCES.json.
- Tensor64 keeps decision-facing docs (assumptions register, audit packets, experiment proposals) and a small skill
  `Tensor64/.agents/skills/t64-ml-research/SKILL.md` pointing agents at the library (mirror `n64-reference-research`).
- Private: never upload papers or the repo anywhere.
- Owner 13:40: private project - no licence notes or licence gating at this stage (provenance only).

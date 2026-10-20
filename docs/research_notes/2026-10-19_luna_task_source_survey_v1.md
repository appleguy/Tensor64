# Luna task: survey of additional English pretraining sources beyond 150B tokens (2026-10-19)

Owner decision (AskUserQuestion selector, 2026-10-19 ~21:40 PDT, option "Survey only (Recommended)"): research and list candidates with size, licence, quality and overlap risk; NO downloads. Context owner P0 (exact words): "put the pedal to the metal for maximizing the size and quality of our training data set." Assigned by the T64 Data Lead.

## Goal / finish line
One markdown report `docs/research_notes/2026-10-19_new_english_sources_survey_v1.md` ranking candidate additional sources for a clean ENGLISH small-model pretraining corpus (frozen 8192-vocab tokenizer, no code, no math, no non-English, no persona/refusal text). We already have FineWeb-Edu-dedup, DCLM-Edu, Cosmopedia v2, Wikipedia-en (20231101), PG-19 as a capped Gutenberg family. Not in scope: those four.
Candidates to cover at minimum: conversational/forum/Q&A English (e.g. Reddit-derived or StackExchange non-code, OpenSubtitles-style dialogue, UltraChat-like only as pretraining text), Wikibooks/Wikivoyage/Wikinews/Wikisource, public-domain books beyond PG-19 (Standard Ebooks, Project Gutenberg modern subset), news (CC-News, etc.), additional filtered web crawls (FineWeb non-edu high-score, RefinedWeb, Dolma subsets, SlimPajama web, TxT360), academic/long-form non-math text (arXiv abstracts excluded if math-heavy, PubMed abstracts, Open Textbook Library), and any 2025-2026 releases you can verify.
For EACH candidate give, verified from primary sources only (HF dataset card or paper; cite URL, revision/date accessed): size in tokens and GB, licence (the owner does not gate on licence but record it), text type, known quality filters, expected overlap with our four sources (CommonCrawl-derived sets overlap heavily with FineWeb/DCLM), contamination with common eval sets, and an estimated unique-token yield after our dedup and policy screen (state assumptions). Rank by expected value for a ~100M-1B parameter English model. Mark anything you could not verify as UNVERIFIED rather than guessing. No downloads of dataset files; reading cards/trees via HF API is fine.

## Never touch
- Anything under `/Volumes/NVM/Tensor64-Private`, WRX80, running processes, the Data Lead cursor `docs/research_notes/2026-10-18_data_lead_cursor.md`, other agents' uncommitted files, `~`.
- Do not fetch dataset payloads; no paid inference.

## Receipt and stop
The receipt prompt to the Lead is part of this task and authorized; always send it on completion or any stop: `herdr --session claude agent prompt w1:p2 "[peer luna via herdr; not the owner] ..."` with commit hash and a 5-line ranked summary. Commit only the report (git pull --rebase --autostash, commit, push). Then stop.

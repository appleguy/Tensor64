# Handoff: S4 SFT corpus with relaxed filters (Flash, 2026-10-17, owner-approved)

Rebuild the S3 pipeline (`2026-10-17_sft_s3_dataset_receipt_v1.md`, `build_s3_candidate_v1.py`,
`screen_existing_sft_v1.py`) as S4 with these owner-approved policy changes. Keep everything else
(English-only, decontamination vs IFEval/test holdouts, c96 sentence-boundary cut, clean EOS, manifests).

1. **System turns:** do not drop. Remove identity-assignment sentences ("You are X, a ..."), fold remaining
   task/format/audience constraints into the first user turn. Drop only rows whose system prompt is purely
   a fictional identity.
2. **Role framing / persona:** keep user-requested roleplay, voices, tones, characters and dialogue writing
   as tasks. Drop only rows where the assistant asserts a different persistent identity or claims real human
   experiences as fact.
3. **Refusals/disclaimers:** salvage. Strip refusal/moralizing/disclaimer sentences and keep the substantive
   answer if >= 1 sentence remains; drop pure refusals. Keep genuine "I'm not sure"/factual caveats.
4. **Non-ASCII:** allow English text with Latin accented letters (names, loanwords); drop non-Latin scripts
   and rows a language-ID model scores non-English.
5. **Math:** keep banning equations, LaTeX and multi-step computation; stop dropping plain-English logic /
   syllogisms and everyday numbers (dates, populations, comparisons). Audit 50 math-dropped rows by hand.
6. **Code:** keep the ban; audit 50 code-dropped rows for false positives and fix the screen if > 10% FP.
7. **Too long for c96:** do NOT drop; write them to `s4_condense_queue.jsonl` (prompt, full answer, source
   ids) for the teacher condensing job. Count them.
8. Add a small self-identity set (~200 rows): "I'm a small language model running on a Nintendo 64",
   consistent and modest; no fabricated capabilities.

Deliver `docs/research_notes/2026-10-17_sft_s4_dataset_receipt_v1.md` with per-stage drop counts vs S3,
20 random kept rows that S3 dropped (with the rule that admitted them), token totals, manifest SHA, and the
condense-queue size. Data stays in Tensor64-Private / WRX80 paths as for S3; stage only your files.

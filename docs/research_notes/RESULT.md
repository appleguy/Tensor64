Done: Ranked confirmed D640 off-topic causes, next-run quality interventions per GPU-hour, WSD plateau diagnostics and 128-token deployment limits; review saved for tensor64-lead.
Changed: docs/research_notes/2026-11-20_ontopic_recipe_review.md; preserved the prior long-document result below rather than overwriting another lane's receipt.
Verify: cd /Volumes/NVM/AI_Coding_Projects/Tensor64 && PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /Volumes/NVM/AI_Agent_Runtime/venvs/t64-mac-probe/bin/python -m unittest experiments.t64_quality.test_doc_mask experiments.t64_quality.test_engram_v2 -q && git show --check --stat HEAD -- docs/research_notes/2026-11-20_ontopic_recipe_review.md docs/research_notes/RESULT.md
Evidence: 14/14 host tests passed in 0.568 s; exact live Engram V2 hash crosses BOS (1 bigram/2 trigram positions); step2000-to-5000 val NLL improves web 9.00%, stories 11.95%, P2 8.16%; flux GPU snapshot 100% utilization, 22,892/24,576 MiB, 262.13 W, 50 C; 131,072-token update ~2,459-2,979 ms at measured 53.3k-44.0k tok/s.
Next: On existing parent and run1 checkpoints only, run a blind on-topic × 128/512-context × Engram-on/off diagnostic matrix before freezing corpus B versus C.

## Previous RESULT.md record, retained (other lane)

Done: Ranked eight new long-document sources by expected coherent-text value per GB; documented licences, size/fit uncertainty, contamination and natural-boundary split recipes.
Changed: docs/research_notes/2026-11-20_long_doc_sources.md (82 lines; 28,492 bytes), with WikiText-103, Standard Ebooks and curated Gutenberg each assigned a 10,000-unit trial; updated docs/research_notes/RESULT.md.
Verify: cd /Volumes/NVM/AI_Coding_Projects/Tensor64 && git show --check --stat HEAD && test -s docs/research_notes/2026-11-20_long_doc_sources.md && rg -c '^\| \*\*[1-8]\.' docs/research_notes/2026-11-20_long_doc_sources.md && git status --short
Evidence: WikiText-103 28,595 articles / 103.69M publisher word-tokens / 191.98 MB; PG-19 28,752 books / 1.983B word-tokens / 11.737 GB; training utilization N/A, model latency N/A ms (research only). Next: fetch WikiText-103 raw for a frozen-tokenizer 10,000-unit trial.
Long-doc sources complete: candidates ranked with licence, size, fit and download recipe; top 3 and trial plan stated.

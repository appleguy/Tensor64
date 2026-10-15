# knowledge_v1: teacher-free English knowledge corpus + L210 arm (2026-10-14)

Status: corpus built, compiled, verified (hash + sampler smoke); L210 queued, not yet run. CPU-only data processing on WRX80 (BelowNormal, 10 workers); no LLM inference, Mac teacher/GLM slot untouched. English only, no code, no persona.
Rationale: factual_likelihood_v1 note (models fluent but at chance) + Allen-Zhu & Li, Physics of LMs 3.1 (arXiv 2309.14316): knowledge needs many exposures in varied phrasings.

## Sources (pinned)
- Simple English Wikipedia `simplewiki-20261001-pages-articles.xml.bz2` (358,258,425 B), https://dumps.wikimedia.org/simplewiki/20261001/ ; SHA1 f55881650e447c39e8bdeba4b1bb8d5576342d4b (matches dumpstatus.json and local download), SHA256 2db94ff149adbbaf88efecb8f510a549eaa2a82d59df6278a4af88e13c1b99bd. License CC BY-SA 4.0 + GFDL (dumps.wikimedia.org/legal.html, fetched 2026-10-14; page hash in receipt).
- Wikidata (CC0 for structured data, same legal page + Wikidata:Licensing), polite serial API fetch 2026-10-14 15:01-16:34 PDT (wbgetentities, maxlag=5, ~0.4 s sleep, descriptive User-Agent): 99,028 entities + 256,105 English labels. Full JSON dump (~140 GB) judged infeasible with 44 GB free; WDQS not needed.
- Entity selection deviation: "most-linked" is computed on Simple English Wikipedia inbound wikilinks (redirect-resolved, kept articles only; all 99,028 with >=1 inbound link, i.e. the ~100K most linked), not enwiki pagelinks (multi-GB dump). Entities are mapped to Wikidata by simplewiki sitelink.
- Receipt: `T:\z-scratch\t64q1\corpora\knowledge_v1\knowledge_v1_receipt.json` (script commit 496477d; all file SHAs, eval-file SHAs, screen summaries). Compiled manifest SHA256 bd50041904e1b38deb17fea255ba3bf3cae6d10b162a65f044bb3dec940cd3de.

## Processing
- simplewiki: 400,692 ns0 pages; dropped 114,649 redirects, 5,673 disambiguation, 3,470 list/timeline titles, 4,668 pages with code/math tags, 156,074 stubs or list-only (<80 words after cleaning). Kept 116,158 docs, 33.3M words. mwparserfromhell + regex cleaning; headings kept out, reference/see-also sections dropped. Known residual: a few orphan image-caption lines.
- facts: 35 core Wikidata properties (instance of, country, capital, birth/death date+place, occupation, inception, located in, author, discoverer, part of, population, languages, continent, ...). Each fact: >=4 statement paraphrases + 2 Q/A lines per document, all lines shuffled per document, 2 documents per entity with different template draws. Entities dropped: 42 without item, 1,191 without English label, 350 software/code/persona descriptions, 10,733 with <2 renderable facts. Rendered 553,803 facts.
- Hold-out: 10% of entities (sha256("kv1-heldout:64:"+QID) mod 100 < 10): 8,638 entities / 17,276 docs written to `facts_docs_heldout_entities.jsonl`, never compiled or trained; 78,074 train entities / 156,148 docs. In-corpus validation is a 3% source-group split (title / QID) of trained entities.

## Contamination screen
Against the 48 locked prompts + 600 MC items + 100 free-form (Mac-copy SHAs: eval 48 d13b3b53..., items 870e9253..., free-form ab3f929a...): drop a document if it contains an eval question/prompt verbatim (>=4 normalized words) or shares any 8-word window with question, question+answer, or prompt+expected. Counts: simplewiki 14 of 116,158 dropped (7 MC-question 8-gram, rest exact/mc_q+answer), 0 hit the 48 prompts; facts train 14 of 156,148 dropped; held-out entity docs 4 of 17,276. All drop lists with eval ids are in the work dir (`*_dropped.jsonl`). Not a semantic or paraphrase guarantee; overlap of topics is expected and legitimate.

## Compiled corpus (`T:\z-scratch\t64q1\corpora\knowledge_v1\compiled`)
Same format as english_facts_refined_v2 (uint16 tokens, uint8 assistant mask all 1, doc_spans.jsonl, build_manifest.json with per-file SHA256), frozen 8K tokenizer (sha 1e2fcb26...), schema t64-private-document-disjoint-corpus-v2, extra manifest keys `english_only_no_code_screen`, `teacher_free`. Built by the existing `build_document_disjoint_corpus_v2.build()` (now tolerates a missing `transformers`; families simplewiki/facts added).
| family | train tokens | val tokens | train/val docs |
|---|---|---|---|
| simplewiki | 57,176,903 | 1,769,887 | 112,645 / 3,499 |
| facts | 138,112,783 | 4,432,329 | 151,414 / 4,720 |
Zero exact duplicates removed. Sampler smoke on WRX80 (all four families mixed) decodes correctly.

## Trainer / queue changes (commits 2219d56, 3315019, 496477d)
`train_t64cs.py` previously supported one `--v2-corpus-root`. Added `--extra-corpus-root PATH` (repeatable; verified like the main root; family names may not collide; manifest must carry english_only_no_code_screen) and `--family-max-exposure fam=x,...`; sampler/exclusion wrapper take `family_roots`. Default unchanged (training contract only gains `extra_corpus_receipts` when extras are used). Locked-eval document exclusion still applies to general/reasoning; extra families were screened at build time. Prints epochs per family at startup. Queue overrides gain optional `mix`, `extra_corpus_roots`, `family_max_exposure`. Tests: test_extra_corpus_root_v1.py, test_knowledge_v1.py, wave9 test in test_queue_long_v2_append.py.

## L210_lead_5b_knowledge (queued via --append-jobs, state.json untouched)
Identical to L200_lead_5b (arch, 38,150 steps x 131,072 = 5.0004B tokens, LR 1e-3, warmup 1000, QAT from 85%, ckpt every 7,630, keep 4) except mix general 0.62 / reasoning 0.08 / simplewiki 0.18 / facts 0.12, `--max-exposure 5.0 --family-max-exposure simplewiki=16,facts=4.5`. Expected epochs: general 3.04, reasoning 2.0, **simplewiki 15.7**, facts 4.34. Rows: train, final 48x128 eval, factual evals at 7630/15260/22890/30520 and final. Priority: immediately after L200_lead_5b (priority.json only).
Risk (HYP): ~16 epochs of simplewiki on a ~25M model is likely to overfit; watch `val_nll_simplewiki` vs. general at the 1B checkpoints. Facts are templated, so memorization of surface templates vs. extractable knowledge is exactly what the factual evals plus the held-out-entity docs (unseen entities) should separate.

## Revision (principal, same day): L210b replaces L210
~16 epochs of simplewiki risked memorization, so the arm is re-issued as **L210b_lead_5b_knowledge** (wave10 JSON): mix general 0.70 / reasoning 0.08 / simplewiki 0.06 / facts 0.16, `--max-exposure 5.0 --family-max-exposure simplewiki=6,facts=6.5`. Expected epochs: general 3.43, reasoning 2.0, simplewiki 5.25, facts 5.79. Everything else as L200_lead_5b; same factual/eval rows.
Why a new id: the original L210 entry had already been merged into state.json (recorded entries are replayed and immutable; editing state.json is out of bounds), so it could not be changed through the sidecar. L210b is appended and ranked right after L200_lead_5b in priority.json; the old `L210_lead_5b_knowledge` rows remain queued but unlisted (run last) and should be marked skipped by whoever owns state.json.

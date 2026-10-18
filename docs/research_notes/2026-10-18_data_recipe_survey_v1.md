# Data recipe survey v1 (T64 Data Lead, 2026-10-18 PDT)

Scope: what published small-model recipes imply for growing the Tensor64 clean English corpus from 0.96B to >=5B unique tokens (G1). Research and local inspection only; no bulk download yet.

## Pages opened (2026-10-18)
- SmolLM2 report, arXiv 2502.02737 (HTML): "a 60% FineWeb-Edu and 40% DCLM mix works well" (kept through stages 1-2); 135M/360M models trained single-stage on consistently high-quality data; Cosmopedia v2 is 4% of the final decay-phase mix (30B tokens); dedup is single-band MinHash LSH (10 hashes); 13-gram, 0.6-overlap benchmark decontamination.
- DCLM-Edu card (HuggingFaceTB/dclm-edu, rev dbad8ad7): DCLM filtered by the FineWeb-Edu classifier, keeps edu score >2 (i.e. int 2-5); the card **recommends edu_int_score >= 3 for small models**. CC-BY-4.0, ~1B rows, 5.1 TB.
- Muennighoff et al., arXiv 2305.16264: up to ~4 epochs of repeated data costs negligible loss versus unique data; returns decay toward zero beyond that. This is why 5B unique at <=2 passes (10B run) is comfortable; more unique data matters mostly for 3.5B+ tokens/arm.
- FineWeb-Edu card fetch returned only the viewer; its classifier threshold facts come from the SmolLM2/DCLM-Edu cards above (not independently read; flagged).

## Local findings that change the plan
1. Existing refined_v3 DCLM-Edu slice is **~68% edu score 2** (sampled 200k rows of shard 000_00000: score2 150,391 / score3 57,878 / score4 11,651 / score5 80). Using only int>=3 per the card is a free quality lever and a candidate ablation (DCLM>=3 vs current).
2. Local shards are mostly unused: normalized_250k_v3 took 250k docs per source, but the raw shards hold fineweb-edu-dedup 812,684 docs, DCLM-Edu 776,000 docs, Cosmopedia v2 376,289 docs. Scaling by existing tokens/doc, the unused remainder is roughly 0.64B (FW), 0.73B (DCLM, before the >=3 filter), 0.1B (Cosmo) tokens in the 8k tokenizer, with no download.
3. Tokenizer is the frozen 8192-vocab one; "tokens" below are in that tokenizer (~1.1-1.4k tokens/doc). 

## Candidate sources for G1 (all pinned revisions already used by the repo)
| Source | Revision | Licence | Files | Plan |
|---|---|---|---|---|
| FineWeb-Edu-Dedup (smollm-corpus) | 3ba9d605 | ODC-BY | 234 x ~2.35 GB, 550 GB | rest of shard 0, then shards 1..k for ~2.2B tokens |
| DCLM-Edu | dbad8ad7 | CC-BY-4.0 | 1769 files, 5.1 TB | edu_int_score>=3 only; ~2.0B tokens from shards 0..k |
| Cosmopedia v2 (smollm-corpus) | 3ba9d605 | ODC-BY | 104 files, 122 GB | text field only; rest of shard 0 (+ maybe shard 1), cap ~5-7% |
| English Wikipedia 20231101.en | b04c8d1c | CC-BY-SA-3.0 + GFDL | 41 files, 11.6 GB | more shards, cap ~10% |
Rejected for G1 (policy or prior evidence, see gap_D): whole SmolLM-Corpus (Python-Edu), Dolma, TinyStories, WebNLG, FineMath/math, SimpleWiki/Wikidata repeats. Persona/refusal screen will be added (marker scan) for Cosmopedia.

## Target mix (tokens after screening, 8k tokenizer)
Existing refined_v3 general 0.96B (kept as-is, hashes used for dedup) + new ~4.6B: FW-Edu-dedup ~1.9B, DCLM-Edu>=3 ~1.9B, Cosmopedia v2 ~0.3B, Wikipedia ~0.5B. Web ratio ~55/45, close to SmolLM2's 60/40; Cosmopedia+wiki ~15% (SmolLM2 had 4% Cosmo, but its corpus is 11T tokens).

## Pipeline (reuse, no new frameworks)
acquire_quality_sources_v3 (pinned URL + LFS SHA256) -> normalize (is_junk, NFC, SHA dedup) -> policy_screen_pretrain_v1 (same rules as refined_v3) + persona/refusal marker scan -> cross-source MinHash near-dedup (new, small; upstream check: datatrove/datasketch exist, only needed for the dedup step) -> build_document_disjoint_corpus_v2 (uint16 bins + doc spans + manifest) -> locked-eval exclusion audit (audit_compiled_english_facts_eval_leakage_v1) -> receipt.
Compute: CPU only on the Mac (24 cores, load ~8). refined_v3 screen of 1.0B tokens took 4055 s, so ~4.6B tokens is ~5 h on comparable cores.
Disk: Mac NVM has 2.1 TB free; budget ~120 GB (raw parquet ~60 GB, normalized JSONL ~25 GB, bins ~11 GB). WRX80 transfer only after asking WRX80 Lead.

## Open questions flagged for the T64 Lead
- Does "5B unique" count the existing 0.96B? Plan: yes, total >=5B, new documents disjoint from existing by SHA and MinHash.
- Whether to ablate DCLM >=3 vs >=2 (about 0.3 GPU-hours/pair at 25M scale per gap_D estimates) before locking the mix.

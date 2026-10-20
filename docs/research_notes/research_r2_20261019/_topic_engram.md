# Research brief R2-ENGRAM: learning hashed n-gram memory tables, and teacher-tokenizer choices, for an N64-sized LM

## Owner request (verbatim, 2026-10-19)
"The idea of distillation sounds potentially compelling to help us get more out of small parameter sizes. Are there techniques to
help us learn engrams? Can we reasonably change tokenizer to match a good teacher candidate (super modern model, maybe the smallest
Qwen variants from late 2026?) or are there N64 reasons this is a bad idea?"

## Questions
1. Techniques to learn hashed n-gram / memory tables better, with evidence: SCONE (scaling embedding layers) and successors;
   DeepSeek Engram / conditional-memory work; memory layers and product-key memory at scale; kNN-LM / infini-gram style statistics
   initialisation; distillation into memory tables; sparse-embedding optimisers and learning rates; collision handling; quantised
   tables; how table size should scale with model and data. Which are cheap to try in a custom PyTorch trainer?
2. Memory tables on slow storage: published designs where large tables live off-accelerator (CPU RAM, SSD, flash) and are fetched
   per token; prefetchability (lookups that depend only on past tokens); what that implies for tables on a 64 MiB cartridge
   (~14.76 MB/s) and a 512 MB SD card (~0.9 ms per random read).
3. Teacher tokenizer transfer onto OUR 8K tokenizer (keep the N64-friendly vocab, get same-tokenizer logit KD): ZeTT, FOCUS,
   WECHSEL, ALM/tokenkit transfer, others; quality retained for small target vocabularies; compute for a ~0.5-4B teacher on a 24 GB
   GPU; the current smallest strong open teachers (verify actual late-2026 releases and vocab sizes).
4. Changing OUR tokenizer instead (to a teacher's or a 12K/16K one): N64 cost model (head GEMV time scales with vocab: 34.4 ms per
   token at 8,192 x 512; RDRAM fit of the tied matrix), vocabulary trimming, factorised / adaptive-softmax heads, bytes-per-token
   gain. Give a verdict with numbers (ANALYTIC from the stated facts).

## Context (may read)
`/Volumes/NVM/AI Coding Projects/Tensor64/experiments/t64_quality/t64cs_hybrid.py` (engram_v2: hashed token n-gram tables, multi-head),
`/Volumes/NVM/AI Coding Projects/Tensor64/docs/research_notes/2026-10-19_teacher_transfer_stage0_receipt_v1.md`.

## Excluded (do not open)
`2026-10-19_engram_learning_and_tokenizer_transfer_survey_v1.md`, `2026-10-17_gap_C_engram_prior_art_v1.md` (Tensor64 docs/research_notes).

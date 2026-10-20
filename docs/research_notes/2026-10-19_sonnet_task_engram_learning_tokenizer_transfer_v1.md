# Sonnet research task: Engram-table learning techniques + teacher tokenizer transfer (2026-10-19 22:1x PDT)

From `t64-codesign`. Claude Sonnet, medium effort, ~60 min. Research + one committed note only: no GPU/WRX80/console, no downloads
over 2 GB, no paid APIs. WebSearch/WebFetch primary sources; URL + version/date + license per item; label REPORTED / HYPOTHESIS.
Spend the time: read the papers/repos, do not stop after a few searches.

## Owner request (verbatim, 2026-10-19 ~22:1x PDT)
"The idea of distillation sounds potentially compelling to help us get more out of small parameter sizes. Are there techniques to
help us learn engrams? Can we reasonably change tokenizer to match a good teacher candidate (super modern model, maybe the smallest
Qwen variants from late 2026?) or are there N64 reasons this is a bad idea?"

## Context (read first, do not repeat)
`docs/research_notes/2026-10-19_distillation_upstream_survey_v1.md`, `2026-10-17_gap_C_engram_prior_art_v1.md`,
`experiments/t64_quality/t64cs_hybrid.py` (engram_v2: hashed token n-gram tables, multi-head). Measured: Engram L150 3.1695 val NLL vs
MoE L130 3.4215 vs dense L100 3.4598 (1B tokens). N64: output head measured 34.4 ms/token at vocab 8,192, d512 (MEASURED-PHYS);
RDRAM 8 MB (7.6 MB safety limit); PI stream ~14.7 MB/s; Engram tables can live in cart SDRAM (64 MB) or SD (512 MB, 0.89 ms/read).

## Questions
1. Techniques to learn hashed n-gram / memory tables better, with evidence: SCONE ("Scaling Embedding Layers in Language Models",
   2025) and successors; DeepSeek Engram / conditional-memory papers; memory layers / product-key memory at scale; kNN-LM / infini-gram
   style statistics initialization; distillation into memory tables; sparse-embedding optimizer and LR practice; collision handling;
   quantized tables. Which are cheap to try in our trainer?
2. Teacher tokenizer transfer onto OUR 8K tokenizer (so we keep the N64-friendly vocab and get same-tokenizer logit KD): ZeTT (zero-shot
   tokenizer transfer), FOCUS, WECHSEL, ALM/tokenkit tokenizer transfer, others; quality retained after transfer for small models;
   open code; compute for a ~0.5-2B teacher on a 24 GB GPU. Identify the current smallest strong open teachers (verify actual late-2026
   releases and vocab sizes; do not assume).
3. Changing OUR tokenizer instead: vocab-size cost model for the N64 (head GEMV, RDRAM fit, streaming), vocabulary trimming of a big
   tokenizer to 16-32k, factorized/adaptive-softmax heads; bytes-per-token gain. Verdict with numbers (ANALYTIC from the facts above).

## Deliverable
`docs/research_notes/2026-10-19_engram_learning_and_tokenizer_transfer_survey_v1.md`, <1,500 words + source table: ranked experiments
(max 3) with method, code, compute, control, acceptance (val NLL + cloze instrument); clear verdict on tokenizer change vs teacher
transfer. Git: `bash scripts/check_upstream_main_only.sh`; `git add <file>`; `git commit -m "..." -- <file>`; push main.

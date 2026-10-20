# Research brief R2-EVAL: a quality instrument that resolves small deltas between ~10-80M English LMs

## Owner request (verbatim, 2026-10-19)
"Where are we on doing these two things, maximally benefiting from state of the art and existing publications and open source
initiatives rather than just rebuilding from your intrinsic knowledge? - Try distillation from a larger teacher model. - Build a
better benchmark than MC600, which it judges too noisy for these deltas."

## Problem
Current gates: fixed validation NLL (1,024 sequences, seed 1996) and MC600 (600 multiple-choice items mostly from ARC-Easy;
acc_norm ~0.28-0.31 vs chance ~0.245; standard error ~0.019). Decisions like model A vs B = -0.030 (95% CI [-0.060, +0.002]) stay
unresolved. We need deltas of ~0.01-0.03 NLL-equivalent resolved, and an instrument that also tracks knowledge and instruction
following, not just fluency.

## Questions
1. Harnesses that score a custom PyTorch LM with a custom tokenizer by log-likelihood (lm-evaluation-harness custom LM API, BabyLM
   evaluation pipeline (latest edition), OLMES, LightEval, others): integration cost, 128-token context handling, byte-normalised
   scoring.
2. Tasks and datasets informative at 10-100M parameters (above chance) that resolve small deltas: minimal-pair suites (BLiMP and
   successors, EWoK and similar), factual cloze probes (LAMA/T-REx successors for causal LMs, BEAR or newer), LAMBADA-style cloze,
   stratified perplexity / bits-per-byte suites (Paloma or newer), small-model knowledge sets, instruction-following sets usable at
   this scale. For each: item count, license, published scores for ~10-100M models (with source), estimated standard error at our scale.
3. Signal-to-noise methodology: published work on benchmark variance across seeds and checkpoints, signal-to-noise ratios,
   paired tests, item-response-theory or other item weighting, and how to pick metrics that rank models consistently early in
   training. Turn it into a concrete acceptance test for our runs (we have only a single seed of our main baseline; multi-seed
   replicates exist only for smaller 1B-token recipes).
4. Contamination checking of candidate items against a multi-billion-token training corpus (n-gram overlap; existing tools).
5. What to build vs adopt, and a minimal v2 of our instrument given what v1 already has (BLiMP 67k pairs, 648-item answer-span
   cloze set short of a 5k-item target, val bits-per-byte, paired bootstrap).

## Context (may read)
`/Volumes/NVM/AI Coding Projects/Tensor64/docs/research_notes/2026-10-19_eval_instrument_v1_receipt_v1.md`,
`/Volumes/NVM/AI Coding Projects/Tensor64/docs/research_notes/2026-10-15_published_slm_eval_suite_review.md`.

## Excluded (do not open)
`2026-10-19_eval_instrument_upstream_survey_v1.md` (Tensor64 docs/research_notes).
## How to work (same brief for every researcher; graded blind)

You are one of several independent researchers answering this brief; answers are graded blind, per question, by a reviewer who
did not write any of them. Depth and correctness win, not length.

- **Use the deepest research workflow available to you**: a deep-research skill or mode if you have one; otherwise, if you can
  spawn sub-agents, run one researcher sub-agent per question in parallel, then a separate synthesis pass and a fact-check pass
  that re-opens the sources behind every key claim. Spend the time: 45-120 minutes is expected. Do not stop after a few searches.
- **Primary sources, read in full where it matters.** Paper bodies (method, results tables, ablations), official repos (README +
  code), model cards and official reports. Abstracts and blog summaries alone are not enough for a key claim. Target >= 25 distinct
  primary sources actually opened. Search explicitly for 2025-2026 work and verify current releases (do not assume what exists).
  If your web search tool is unavailable, fetch sources with `curl` (arxiv.org/abs + /pdf, export.arxiv.org API, api.github.com,
  huggingface.co/api) and say so.
- **Locators for every key claim**: paper section/table/equation, or repo file:line at a named commit/tag, plus URL and date.
- **Label every claim**: REPORTED (a source says it), ANALYTIC (your arithmetic from stated facts; show it), HYPOTHESIS (your
  judgement). Never present a HYPOTHESIS as REPORTED.
- **Independence**: do NOT open the prior surveys on this topic listed under "Excluded" (they are being re-done). You MAY read the
  repo context files listed under "Context".
- **Blind grading**: do not name yourself, your model, vendor or tool chain in the report.
- **Limits**: no GPU, no WRX80, no Nintendo 64 console/SC64 access, no model downloads > 2 GB, no paid APIs, no git commits, no
  edits inside `/Volumes/NVM/AI Coding Projects/Tensor64` (read only). Write only inside your working directory.
- **Deliverable**: `./REPORT.md` in your working directory (absolute path = your cwd), structured as: (1) answer per question,
  numbered as in the brief; (2) ranked recommendations (max 4) with method, open code (repo, license, last release), data, compute
  on our hardware, control arm and acceptance test; (3) what NOT to build or try, with reasons; (4) what changed in 2025-2026;
  (5) open questions; (6) source table (URL, version/commit/date, license where relevant, what you read); (7) search log
  appendix: queries run and counts of sources searched / opened / cited. Under ~3,000 words plus tables and appendix.

## Project facts (Tensor64; current as of 2026-10-19; trust these over older repo notes)

- Goal: the most capable English LM that runs on a physical Nintendo 64 (+ Expansion Pak, SummerCart64) at 1.0-1.5 tokens/s.
  Hardware: VR4300 CPU 93.75 MHz, RSP vector unit (INT4 GEMV microcode), 8 MB RDRAM (~7.6 MB usable), cartridge SDRAM 64 MiB
  streamed over PI at ~14.76 MB/s (MEASURED), SD card up to 512 MB (~0.9 ms per random read, MEASURED).
- Student models: ~10-80M params; current base ~11.4M unique dense params (d512, 3 layers looped x4, 8 heads / 2 KV, FFN 1024)
  plus hashed n-gram "Engram" tables (can live in cart SDRAM / SD), optional MoE with previous-token routing; INT4 QAT; 128-token
  context; custom 8,192-token English tokenizer (`/Volumes/NVM/AI Coding Projects/Tensor64/experiments/t64_quality/tokenizer.json`,
  3.87 UTF-8 bytes/token on FineWeb-Edu); custom PyTorch model
  `/Volumes/NVM/AI Coding Projects/Tensor64/experiments/t64_quality/t64cs_hybrid.py`.
- N64 output-head cost: 34.4 ms/token at vocab 8,192 x d512 (MEASURED); vocab size is a first-order runtime cost.
- Data: corpus G1 = 4.26-4.59B unique English tokens (available now); G2 ~40-55B estimated (in build). Data repetition is NOT a
  hard ceiling. Latest base L256 = 10B tokens of G1 (val NLL 3.0393 vs 3.0917 for the 2.8B-token L255), but factual/knowledge NLL
  got slightly worse: capacity, not data, limits knowledge.
- Measured quality (1B tokens, same corpus, val NLL): Engram 78.5M (incl. tables) 3.1695; MoE 16x top-1 35.7M 3.4215; dense 12.0M
  3.4598. MC600 (600 ARC-Easy-style MC items) acc_norm ~0.25-0.31 vs chance ~0.245: too noisy for the deltas we judge.
- Compute: WRX80 workstation (Threadripper Pro 5955WX, ~275 GB RAM, RTX 4090 + RTX 3090, 24 GB each, ~4.4 TB free disk; Windows
  native); Mac Pro (large unified memory). Plan as if all are available; give GPU-hours per stage.
- Already built (do not re-propose as new; critique if wrong): eval instrument v1 (per-item NLL/bits-per-byte dumper, BLiMP 67k
  pairs, a 648-item answer-span cloze set, paired bootstrap); teacher-transfer Stage 0 (Qwen3.5-0.8B/2B/4B-Base pinned; 95.3% of
  our 8K token strings exist exactly in the Qwen3.5 vocab; FVT init for the rest; teacher bits-per-byte harness; an ALM-style
  cross-tokenizer distillation trainer is being written).

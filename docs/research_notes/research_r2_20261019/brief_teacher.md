# Research brief R2-TEACHER: choose and prove a teacher moved onto our 8K tokenizer, plus 8K vs 12K/16K

## Owner request (verbatim, 2026-10-19)
"Should we consider a 16K tokenizer, or at least compare the quality to an 8K one? It sounds like moving the trainer model to the
same tokenizer is likely the better option, I don't think we should train our own teacher. Can you prove that this can work well and
keep the quality of the model? Launching work stream to choose and compare potential trainers. Evaluate things like compute and
quality. Imagine that you have any of the resources on either of the workstations available." ("trainer" = teacher model.)
Then: "You can try 12K if that makes more sense."

## Questions
1. Candidate teachers (<= ~8B, strong English, permissive license; verify current releases including late-2026 small Qwen and
   others): size, vocab, license, reported English quality, architecture quirks that affect tooling (e.g. linear-attention layers
   and their kernels), memory and throughput on a 24 GB GPU or a large-memory Mac.
2. Transfer methods onto a much smaller target vocabulary (~250K -> 8K): ZeTT hypernetworks, FOCUS, WECHSEL-style init, ALM
   cross-tokenizer self-distillation, plain re-init + continued pretraining, subset-copy when the small vocab is mostly contained in
   the big one; reported quality retention vs compute; known failure modes for small vocabularies.
3. Proof protocol: tokenizer-independent metrics (bits-per-byte on fixed text before vs after transfer, zero-shot tasks,
   byte-level likelihood agreement with the original teacher, KD usefulness: top-k mass inside the 8K vocab, calibration), with
   thresholds justified by published numbers; GPU-hours per candidate x method on our hardware.
4. Then the KD pilot: offline vs online logits, top-k storage at our vocab, schedules, and the controlled comparison against our
   plain-training recipe at a fixed token budget.
5. 8K vs 12K vs 16K tokenizer for the student: how to build the larger tokenizers compatibly, scoring in bits-per-byte, N64 cost
   (head time scales ~linearly with vocab), effect on 128-token context coverage and on n-gram memory sparsity; and which tokenizer
   the teacher transfer should target given the answer.

## Context (may read)
`/Volumes/NVM/AI Coding Projects/Tensor64/docs/research_notes/2026-10-19_teacher_transfer_stage0_receipt_v1.md`,
`/Volumes/NVM/AI Coding Projects/Tensor64/docs/research_notes/2026-10-19_teacher_transfer_gpu_run_sheet_v1.md`.

## Excluded (do not open)
`2026-10-19_teacher_transfer_workstream_plan_v1.md`, `2026-10-19_distillation_upstream_survey_v1.md`,
`2026-10-19_engram_learning_and_tokenizer_transfer_survey_v1.md` (Tensor64 docs/research_notes).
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

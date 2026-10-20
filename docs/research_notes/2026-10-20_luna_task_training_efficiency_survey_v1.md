# Luna task: prior art for making small-LM training faster and more token-efficient (2026-10-20)

From the T64 Lead (`t64-lead`). Owner words (verbatim, 2026-10-20): "Great, please make sure to continue working on optimizations. This is a significant win to just be calling torch.compile — any other wisdom or research on how to improve performance of our workloads? Make this a persistent, long-running part of your responsibility." Owner routing (relayed 2026-10-20): "Route research back towards Luna with appropriately set goals to motivate it."
Read first: docs/research_notes/2026-10-20_training_perf_program_v1.md (sections 2-5: our workloads, protocol, backlog) and docs/research_notes/2026-10-20_mor_kernel_profile_receipt_v1.md.

## Our workload (so you can judge relevance)
112M-817M parameter decoder-only models, looped core (3 physical layers x 4 loops, weight sharing), Engram n-gram memory, bf16 autocast with INT4 QAT in the last 15 % of steps, WSD schedule, AdamW, 8K tokenizer, sequence length 256, RTX 4090 (24 GB) on Windows (torch 2.14.1 + triton-windows work; flash-attn does not), 200M-2.8B token runs, a few MoE arms (8-32 experts of 512). The target is the best model that will run on a Nintendo 64 at 1-1.5 tok/s, so we care about bits/byte per GPU-hour at small scale, not frontier-scale tricks.

## Goal (success = this report exists with evidence)
For each candidate lever below and any others you find with real evidence, report: primary source (paper, repo commit, or maintainers' write-up, with link and date), the claimed gain and how it was measured (model size, tokens, metric), whether it was tested at <= 1B parameters and < 5B tokens, what it changes (step speed vs sample efficiency vs both), expected interaction with INT4 QAT, weight-shared loops, Engram and tiny vocabularies, Windows availability, and the cheapest-first test we should run (arms, tokens, metric). Candidates: (1) matrix-aware optimizers such as Muon and its successors/variants (and AdamW tuning that the speedrun community found equivalent), (2) the modded-nanogpt / small-LM speedrun record list: which of its changes were architecture/optimizer/numerics vs systems, and which survived scrutiny, (3) cheap activations and norm placements (ReLU^2, QK-norm, etc.), (4) untied head with logit soft-capping and embedding tricks at small vocab, (5) sequence-length and batch-size warm-up/schedules, (6) fused kernels worth having for a 112M model on a 4090 (Liger-kernel, fused CE, fused RMSNorm+residual, Triton on Windows), (7) MoE training throughput at small scale (grouped GEMM, token-sorted dispatch, capacity padding), (8) FP8 training on Ada GPUs and its interaction with INT4 QAT, (9) data ordering/curriculum and quality-filter results that improved loss per token at < 1B parameters, (10) distillation from a larger teacher as a token-efficiency lever (do NOT propose training our own teacher; owner rule).
Depth bar: at least 25 distinct primary sources read (not search snippets), at least 8 candidates with a concrete test plan, and a ranked top-5 list ordered by (expected gain x confidence) / cost for OUR workload with the first experiment spelled out. Mark anything you could not verify from a primary source as UNVERIFIED and do not rank it.

## Output
Write docs/research_notes/2026-10-20_training_efficiency_survey_v1.md (table, ranked top 5, open questions, source list). Commit with explicit paths only: `git commit -m "..." -- <your file>`. No code changes.

## Never
No account signup, payment, API keys, GPU use or run on WRX80/Mac training lanes, no downloads of weights or datasets, no changes to any run directory. Public web research only. No more than 3 hours.

## Receipt (authorized)
`herdr agent prompt t64-lead "[peer luna via herdr; not the owner] training-efficiency survey: <path or blocker>"`; if that fails, print it as your final answer.

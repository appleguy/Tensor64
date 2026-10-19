# Luna task: Q8 prior-art verification + widening (2026-10-19)

Delegate task (Codex gpt-6-luna xhigh), assigned by the T64 Co-design Lead (`t64-codesign`). The receipt to me is authorized: finish
by writing the zd result file this tab was given (no herdr message, no selector). Owner (2026-10-19, P0): "Are we researching broadly
enough in terms of prior art on both model architecture and training data? [...] I'm concerned that we are missing upstream insights."

## Rules
Primary sources only (paper/arXiv abs page, official repo, model card, vendor doc), each OPENED by you, with submission date. External
results are CLAIMED. Tensor64 facts cite repo paths. Never touch running WRX80 jobs, GPUs, queue files, the N64 console, other agents'
uncommitted files, anything under `~`, paid APIs. Commit only your output (`git pull --rebase --autostash`, commit, push).

## Part 1: verify the two first-pass cards
Cards: `docs/research_notes/2026-10-19_capacity_prior_art_architecture_v1.md` (W3a) and
`docs/research_notes/2026-10-19_capacity_prior_art_training_data_v1.md` (W3b). Open every external link; for each, check that the source
exists, the date is right, and each quoted number/claim matches the source. Table: card, claim, source, verdict (OK / WRONG / NOT FOUND /
OVERSTATED), correct value. Flag especially: Looped GPT-BERT 2609.09691, Gated Recurrent Transformers 2608.15062, Lifecycle-Optimal
Tokenization 2608.11361, slvDev/esp32-ai, the 6502 BitNet post, Qwen3.8-Flash-Next, and DeepSeek Engram 2601.07372.

## Part 2: widen (gaps the first pass did not cover). For each: mechanism, claimed result and scale, transfer to N64 limits (RSP INT4
GEMV 120.7 MMAC/s, PI 14.76 MB/s, RDRAM 7.6 MB, SC64 SDRAM 64 MiB, SD 512 MB with 793 us random reads; budget sheet
`2026-10-19_n64_resource_budget_sheet_v1.md`), what Tensor64 already tried (check the ledger / notes), proposed test and cost.
1. Knowledge capacity per parameter and per bit: Allen-Zhu & Li "Physics of Language Models Part 3.3" (bits/param, int8 vs int4,
   MoE, effect of junk data and domain tokens). What it implies for INT4 vs INT8 and for Engram/MoE vs dense.
2. Low-bit QAT scaling: ParetoQ (Meta 2025) and successors on 1-4 bit trade-offs at small scale; BitNet small-model results; does INT2
   or ternary beat INT4 at equal bytes for <100M models?
3. Parameter sharing with per-loop deltas: Relaxed Recursive Transformers (layer-wise LoRA per loop), Mixture-of-Recursions, ALBERT,
   and newer looped/recurrent-depth work; cheap unique params on top of shared loops.
4. Hash/ID-routed and prefetchable MoE: Hash Layers (Roller et al.), Pre-gated MoE, Branch-Train-MiX / domain experts, small-scale MoE
   scaling (e.g. OLMoE, JetMoE, MoE at <100M active), expert offloading/prefetch systems (e.g. on-device MoE caching papers).
5. Memory layers beyond Engram/PKM: UltraMem, lookup/embedding-heavy designs (e.g. "Scaling Embedding Layers", over-tokenized
   input vocab), Gemma 3n PLE details; which give the best quality per stored byte at tiny scale.
6. Speculative / multi-token decoding for compute-bound tiny devices: prompt-lookup / n-gram drafting, Medusa/EAGLE heads, multi-token
   prediction training; acceptance rates for small models; relevance when the GEMV kernel is unpack-bound so batch-k is cheap.
7. Recurrent/SSM alternatives at <100M with no KV cache (RWKV-7, Mamba-2, xLSTM, gated DeltaNet, hybrids): quality vs transformer at
   tiny scale and per-token compute shape.
8. Tiny-model scaling and overtraining: best published results for 10-100M models (SmolLM2-135M, MobileLLM family incl. newest, Pythia
   small, TinyLlama-style overtraining, "scaling laws for over-training"); tokens-per-param where gains stop; distillation results at
   this scale (e.g. MiniPLM, logit KD from a big teacher).
9. Training data for small models since mid-2025 not in W3b (synthetic rephrasing such as WRAP/Nemotron-CC rephrase, BeyondWeb, curated
   QA/textbook mixes, fact-dense data); check W3b first and only add what is missing.

## Deliverable: `docs/research_notes/2026-10-19_capacity_prior_art_gaps_v1.md`
Part 1 table; Part 2 cards; then a ranked top-10 of NEW actionable ideas (expected effect, evidence label, cost, which W1 family or
data lever it feeds, cheapest test). Keep it under ~25 KB.

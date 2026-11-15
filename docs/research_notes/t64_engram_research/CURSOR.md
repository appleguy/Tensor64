# Engram memory research cursor

Decision: choose how checkpoint 81bf07a6's Engram should be trained, balanced and structured, feeding b-913l.8. Options: training recipe first; memory/core rebalance; restructure. Current belief (task card): train rows better, ~50%; flip if small-model evidence shows insufficient updates or another memory design wins. Stop only after sourced synthesis, topic saturation (two passes without conclusion-changing evidence), draft/final Web milestones, and integration.

## Topic status

| Topic | Status | Evidence / open work |
|---|---|---|
| T1 our trained Engram | deep | Recipe confirmed; exact checkpoint per-row effective-update histogram remains unavailable. |
| T2 DeepSeek Engram recipe/small results | deep | Confirms Adam LR×5/WD=0, but published allocation tests are multi-billion total. |
| T3 memory layers / product keys | deep | PKM/Meta plus COUNT, NGM, Memory Grafting show alternatives; no direct N64 fit and mostly larger backbones. |
| T4 over-tokenized n-grams / hash embeddings | deep | Over-Tokenized, Low-Bit, N-Grammer and COUNT cover small-core tables; low-bit baseline zero-initializes rows. |
| T5 memory/core balance <=500M | deep | COUNT controlled ladder includes 60M/100M/190M backbones with 1:1 ngram-to-remaining learned-parameter budget; total-parameter 190M arm is ~380M, but not a ratio sweep. |
| T6 warm-start / sparse optimization / row counts | deep | COUNT paper specifies sparse row-wise AdamW, same LR schedule/betas and WD=0; released reproduction code says it uses dense optimizer. No primary direct-statistics initialization of learned rows found. Run histogram unavailable. |
| T7 N64 ranking | deep | Local capacity model fixes 8 SD sectors/token (4,096 B), 34-byte packed rows / 15 per 512B sector; integer-exact feasibility needs physical checks. |

Saturation rule: per topic, two consecutive passes adding no source that changes a conclusion. Latest three distinct-query search rounds and M1/M2 still required by the lane standard. Decision-lane learning-rate stop also applies.

## Pass 1: ground truth

- Archive `/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-engram-redteam-20261115/engram_arch_packet.zip` identifies the G2B production run: 21,900 steps, 2.87B tokens reported elsewhere in repo, 932,138,496 total params, 805,317,632 Engram table params; 10-Nov run metadata.
- It used `optimizer=adamw`, `lr=.002`, WSD (minimum fraction .1, cooldown .15), 100 warmup steps, `weight_decay=.1`, `engram_lr_mult=5`, QAT INT4/Q15 starting at 75%, batch 16 × seq 256 × grad-accum 32. No `engram_sparse_adam` flag; `engram_vector_hash` is enabled. Thus rows are in ordinary AdamW's no-decay, 5x-LR group—not an independent SparseAdam optimizer.
- Trainer `param_groups()` assigns `engram.tables.*` to WD=0, LR multiplier 5.0. The implementation called `engram_sparse_adam` is actually an in-place sparse-index gradient scatter into a dense `.grad`; it leaves dense AdamW optimizer semantics unchanged. Do not describe it as SparseAdam.
- Active model config has `engram_v2` (orders 2,3; 4 heads; d_head 64; rows 1,179,648 and 1,966,080; 4-bit table), while legacy `use_engram=false`; constructor explicitly instantiates EngramV2 when `engram_v2` is present. 8 tables, 805,317,632 parameters, d_mem=512.
- Initialization: each table normal(0,.02); K projection normal(0,.02), V projection exactly zero. Gate is sigmoid of dot(RMSNorm(hidden), RMSNorm(K(memory)))/sqrt(d); gated V output is residual-added. Injected after executed step 0 in current supplied architecture; archived checkpoint says `engram_after_step=0`.
- Strong correction to the task-card premise: 2.87B tokens are not by themselves evidence of few row updates. Uniform occupancy gives about 2,432 observations per bigram row and 1,459 per trigram row (each of four heads sees a lookup per token). Actual Zipf/hash distribution and effective gradient/optimizer update count need empirical receipt-level verification; current archived metadata does not establish row-update histogram. Most rows likely have at least some lookup exposure, but that is not yet confirmed.
- 805.3M/932.1M = ~86.4% total params in tables; this is not the small-model <=500M setting asked by the literature comparison. Existing 81bf07a6 evidence also says planned SFT skipped; Engram cannot yet be credited with coherent generation.
- Workspace constraint: user explicitly says all writes/commits must stay in canonical Tensor64 repo, while the lane bootstrap points at an AO lane directory outside it. This record and eventual deliverables therefore live under `docs/research_notes/t64_engram_research_20261115/`; do not write to the AO sandbox.

## Pass 2: literature deepening

- DeepSeek Engram appendix reports table Adam LR×5 and zero decay; controlled memory allocation evidence is at 5.7B+ total (568M active at its low point), so do not extrapolate as a <=500M total-model optimum.
- SCONE reports after 100M tokens only 7.3% of entries in a 2,097,152-entry direct vocab table get >100 updates, versus 97.6% for 32,768 entries. This is evidence of sparse direct-embedding updates, not a measured hash-table row histogram for our corpus.
- Over-Tokenized Transformer includes 400M vs 1B matching-loss results with 128× larger input vocabulary; larger tables may require more training. Low-Bit N-Gram paper evaluates 26M–322M models, but its intervention is post-training compression, not a memory/core allocation sweep.
- Product Key Memory reports sparse memory values trained with Adam at 4× base LR; N-Grammer uses Adagrad for tables at .1 vs backbone Adam .001 and reports instability at 10× higher/lower table rates. These support optimizer-specific tuning, not copying rates across architectures.
- Meta Memory Layers at Scale demonstrates token-conditioned key-value memory at much larger scale; it does not establish N64-compatible <=500M gains. Hash Embeddings use shared hash buckets plus per-token weights, but evidence is word-representation/classification-oriented.
- T5 moves from none to first-pass; all topics now have initial evidence and M1 is eligible.

## Search rounds

- Round 1 (pass 1): `DeepSeek Engram 2601.07372 optimizer learning rate weight decay`; `SCONE 2502.01637 training recipe ngram embeddings`; `Over-Tokenized Transformer 2501.16975 ngram scaling`; `Large Memory Layers Product Keys 1907.05242 optimizer`. Four distinct queries, four arXiv pages opened; candidate-producing, not saturation.
- Supplemental query (not a saturation round): `PyTorch SparseAdam sparse gradients embedding optimizer dense parameters limitations`; `PyTorch Embedding sparse True sparse gradients SparseAdam only few optimizers`. Opened two official PyTorch pages. They confirm `nn.Embedding(sparse=True)` emits sparse-layout gradients and that SparseAdam masks parameter/moment updates; our custom scatter path does not satisfy that contract because it explicitly allocates a dense gradient.
- Total opened sources: 6 (4 papers, 2 official docs). Need three final distinct-query rounds of at least five queries each; none completed yet.

- Round 2 (pass 2): `Meta Memory Layers at Scale 2412.09764 128B memory params`; `facebookresearch/memory config 373m license commit`; `Low-Bit N-Gram Embeddings 2610.31646 26M 322M`; `N-Grammer 2207.06366 Adagrad table learning rate`; `Hash Embeddings 1709.03933 sparse representation`; candidate leads `N-Gram Memories at Two Bits 2610.21810` and `small Engram 245M 2026`. Candidate-producing, not saturation.
- Total opened sources: 11 (8 papers, 2 official docs, 1 official repository). M1 first-pass gate met; final saturation not met.

- Round 3 (pass 3): `N-Gram Memories at Two Bits 2610.21810 trained table source statistics`; `small Engram n-gram 245M model parameters ratio`; `small language model n-gram memory 100M 300M paper`; `github Engram ngram embedding language model 100M 2026`; `Over-Tokenized Transformer 400M ngram scaling tokens`; plus COUNT, NGM and Memory Grafting leads. New candidates and changed T5/T6 interpretation; not saturation.
- Opened primary sources this pass: COUNT paper+repo, NGM paper, Memory Grafting paper, Low-Bit paper source sections (already abstract-level logged), lowbit implementation repo. Community leads include one Reddit 102M model report and one HN thread, not treated as verified comparative results.
- Current total opened sources: 21 distinct URLs logged after source ledger update. Topics advanced to deep; none saturated because this pass changed T5/T6 evidence.

## Pass 4: emerging alternatives and negative reports

- TN-gram (arXiv:2606.08347) introduces CP-factorized shared latents across n-gram orders. In the reported experiments, adding Engram heads gives modest validation-loss returns while higher CP rank improves more consistently; this challenges “more independent heads/rows” but is not yet evidence in Tensor64's 512-width/corpus regime. Need inspect model scale, tokens, parameter counts, recipe, code and release status before considering as shortlist.
- Independent Engram replication report on GitHub (t-hertel/Engram) claims 22–30% lower held-out perplexity at 0.5B–4B but no significant downstream benchmark gains (deltas within ±2 points); 0.5B is model backbone and uses very large mmap tables, so it is not evidence for ≤500M total size. Treat as reported, not peer-reviewed. TinyEngram is domain-specific Qwen-0.6B adaptation and not a general-pretraining comparator. NGramStore is a serving/compression backend, not a table-training substitute.
- Pass 4 adds 8 opened pages; total ledger now has 29 URLs. The new search round generated relevant candidates; no saturation.

## Milestones

M1 fired: queued draft once all topics reached first-pass. M1 reply/gaps not yet received or reviewed. M2 waits for saturation; Final-web is Pro and lead sends Synthesis as continuation of existing thread.


## Pass 5–6: local editing and small-model table leads

- Pass 5 opened User as Engram, EngramEdit, ENGRAFT and Meta memory implementation. Editing work is post-training, assumes an Engram base, and is not evidence for pretraining balance. ENGRAFT reports a removable overlay on a Qwen MoE runtime; N64 compatibility unverified.
- Pass 6 searched small-model n-gram tables, statistical initialization, sparse optimization, and <=500M models. Found an author-reported 102M BitNet+hashed-n-gram model, low-bit small-core work already tracked, SCONE, COUNT, and frozen vocabulary-table comparisons. In-domain word embedding initialization is adjacent and does not establish n-gram-row warm-start.
- Search rounds 5 and 6 each used five distinct queries. These remain candidate-producing rounds, not final saturation rounds.
- Current logged sources: 41 rows plus header; pass 6 introduced 5 URLs.
- Open leads: inspect ubermenchh/engram and QLNI artifact claims; inspect Meta repo license/commit/user report; derive/check N64 storage and access constraints; find direct small-model learned n-gram row count/update evidence.

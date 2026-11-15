# Engram memory research cursor

Decision: choose how checkpoint 81bf07a6's Engram should be trained, balanced and structured, feeding b-913l.8. Options: training recipe first; memory/core rebalance; restructure. Current belief (task card): train rows better, ~50%; flip if small-model evidence shows insufficient updates or another memory design wins. Stop only after sourced synthesis, topic saturation (two passes without conclusion-changing evidence), draft/final Web milestones, and integration.

## Topic status

| Topic | Status | Evidence / open work |
|---|---|---|
| T1 our trained Engram | first-pass | Confirmed from archived run metadata + trainer/model: AdamW, base LR .002 WSD/100 warmup, Engram LR multiplier 5, WD 0; 8 multi-head order tables, normal(.02), zero-init V, gated residual after executed step 0. Need verify exact 81bf07a6 checkpoint metadata/table update coverage. |
| T2 DeepSeek Engram recipe/small results | first-pass | Paper opened; extract optimizer/training config, small-model ablations and scope limits. |
| T3 memory layers / product keys | first-pass | PKM paper opened; scale and optimizer details remain. |
| T4 over-tokenized n-grams / hash embeddings | first-pass | Over-tokenized paper opened; explicit 400M/1B result; SCONE opened; detailed recipes remain. |
| T5 memory/core balance <=500M | none | Need small-scale primary ablations and valid parameter budget comparison. |
| T6 warm-start / sparse optimization / row counts | first-pass | PyTorch official docs distinguish sparse-layout gradients required by SparseAdam from merely sparse-valued dense grads; our trainer's in-place scatter writes a dense `.grad`. Need published warm-start/update-count evidence and actual run row histogram. |
| T7 N64 ranking | first-pass | Grounded limits: 8 MB RDRAM core, external SDRAM/SD lookup, integer-exact runtime; quantify costs and compatible designs. |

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

## Search rounds

- Round 1 (pass 1): `DeepSeek Engram 2601.07372 optimizer learning rate weight decay`; `SCONE 2502.01637 training recipe ngram embeddings`; `Over-Tokenized Transformer 2501.16975 ngram scaling`; `Large Memory Layers Product Keys 1907.05242 optimizer`. Four distinct queries, four arXiv pages opened; candidate-producing, not saturation.
- Supplemental query (not a saturation round): `PyTorch SparseAdam sparse gradients embedding optimizer dense parameters limitations`; `PyTorch Embedding sparse True sparse gradients SparseAdam only few optimizers`. Opened two official PyTorch pages. They confirm `nn.Embedding(sparse=True)` emits sparse-layout gradients and that SparseAdam masks parameter/moment updates; our custom scatter path does not satisfy that contract because it explicitly allocates a dense gradient.
- Total opened sources: 6 (4 papers, 2 official docs). Need three final distinct-query rounds of at least five queries each; none completed yet.

## Milestones

Not fired. M1 waits for first-pass coverage of all topics; M2 waits for saturation. Final-web is Pro per task; lead sends Synthesis as continuation of existing thread.

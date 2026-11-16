# D640 Engram training recipe (provisional; research still in progress)

## Recommendation

At the next planned fresh D640 training restart, enable the configured Engram at step 0 and co-train it with the backbone for the full existing WSD schedule. Do not insert a newly initialized table mid-run, pretrain a random table against a frozen core, or freeze either side early as the default. The current D640 run remains unchanged (`use_engram=false`); this recipe does not authorize a live-run change or GPU job.

This is the lowest-risk fit to the evidence, not a claim that the hyperparameters are D640-optimal. DeepSeek trains Engram jointly and reports a 5× table LR multiplier, zero table weight decay, zero-initialized output projection, and shallow single-branch placement; public issue discussion leaves the reason for 5×/zero decay unanswered. Qwen3.8 reports Adam for its n-gram table with weight decay disabled and no special 5× multiplier; this is a competing optimizer precedent, not a direct D640 setting. The small-model independent Engram report and upstream issue #20 both caution that lower training loss may not yield benchmark gains.

## Baseline settings

| Setting | D640 baseline | Evidence / rationale | Cheap check |
|---|---|---|---|
| Activation timing | Enable at global step 0 of a fresh run; no mid-run insertion. | DeepSeek Engram is jointly trained; its full-paper ablations do not establish random-table late insertion. Whittle's late/table-only phases use source-trained compatible row transfer and task-specific losses, not a random D640 table. | On an isolated short probe, verify first forward/backward updates include Engram and all backbone groups; compare against an otherwise identical no-Engram run. |
| Gate and output init | Preserve D640's zero-initialized V/output projection; keep its existing gate init unchanged for baseline. Do not add a gate warmup absent evidence. | DeepSeek reports zero-init output path; D640 code initializes V to zero and table/K projection normally. Zero output starts as a safe residual no-op. | Log initial gate histogram and output/residual norm; assert finite gradients and nonzero output-projection update after first optimizer steps. |
| Table optimizer | Keep AdamW; table group weight decay 0 and LR multiplier 5× the shared schedule, matching current production config. Apply the same warmup/WSD shape as backbone; multiplier scales table LR through it. | DeepSeek uses 5× and zero WD; Qwen3.8 reports Adam with no decay and no special multiplier. Public issue #9 has no maintainer explanation. | Log per-group LR each scheduler phase; inspect table gradients and actual changed rows, not lookup hits alone. |
| Separate/frozen phases | None in baseline. No table-only prefill, alternating update, or frozen-core stage. | Frozen recipient-reader training requires a pretrained compatible table (cross-model transfer); Whittle table-only phases use transferred rows and dependence/teacher objectives. Independent Qwen PLE transfer also reports a frozen table/backbone with a trainable reader and dynamic gate, but validation gains do not establish benchmark improvement. Small-model results are not controlled evidence of superiority over joint training. SCONE separately trains a dedicated f-gram Transformer and precomputes contextual vectors, but that is an architecture redesign, not table-only D640 training. | If testing a stage separately, label it an ablation and require compatible initialization/objective; compare full held-out BPB and downstream/domain metrics. |
| Sparse-row scaling | No optimizer change. Current `F.embedding` uses dense gradient semantics with `nn.Parameter`; SparseAdam is not a drop-in. Maintain AdamW and table LR multiplier. | PyTorch documents sparse gradients as opt-in; zero gradient can still update Adam moments/parameters, unlike `None`. | Add per-table/order/head counts for nonzero gradient rows and rows with actual parameter delta; report both separately from touched/looked-up rows. |
| Table size / quantization | Keep configured V2 rows, four heads, and existing symmetric per-row 4-bit fake-QAT / STE unchanged. Master parameters remain full precision; do not claim optimizer state is packed. | Low-Bit N-Gram reports strong 4-bit retention under a different learned-codebook QAT and larger scratch settings; D640 quantizer differs. No evidence supports importing stochastic rounding. | Same-seed, same-token short 4-bit vs 16-bit table probe; report validation BPB, memory footprint including scales/master/optimizer state, and table-specific update stats. |
| Placement / recurrent loops | Keep one injection at `engram_after_step=0`: after the first complete physical block. Do not repeat it in each group/loop. | D640's hook runs after a complete attention+MoE/FFN block; counter advances over physical traversals. DeepSeek's best location is a single shallow pre-attention branch, so literal layer-number transfer is invalid. | Compare after-first-block vs one later effective traversal only as a paired placement probe, holding initialization/order/data/steps fixed; inspect MoE routing and gate/residual norms. |

## D640 scale and budget

The architecture config specifies 1,179,648 bigram rows and 1,966,080 trigram rows, four heads, `d_head=64`, and 4-bit table values. That is 805,306,368 table parameters: approximately 384 MiB packed nibble payload, or roughly 408 MiB with FP16 per-row scales, before alignment and other runtime overhead. The tables are configured for cartridge placement; the RDRAM ceiling is strict, so validate actual serialized/runtime allocation before enabling. The table is large relative to the small D640 core, but published model-scale ratios do not directly set a good ratio for this recurrent student. Do not enlarge it based on raw paper ratios.

## Probe order (restart-only; no GPU run authorized by this note)

1. Establish a fixed seed/data-order short baseline: step-0 joint training, existing 4-bit QAT, table LR×5, WD0, one post-first-block injection.
2. Paired table-LR arm: 1× vs 5× (optionally 0.5× if compute permits), all else identical. Promote 5× only if the held-out/on metrics support it.
3. Paired precision arm: 4-bit vs 16-bit table path, with identical seeds and tokens. Keep round-to-nearest STE unless evidence justifies a dedicated stochastic-rounding test.
4. Optional placement arm: after first block vs a later effective traversal; never translate DeepSeek's physical-layer index directly into D640's recurrent counter.
5. Only if compatible pretrained rows and a specified auxiliary objective exist, compare a frozen-table/trainable-reader or staged schedule separately; it is not the default.

A short probe is a screening tool, not proof. Use at least two seeds for finalists if budget allows; do not present one-seed differences as robust.

## Required measurements and acceptance

- Evaluate the fixed, admitted P2 DEV partition completely and report validation bits per UTF-8 byte (BPB), with byte denominator and completion/receipt status. Also report relevant disjoint domain slices (e.g. general/code/chat/science) when valid. Do not accept solely on train loss or memory-off delta.
- Report Engram-on quality as primary. An Engram-muted run is a post-hoc reliance stress test, not causal decomposition; DeepSeek explicitly warns table-off inference is train/inference inconsistent.
- Log gate histogram (existing 16 bins), mean, residual/output norm, touched-row fraction and collision estimate. Add gradient-nonzero and actual-parameter-delta row histograms by order/head where affordable; distinguish them from lookups.
- Record LR schedule per group, optimizer, table bit width, master/scale/state bytes, data tokens, seed, placement counter and full DEV completion.
- Compare against no-Engram baseline at matched training tokens and compute, and examine downstream/domain outcomes alongside BPB. Stop or revisit if BPB improves but task/domain results regress.

## Evidence and limits

Primary sources: [DeepSeek Engram paper](https://arxiv.org/abs/2601.07372), [Qwen3.8 technical report](https://arxiv.org/abs/2608.30320), [Low-Bit N-Gram](https://arxiv.org/abs/2610.31646), [cross-model memory transfer](https://arxiv.org/abs/2608.17050), [SCONE](https://proceedings.neurips.cc/paper_files/paper/2025/file/2e067924aeeb02ae9919803fd08d8b4b-Paper-Conference.pdf), [PyTorch Embedding](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Embedding.html), and [PyTorch AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html). Relevant local implementation: `experiments/t64_quality/engram_v2.py`, `experiments/t64_quality/train_t64cs.py`, `experiments/t64_quality/t64cs_hybrid.py`, and `experiments/g2b_sft_design/retro_run/d640/architecture.json`. These paths and source-by-source notes are indexed in `docs/research_notes/t64_engram_training_recipe/SOURCES.tsv` and `sources/`.

Evidence gaps: no controlled D640 study yet compares step-0 vs mid-run insertion, 1× vs 5× table LR, 4-bit vs 16-bit, placement across recurrent traversals, or frozen/joint stages. DeepSeek's public tracker leaves the 5× rationale unresolved; independent small-model results are reported and scale-limited. This recipe remains provisional until the research stopping rule and both required Web rounds are completed.

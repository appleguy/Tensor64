Incomplete: pass 2 — grounded configuration and first-pass literature across T1–T7; saturation and row histogram remain.

# Engram memory: preliminary synthesis

## Current evidence-based direction

Do not accept the premise that the 81bf07a6 Engram rows necessarily received too few updates merely because training saw 2.87B tokens. The checkpoint packet shows an 805,317,632-parameter, eight-table (2-/3-gram × 4 heads) Engram. Under uniform hashing, each row would be observed roughly 1.46k–2.43k times across 2.87B tokens; true Zipf-weighted row coverage/update counts must be read from the run telemetry or recomputed from the bound training order before claiming starvation. The setup already gives table parameters 5× base LR and zero weight decay; this substantially aligns with option (a), but does not prove those settings are optimal or that all rows had effective optimizer updates.

The shipped run used AdamW, not SparseAdam. The optional `engram_sparse_adam` name is misleading: its code performs in-place indexed accumulation into a dense gradient tensor while retaining dense AdamW updates. Its performance/memory benefit is gradient construction, not a row-wise optimizer. PyTorch's [SparseAdam contract](https://docs.pytorch.org/docs/stable/generated/torch.optim.SparseAdam.html) requires sparse-layout gradients; the documented `Embedding(sparse=True)` behavior is distinct from merely having a mostly-zero dense gradient. Tables initialize Normal(0, .02); the value projection is zero-init, making the module initially identity. It is gated by current hidden context and injected after executed step zero.

The parameter proportions are mismatched with the paper question: 805.3M tables are ~86.4% of the 932.1M total model, so this exact configuration is outside <=500M total. Need a real same-data/token small-scale table/core sweep before moving parameters based on literature alone.

## Literature findings (first-pass; not saturated)

- DeepSeek Engram: [paper](https://arxiv.org/abs/2601.07372), §§2–3 and appendix Table 5. The lookup tables use Adam with LR×5 and WD=0—already matching our group. Allocation results include multi-billion total parameter models (lowest comparison 5.7B total/568M active), so they do not establish a ≤500M total-model optimum. Current 805.3M table share (~86.4%) is far beyond the paper's cited sparse budget share; this is a reason to test, not a direct prescription.
- SCONE: [paper](https://arxiv.org/abs/2502.01637), update statistics/appendix. After 100M tokens, 7.3% of entries in a 2,097,152 direct table got >100 updates versus 97.6% for a 32,768 table. This establishes update skew in that setup, not our hash-table row histogram. SCONE uses a separate f-gram generator and precomputed frequent-gram embeddings, a materially different architecture.
- Over-Tokenized Transformer: [paper](https://arxiv.org/abs/2501.16975), small-model scaling results. A 400M model with 128× larger input vocabulary matches a 1B baseline's loss; increased table capacity may need more training. It supports small-model table capacity generally, not this gated hashed Engram setup.
- Low-Bit N-Gram Embeddings: [paper](https://arxiv.org/abs/2610.31646), small-model experiments. Models range from 26M to 322M and train on ~0.5–1B targets; 4-bit table compression preserves most measured table improvement. This is post-training compression evidence, not an allocation/optimizer/warm-start result.
- Product Key Memory: [paper](https://arxiv.org/abs/1907.05242), optimizer/placement ablations. Sparse memory values use Adam at 4× base LR; memory replaces FFN capacity and placement matters. Query-dependent retrieval is a mismatch with N64's strict sequential/exact lookup requirements unless implementation proves otherwise.
- N-Grammer: [paper](https://arxiv.org/abs/2207.06366), training hyperparameter appendix. Table Adagrad LR .1 alongside backbone Adam .001; ±10× table-LR changes were unstable in that experiment. This is evidence that optimizer choice can address sparse adaptation, not a rate to transplant to Engram.
- Meta Memory Layers at Scale: [paper](https://arxiv.org/abs/2412.09764) and [official implementation](https://github.com/facebookresearch/memory). Token-conditioned top-k key/value lookup is a more general alternative, demonstrated at very large memory scales (up to 128B reported); not a ≤500M Engram comparator. Repository license/release and N64 implementation cost remain to inspect.
- Hash Embeddings: [paper](https://arxiv.org/abs/1709.03933). Multiple shared bucket vectors and learned per-item weights trade table footprint for representation; evidence is general word representation/classification, not causal LM n-gram memory.

## Ground-truth pointers

`experiments/cloud_probe/t64cs_hybrid.py` defines legacy two-table module and step-0 injection; `experiments/t64_quality/engram_v2.py` defines v2 hashes, initialization, gate and zero value projection; `experiments/t64_quality/train_t64cs.py` defines optimizer groups; archived `engram_arch_packet.zip` supplies the production run args, architecture and parameter counts. Exact checkpoint update coverage and a usable <=500M comparison are still missing.

## N64-ranked first-pass actions

1. **No architecture change yet (lowest cost/highest certainty):** keep LR×5 and WD=0; retrieve telemetry or replay the exact training order to measure per-row lookup counts, effective nonzero-gradient updates, and quality by table/order. Current archive provides no histogram.
2. **Run a small controlled balance sweep:** hold core, tokens, data, and training recipe fixed; compare Engram parameter shares around 10%, 20%, and current ~86% (plus core-only control), matched by equal total parameters or equal core parameters. Treat the task's ≤500M question as distinct from current 932M checkpoint.
3. **Optimizer experiment:** compare existing dense AdamW group with row-sparse optimizer semantics or Adagrad; ensure sparse gradients are actually sparse-layout. Keep initialization/gate constant.
4. **Only then test representation changes:** SCONE-style frequency selection/shared generator or over-tokenized variants; query-dependent PKM/Meta memory lower priority because of N64 lookup and integer-exact constraints.
5. **N64-specific compression/storage:** 4-bit table evidence supports compact exact representation direction, but verify packed row format, per-row scales/metadata, table lookup latency and SD/SDRAM residency. Never assume quantization is integer-exact without end-to-end equivalence tests.

## Source ledger and progress

Opened-source ledger: `SOURCES.tsv` (11 opened sources); pass log: `LEDGER.tsv`; topic/status cursor: `CURSOR.md`. M1 draft queued, but there is no M1 response to review yet. New findings refine the prior starvation premise and confirm that current optimizer already uses no decay and 5× LR. No saturation or final recommendation yet.

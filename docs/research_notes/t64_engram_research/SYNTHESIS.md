Incomplete: pass 1 — ground truth established; literature and N64 ranking remain.

# Engram memory: preliminary synthesis

## Current evidence-based direction

Do not accept the premise that the 81bf07a6 Engram rows necessarily received too few updates merely because training saw 2.87B tokens. The checkpoint packet shows an 805,317,632-parameter, eight-table (2-/3-gram × 4 heads) Engram. Under uniform hashing, each row would be observed roughly 1.46k–2.43k times across 2.87B tokens; true Zipf-weighted row coverage/update counts must be read from the run telemetry or recomputed from the bound training order before claiming starvation. The setup already gives table parameters 5× base LR and zero weight decay; this substantially aligns with option (a), but does not prove those settings are optimal or that all rows had effective optimizer updates.

The shipped run used AdamW, not SparseAdam. The optional `engram_sparse_adam` name is misleading: its code performs in-place indexed accumulation into a dense gradient tensor while retaining dense AdamW updates. Its performance/memory benefit is gradient construction, not a row-wise optimizer. PyTorch's [SparseAdam contract](https://docs.pytorch.org/docs/stable/generated/torch.optim.SparseAdam.html) requires sparse-layout gradients; the documented `Embedding(sparse=True)` behavior is distinct from merely having a mostly-zero dense gradient. Tables initialize Normal(0, .02); the value projection is zero-init, making the module initially identity. It is gated by current hidden context and injected after executed step zero.

The parameter proportions are mismatched with the paper question: 805.3M tables are ~86.4% of the 932.1M total model, so this exact configuration is outside <=500M total. Need a real same-data/token small-scale table/core sweep before moving parameters based on literature alone.

## Early literature clues (primary sources opened; not final verdicts)

- DeepSeek Engram: [arXiv:2601.07372](https://arxiv.org/abs/2601.07372), §§2–3, 5–6. It advocates canonicalized, multi-head hashed n-grams with contextual gate; paper's main controlled backbone is 3B MoE trained 100B tokens and table budget 1.6B, so the evidence is not yet a <=500M recipe. Need extract explicit optimizer and allocation curves.
- SCONE: [arXiv:2502.01637](https://arxiv.org/abs/2502.01637), abstract. A separate f-gram model generates embeddings for frequent n-grams and embeddings are precomputed, which is an alternative to sparse per-row table learning; training details and N64 feasibility unresolved.
- Over-Tokenized Transformer: [arXiv:2501.16975](https://arxiv.org/abs/2501.16975), §§1, 4, B. It supports over-encoding and reports a 400M model matching a 1B baseline's loss with 128× larger input vocabulary; explicit hash table size and convergence at our token budget need deeper extraction. Authors warn that larger input tables require longer training.
- Product Key Memory: [arXiv:1907.05242](https://arxiv.org/abs/1907.05242), abstract. Sparse key/value memory replaces FFN and can improve capacity/compute tradeoff; query-dependent addressing conflicts with N64's lookup prefetch/integer-exact constraints unless separately demonstrated.

## Ground-truth pointers

`experiments/cloud_probe/t64cs_hybrid.py` defines legacy two-table module and step-0 injection; `experiments/t64_quality/engram_v2.py` defines v2 hashes, initialization, gate and zero value projection; `experiments/t64_quality/train_t64cs.py` defines optimizer groups; archived `engram_arch_packet.zip` supplies the production run args, architecture and parameter counts. Exact checkpoint update coverage and a usable <=500M comparison are still missing.

## Source ledger and progress

Opened-source ledger: `SOURCES.tsv` (6 opened primary sources); pass log: `LEDGER.tsv`; topic/status cursor: `CURSOR.md`. New facts this pass correct the prior starvation assumption and clarify that current optimizer already uses no decay and 5× LR. No final recommendation yet.

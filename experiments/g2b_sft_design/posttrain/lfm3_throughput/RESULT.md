Incomplete: requested 1M-token Vault JSONL was not produced; awaiting owner direction on nonzero GPU Shared Usage.
Commit: 20967f5a adds chunked decode, long-doc splitting and top-k device flags; defaults unchanged.
Test: python3 -m unittest experiments.g2b_sft_design.posttrain.test_llama_prefill_topk -v (8 passed); py_compile and git diff --check passed.
Left: initial run briefly used both GPUs before stopping; 3070-only smoke showed 148 MiB Shared Usage/~1.5 GiB dedicated; 3090 lease remains active; parity, throughput, shards and Beads integrate incomplete.
Next-difficulty: 3.0 owner direction and hardware-gated scoring/parity remain.

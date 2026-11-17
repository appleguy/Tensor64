Incomplete: packed multi-document LFM3 scoring fails the required 1e-3-nat parity check; GPU0 lease l-aq5egd remains with t64-train-sonnet, so 3090 and dual-shard runs are pending.
Code: 20967f5a adds opt-in batch/sequence controls; e1610344 adds opt-in interleave/SWA controls; defaults remain single-document and unchanged.
Tests: python3 -m unittest experiments.g2b_sft_design.posttrain.test_llama_prefill_topk -v (9 passed); py_compile and git diff --check passed.
3070 d1 b8192/u4096/t4: 2003.5 tok/s, 3009/8192 MiB peak, 90.1% avg util, 138.65 h/1B; d2 1909.7 tok/s and d4 1822.9 tok/s both fail parity.
Extra d2 b8192/u4096/t4 + kv-unified/SWA/interleave: 1671.8 tok/s, 4078 MiB, 90.0% util; 50 docs, max |Δ| .991197 nats, 38,431/38,879 rows changed.
Next-difficulty: 4.0 resolve quantized multi-sequence parity and await GPU0 lease release before 3090/dual-shard runs.

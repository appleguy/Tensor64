Incomplete: 3070 one-doc scoring/output delivered; packed multi-doc parity fails; GPU0 lease l-aq5egd remains with t64-train-sonnet, so 3090 and dual-shard runs are pending.
Code commits: 20967f5a, e1610344 (opt-in controls; defaults unchanged). Tests: python3 -m unittest experiments.g2b_sft_design.posttrain.test_llama_prefill_topk -v (9 passed); py_compile and git diff --check passed.
3070 d1 b8192/u4096/t4: 2003.5 tok/s, 3009/8192 MiB, 90.1% avg util, 138.65 h/1B; d1 oracle max |Δ| 3.9e-6. d2/d4 fail; d2 max |Δ| .991197 nats.
Output: /Volumes/NVM/Tensor64-Private/working/b-856u0/lfm3_top32_1m.jsonl; 226 docs, 804469 tokens, top-32, 1843.3 tok/s; 3717 MiB, 94% avg / 100% max util; sampled shared usage 592 MiB plus 320 MiB CUDA_Host; path mailed to t64-tok-sonnet.
Next-difficulty: 4.0 parity remains unresolved; 3090/combined rates and shared-memory-free verification await GPU0 release.

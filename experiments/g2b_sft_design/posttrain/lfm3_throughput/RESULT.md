Incomplete: packed 50-doc parity still fails; GPU0 lease l-q64spt remains with t64-train-perf; GPU1 lease l-uq0pz9 was released and Fooocus now uses ~4.2 GiB (do not touch).
Code: 20967f5a batch controls; e1610344 optional interleaved sequence order and full-SWA flag; defaults unchanged.
Test: python3 -m unittest experiments.g2b_sft_design.posttrain.test_llama_prefill_topk -v (8 passed); py_compile/diff-check passed; extra output JSONL validated: 226 records, 804469 LFM3 tokens, top-32 per row.
3070 parity-safe d1 b8192/u4096/t4 = 2003.5 tok/s, 3009/8192 MiB, 90.1% util, max delta 3.9e-6 (138.65 h/1B); packed d2=1909.7 tok/s, 4135 MiB, 87.2% (145.46 h/1B); d4=1822.9 tok/s, 6383 MiB, 81.3% (152.38 h/1B). Extra output: 1002885 mix8k source tokens→804469 LFM3 tokens, 1843.3 tok/s, 3717 MiB peak, path mailed to t64-tok-sonnet.
Next-difficulty: 4.0 parity/debug on leased GPU, then 3090 and combined-shard benchmarks; Beads integration remains.

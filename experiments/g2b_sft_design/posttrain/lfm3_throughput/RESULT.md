Incomplete: packed 50-doc parity fails on 3070 (d2 b8192/u4096: max 0.8387 nats, 38,696/38,879 top-ID rows; d4 b16384/u8192: max 1.1782 nats, 38,793/38,879); GPU0 lease l-q64spt remains with t64-train-perf.
Commit: 20967f5a added chunked LFM3 scoring controls; defaults unchanged; recent 3070 runs use lease l-uq0pz9.
Test: python3 -m unittest experiments.g2b_sft_design.posttrain.test_llama_prefill_topk -v (8 passed); py_compile/diff-check passed; extra output JSONL validated: 226 records, 804469 LFM3 tokens, top-32 per row.
3070 parity-safe d1 b8192/u4096/t4 = 2003.5 tok/s, 3009/8192 MiB, 90.1% util, max delta 3.9e-6 (138.65 h/1B); packed d2=1909.7 tok/s, 4135 MiB, 87.2% (145.46 h/1B); d4=1822.9 tok/s, 6383 MiB, 81.3% (152.38 h/1B). Extra output: 1002885 mix8k source tokens→804469 LFM3 tokens, 1843.3 tok/s, 3717 MiB peak, path mailed to t64-tok-sonnet.
Next-difficulty: 4.0 multi-sequence parity and GPU0 lease release block 3090/dual-shard runs; Beads integration remains.

Incomplete: d2 scoring fails 50-doc parity (max 0.924 nats; 38,695/38,879 top-ID rows changed); GPU0 lease l-q64spt active; 3090/combined runs, sweeps and Beads integration remain.
Commit: 20967f5a added chunked LFM3 scoring controls; defaults unchanged.
Test: python3 -m unittest experiments.g2b_sft_design.posttrain.test_llama_prefill_topk -v (8 passed); py_compile/diff-check passed; output JSONL validated: 226 records, 804469 LFM3 tokens, top-32 per row.
3070 parity-safe d1 b8192/u4096/t4 = 2003.5 tok/s, 3009/8192 MiB, 90.1% util, max delta 3.9e-6; extra output: 1002885 mix8k source tokens→804469 LFM3 tokens, 1843.3 tok/s, 3717/8192 MiB peak, 94% avg/100% max util, 436.43s; Shared Usage sample 592 MiB (CUDA_Host buffer 320 MiB; no VRAM exhaustion); path mailed to t64-tok-sonnet.
Next-difficulty: 4.0 3090 lease release, multi-sequence parity and dual-GPU shard measurements remain.

Incomplete: d2 scoring fails 50-doc parity (max 0.924 nats; 38,695/38,879 top-ID rows changed); GPU0 lease l-q64spt remains active, so 3090 and combined runs are pending.
Commit: 20967f5a added chunked LFM3 scoring controls; b6f7847a recorded prior incomplete state.
Test: python3 -m unittest experiments.g2b_sft_design.posttrain.test_llama_prefill_topk -v (8 passed); py_compile and git diff --check passed.
3070: best parity-safe d1 b8192/u4096/t4 = 2,003.5 tok/s, 3,009/8,192 MiB dedicated, 90.1% avg utilization; max logprob delta 3.9e-6; WDDM shared usage is llama.cpp host logits storage, not VRAM overflow.
Next-difficulty: 4.0 multi-sequence LFM3 parity and GPU0 lease release block completion.

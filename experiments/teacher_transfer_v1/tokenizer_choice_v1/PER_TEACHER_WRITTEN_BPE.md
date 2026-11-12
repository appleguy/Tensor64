# Per-teacher written-answer BPE (t-train.8), 2026-11-12

Builder: `build_teacher_written_tokenizers.py`; metrics: `PER_TEACHER_WRITTEN_BPE_metrics.json`. Held-out = 15% source-family fold of the 1,593 matched SFT records (train 1,3xx answers). Same P1 envelope as P16 (controls 0..8, ByteLevel, regex).

| Tokenizer | vocab | tok/char reviewed (SFT-C) | tok/answer reviewed | tok/char Qwen-written | tok/char Nemotron-written | prompt tokens mean/p95/max (20 gate questions) |
|---|---|---|---|---|---|---|
| P16 control | 16384 | 0.2150 | 38.42 | 0.2102 | 0.2057 | 19.7 / 28 / 28 |
| qwen-mix-16k | 16384 | 0.2135 | 38.14 | 0.2086 | 0.2029 | 20.2 / 29 / 31 |
| nemo-mix-16k | 16384 | 0.2133 | 38.12 | 0.2085 | 0.2028 | 20.2 / 29 / 31 |
| qwen-mix-24k | 24576 | 0.2045 | 36.53 | 0.1997 | 0.1938 | 19.7 / 29 / 30 |
| nemo-mix-24k | 24576 | 0.2045 | 36.53 | 0.1997 | 0.1938 | 19.7 / 29 / 30 |
| qwen-ans (answers only) | 8934 (cannot reach 16k) | 0.2524 | 45.10 | 0.2468 | 0.2471 | 24.9 / 33 / 35 |
| nemo-ans (answers only) | 9238 (cannot reach 16k) | 0.2548 | 45.53 | 0.2460 | 0.2431 | 25.0 / 33 / 36 |

`mix` = fit_v3 (P16's fit corpus) + the train-split answers. 375 KB of answers are 0.9% of the mix, so the two teachers' mixes are indistinguishable (<0.001 tok/char); the teacher's wording does not change the tokenizer at this corpus size. The 24k gain is vocabulary size (-4.9% tokens/char vs P16), not teacher specificity. Answers alone saturate near 9k merges and are worse than P16.

## ROM / RAM bytes (n64_cost_rows.tables; tokenizer tables = merges 8/merge + offsets 4(V+1) + pool + 512 byte map)
| | tokenizer tables | embed rows (272 B/row) | head_b | logits (4V) | placer |
|---|---|---|---|---|---|
| P16 | 295,725 | 4,456,448 | 1,048,576+8,192 | 65,536 | feasible, rdram_free 14,256, 56.0 ms/tok PI |
| qwen-mix-16k | 296,019 | same | same | same | identical (56.0 ms) |
| nemo-mix-16k | 296,042 | same | same | same | identical |
| mix-24k (either) | 451,656 | 6,684,672 | 1,585,152 | 98,304 | INFEASIBLE at the current RDRAM policy (logits alone +32,768 B vs 14,256 B free) |

24k costs +2.23 MB embed rows, +0.53 MB head, +156 KB tokenizer tables over P16 and does not place without freeing RDRAM; it needs the RSP/memory plan to change first. Tokens/char gain 4.9% is the only upside measured here; quality per ROM byte still needs the short-run students (GPU1 slot after the 8-seed verdict).

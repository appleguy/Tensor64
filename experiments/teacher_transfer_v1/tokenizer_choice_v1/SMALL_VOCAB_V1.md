# SMALL_VOCAB_V1 (t-train.20)

CPU-only. 4K/6K are fresh fits with the frozen-8K recipe (fit_v3 + 21,003 chat1m train answers, P1 envelope); the 8K refit reproduces sha 27ac228a (asserted). 12K/16K are the t-train.8 mix fits. T4/T8 are the per-teacher closure tokenizers (tokenizer_choice_v4). Texts: panel391 (391 answers) and 5,000 chat1m answers (sha-ordered sample). Script: `small_vocab_v1.py`; data: `SMALL_VOCAB_V1.json`.

KD columns (chat1m 5k sample, all four teachers; panel391 is in the JSON): **soft** = share of student positions with a soft target; **short** = skipped, teacher token shorter than student token; **bnd** = share of teacher token boundaries that are student boundaries. Remainder of positions = inside a longer teacher token (hard target only).

| student | tok/ans panel | B/tok panel | tok/ans chat | B/tok chat | ms/tok | s/ans chat | embed B (cart) | RDRAM head B | embed freed vs 8K in experts | Nemotron soft/short/bnd | Qwen3.6 | Ling | Mellum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4K | 47.9 | 3.81 | 56.1 | 3.79 | 168.4 | 9.44 | 1,392,640 | 338,176 | +2.67 | 78.0%/0.5%/98.9% | 77.0%/0.4%/99.0% | 76.8%/0.4%/99.2% | 74.3%/2.9%/96.0% |
| 6K | 43.9 | 4.16 | 51.8 | 4.10 | 179.5 | 9.31 | 2,088,960 | 486,656 | +1.33 | 84.2%/0.5%/98.8% | 83.1%/0.5%/98.9% | 82.9%/0.4%/99.1% | 80.2%/3.2%/95.9% |
| 8K | 41.7 | 4.38 | 49.5 | 4.29 | 190.6 | 9.43 | 2,785,280 | 635,136 | +0.00 | 88.0%/0.7%/98.7% | 87.0%/0.6%/98.9% | 86.8%/0.5%/99.1% | 83.8%/3.4%/95.8% |
| 12K | 39.0 | 4.68 | 47.0 | 4.52 | 212.8 | 10.00 | 4,177,920 | 932,096 | -2.67 | 91.8%/1.1%/98.2% | 91.1%/0.8%/98.5% | 91.0%/0.7%/98.8% | 88.0%/3.8%/95.6% |
| 16K | 37.7 | 4.85 | 45.7 | 4.65 | 235.0 | 10.74 | 5,570,560 | 1,229,056 | -5.33 | 93.8%/1.4%/97.8% | 93.4%/0.9%/98.4% | 93.4%/0.8%/98.7% | 90.3%/3.9%/95.5% |
| Nemotron-T4 | 49.3 | 3.70 | 59.9 | 3.55 | 168.4 | 10.09 | 1,392,640 | 338,176 | +2.67 | 74.2%/0.0%/99.9% | 73.0%/0.0%/99.8% | 72.7%/0.0%/99.9% | 70.2%/2.5%/96.5% |
| Nemotron-T8 | 42.5 | 4.30 | 52.5 | 4.05 | 190.6 | 10.01 | 2,785,280 | 635,136 | +0.00 | 84.6%/0.0%/100.0% | 83.2%/0.1%/99.7% | 82.9%/0.0%/99.8% | 79.8%/3.0%/96.4% |
| Qwen3.6-T4 | 49.1 | 3.72 | 59.8 | 3.55 | 168.4 | 10.08 | 1,392,640 | 338,176 | +2.67 | 74.1%/0.1%/99.7% | 73.2%/0.0%/100.0% | 72.8%/0.0%/99.8% | 70.3%/2.5%/96.5% |
| Qwen3.6-T8 | 42.4 | 4.31 | 52.3 | 4.07 | 190.6 | 9.97 | 2,785,280 | 635,136 | +0.00 | 84.7%/0.1%/99.6% | 83.8%/0.0%/100.0% | 83.2%/0.0%/99.8% | 80.1%/3.0%/96.4% |
| Ling-T4 | 49.0 | 3.73 | 59.9 | 3.55 | 168.4 | 10.08 | 1,392,640 | 338,176 | +2.67 | 74.0%/0.1%/99.7% | 73.0%/0.0%/99.8% | 72.9%/0.0%/100.0% | 70.2%/2.5%/96.5% |
| Ling-T8 | 42.3 | 4.32 | 52.2 | 4.07 | 190.6 | 9.96 | 2,785,280 | 635,136 | +0.00 | 84.7%/0.1%/99.6% | 83.6%/0.1%/99.7% | 83.5%/0.0%/100.0% | 80.2%/3.0%/96.3% |
| Mellum-T4 | 50.7 | 3.60 | 61.9 | 3.43 | 168.4 | 10.43 | 1,392,640 | 338,176 | +2.67 | 71.3%/0.1%/99.4% | 70.5%/0.0%/99.6% | 70.3%/0.0%/99.7% | 72.8%/0.0%/100.0% |
| Mellum-T8 | 43.8 | 4.17 | 54.1 | 3.93 | 190.6 | 10.31 | 2,785,280 | 635,136 | +0.00 | 81.5%/0.1%/99.3% | 80.6%/0.1%/99.6% | 80.4%/0.0%/99.7% | 83.4%/0.0%/100.0% |

Gemma4 and Xing4.0: unsupported (not ByteLevel), not scored.

Cost model (D640): embedding row 340 B on the SC64 cart; RDRAM-resident = head A 41,216 B + head B 64.5·V + logits/q6 8·V. ms/token is linear through the measured 8K 190.6 and 16K 235.0 (4K/6K/12K are interpolated/extrapolated, not measured). s/answer = ms/token x chat1m tokens/answer. Freed bytes are priced in D640 experts (est. 522,240 B each: 3 matrices 512x640 i4 + per-64 scales; x5v6_moe.expert_size was not importable standalone, so this is an equivalent calculation); the cart embedding is the big freed item (4K frees 1.39 MB = 2.7 experts; 6K 1.3), but RDRAM freed is only 0.30 MB at 4K (0.57 expert).

## What this means

Smaller vocabularies do lose soft-target coverage, mostly because student tokens get shorter and more of them fall *inside* a longer teacher token (hard target only): Nemotron soft share is 93.8% at 16K, 88.0% at 8K, 84.2% at 6K, 78.0% at 4K. The teacher-shorter skip is not the cause (under 1.5%, except Mellum at 3-4%), and teacher boundaries stay ~96-99% student boundaries at every size, so the signal that is lost is per-position density, not alignment quality. Seconds per answer is flat (~9.3-9.4 s from 4K to 8K, 10.0 at 12K, 10.7 at 16K) because fewer bytes per token (3.8 vs 4.3) cancels the cheaper token, so 4K buys no speed, only bytes (2.7 experts of cart, 0.57 of RDRAM). Quality at 4K/6K needs a training run; this study cannot say. Mellum maps clearly worse than the other three at every size (soft about 3-4 points lower, with 3-4% short-teacher skips vs under 1% for the rest); Nemotron, Qwen3.6 and Ling are within 1 point of each other. A per-teacher student tokenizer does not raise coverage enough to matter: the closure tokenizers drive the short-teacher skip to ~0 and their own teacher's boundary share to 100%, but their soft share on their own teacher is lower than the mixed tokenizer at the same size (8K: Nemotron-T8 84.6% vs mix 88.0%; Qwen3.6-T8 83.8% vs 87.0%; Ling-T8 83.5% vs 86.8%; Mellum-T8 83.4% vs 83.8%), and they cost 2.5-4.6 more tokens per answer (52.2-54.1 vs 49.5) with worse coverage of the other teachers. The mixed fit is the better choice, though the choice is about KD density only; student quality is untested.

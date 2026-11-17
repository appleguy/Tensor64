# Tiny published checkpoints vs D640 (t-train.37)

Held-out200 / fixed95 / panel391 bpb (answer NLL / ln2 / UTF-8 bytes, EOS excluded), CPU only, HF bf16 weights.
INT4 = symmetric G64 fake-quant on all nn.Linear (in%64==0); embeddings/lm_head stay bf16.
Stopped = fixed95 items whose greedy decode (cap 64) ended on a stop token.

| model | prec | heldout200 | fixed95 | panel391 | stopped/95 |
|---|---|---|---|---|---|
| Monad 57M | bf16 | 1.2936 | 1.4268 | 1.1731 | 1 |
| Monad 57M | INT4 G64 | 1.5167 | 1.7064 | 1.3451 | 3 |
| SmolLM2-135M-Instruct | bf16 | 1.2433 | 1.4305 | 1.0740 | 39 |
| SmolLM2-135M-Instruct | INT4 G64 | 1.3537 | 1.5654 | 1.1622 | 6 |
| Falcon-H1-Tiny-90M-Instruct | bf16 | 1.5427 | 1.8177 | 1.2938 | 0/24* |
| Falcon-H1-Tiny-90M-Instruct | INT4 G64 | 1.8497 | 2.2558 | 1.4824 | 1/24* |
| D640 250M | bf16 | 1.8665 | 2.3384 | 1.4027 | 14 |
| D640 1B | bf16 | 1.7191 | 2.1523 | 1.2934 | 4 |
| D640 2.25B | bf16 | 1.7921 | 2.3097 | 1.2850 | 1 |
| D640 5B | bf16 | 1.6380 | 2.0503 | 1.2269 | 0 |
| D512-7632 | bf16 | 1.4616 | 1.8272 | 1.0995 | 1 |
| 81bf07a6 | bf16 | 1.4163 | 1.8013 | 1.0325 | 0 |
| D640 step 50000 (7.35B tok) | INT4 q15 QAT | 1.6241 | 2.0667 | n/a (panel391 scored differently: nll_own 3.5214) | n/a |
| D640 step 50000 + hot-INT3 QAT (47 tensors) | mixed INT3/INT4 | 1.6508 | 2.1030 | n/a | n/a |

*Falcon stopped counts are on the first 24 fixed95 items only, decode cap 32 (no mamba_ssm on CPU, ~1.4 s/token); bpb uses all 200 items.
Not comparable to the /95 rows; 0/24 is a lower bound under the short cap. Other models: cap 64 on all 95 (D640 used 96 for story prompts).
Per-item rows: /Volumes/NVM/Tensor64-Private/results/tiny-published-quality/ (falcon/ for Falcon).
Script: experiments/g2b_sft_design/retro_run/review/tiny_published_score.py (--gen-limit added for Falcon)

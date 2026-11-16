# D640 read-only checkpoint checks

Checkpoint step 9540 (tokens_seen 1250426880), CPU, eval mode (no expert drops), no training.
Held-out set: P2 DEV, 240 docs (sha-checked), BOS+text+EOS packed, 419 non-overlapping 512-token windows.
n = 214528 target tokens for a, c, d and b teacher-forced. b decode: 8 windows x 64 positions = 512 tokens.
Script: `checkpoint_evals.py`; raw numbers: `checkpoint_evals.json`. Base model with q15 (perf patches are loss-identical per the trainer self-test). Position 0 of each window uses default_h/BOS context. SE is across windows.

## a. MoE routing (prev_token_early live vs same-token route)
Same-token = router applied to early_norm(x + shared_ffn) of that step's own token, compared with the live (tied) route. Chance = 0.10.

| group | layer | loop 0 agree | loop 1 agree |
|---|---|---|---|
| 0 | 0 | 0.260 | 0.220 |
| 0 | 1 | 0.167 | 0.169 |
| 1 | 0 | 0.154 | 0.147 |
| 1 | 1 | 0.188 | 0.176 |
| 2 | 0 | 0.161 | 0.153 |
| 2 | 1 | 0.164 | 0.160 |
| 3 | 0 | 0.151 | 0.146 |
| 3 | 1 | 0.159 | 0.155 |
| 4 | 0 | 0.149 | 0.136 |
| 4 | 1 | 0.132 | 0.133 |

| route executed | CE | delta vs live (SE) |
|---|---|---|
| live prev_token_early | 3.7598 | - |
| same-token | 4.3065 | +0.547 (0.009) |

Means: the router is trained on prev-token state, so same-token top-1 is near chance and swapping it costs 0.55 nats. This is not evidence for or against same-token routing as a trained option; RECIPE item 5 needs a training run, not this swap.

## b. Shared KV
| form | shared (trained) CE | full per-loop KV CE | delta (SE) | n tokens |
|---|---|---|---|---|
| teacher-forced | 3.7598 | 3.9620 | +0.202 (0.005) | 214528 |
| decode (prefix recompute, positions 0-63) | 3.4365 | 3.6088 | +0.172 | 512 |

Decode max |logit diff| vs teacher-forced: 1.1e-5 (shared), 1.2e-5 (full). There is no incremental-decode API, so decode = per-step prefix recompute, last-position logits. Causal, so equal to cached decode.
Means: decode matches teacher-forced, so shared KV costs nothing at inference. Full per-loop KV is worse because weights were trained with sharing; this gap is not a measure of what untrained full KV would give (RECIPE item 3 parity needs a run).

## c. QAT
| forward | CE | delta vs fake-QAT (SE) |
|---|---|---|
| fake-QAT (trained, q15) | 3.7598 | - |
| float | 3.7224 | -0.037 (0.002) |

Means: fake-QAT costs 0.037 nats vs float on held-out; deployed int4 quality should be judged on the QAT path.

## d. Length (512-token windows, trained path)
| positions | CE |
|---|---|
| 0-255 | 3.182 |
| 256-511 | 4.338 |
| late - early | +1.156 (0.027) |

Per 64-position bucket: 3.398, 3.138, 3.103, 3.088, 3.051, 3.403, 5.048, 5.850. Float: 3.151 / 4.294.
Means: loss is flat to ~position 320 then rises sharply (5.0, 5.9 at 384-511), so 256-trained context does not extrapolate; use seq_len 512 in training or cap context at ~320.

## d (rerun). Length at step 17172 (ckpt_step_17172.pt, 512-token windows, 419 windows)
| positions | CE (QAT) | CE (float) |
|---|---|---|
| 0-255 | 3.102 | 3.064 |
| 256-511 | 3.743 | 3.636 |
| late - early | +0.641 (se 0.023) | |

Per 64-position bucket: 3.326, 3.062, 3.026, 2.995, 2.968, 3.232, 4.021, 4.753.
Step 9540 had late-early +1.156; the gap shrank to +0.641 by step 17172, but positions 384-511 are still 1.0-1.8 nats above the early ones. Seq 512 training is still needed.

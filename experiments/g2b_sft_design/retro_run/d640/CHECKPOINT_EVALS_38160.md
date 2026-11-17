# D640 checkpoint checks, step 38160

Checkpoint `ckpt_step_38160.pt` step 38160 (tokens_seen 5001707520), CPU, eval mode, no training. Baseline = step 9540 (`checkpoint_evals.json`); delta = this step - baseline (negative = better).
Held-out: P2 DEV, 240 docs, 419 non-overlapping 512-token windows, n = 214528 target tokens. Script `checkpoint_evals.py`; raw `CHECKPOINT_EVALS_38160.json`.

## a. MoE routing

| route executed | CE | baseline CE | delta vs baseline |
|---|---|---|---|
| live prev_token_early | 3.1704 | 3.7598 | -0.589 |
| same-token | 3.9908 | 4.3065 | -0.316 |

Same-token minus live: +0.820 (SE 0.010); baseline 0.5467.

| group | layer | loop | top-1 agree | baseline | delta |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0.275 | 0.260 | +0.015 |
| 0 | 0 | 1 | 0.242 | 0.220 | +0.022 |
| 0 | 1 | 0 | 0.178 | 0.167 | +0.011 |
| 0 | 1 | 1 | 0.176 | 0.169 | +0.008 |
| 1 | 0 | 0 | 0.168 | 0.154 | +0.014 |
| 1 | 0 | 1 | 0.162 | 0.147 | +0.015 |
| 1 | 1 | 0 | 0.185 | 0.188 | -0.003 |
| 1 | 1 | 1 | 0.173 | 0.176 | -0.003 |
| 2 | 0 | 0 | 0.167 | 0.161 | +0.006 |
| 2 | 0 | 1 | 0.158 | 0.153 | +0.005 |
| 2 | 1 | 0 | 0.164 | 0.164 | +0.001 |
| 2 | 1 | 1 | 0.166 | 0.160 | +0.006 |
| 3 | 0 | 0 | 0.149 | 0.151 | -0.002 |
| 3 | 0 | 1 | 0.151 | 0.146 | +0.005 |
| 3 | 1 | 0 | 0.118 | 0.159 | -0.040 |
| 3 | 1 | 1 | 0.112 | 0.154 | -0.043 |
| 4 | 0 | 0 | 0.143 | 0.149 | -0.006 |
| 4 | 0 | 1 | 0.134 | 0.136 | -0.002 |
| 4 | 1 | 0 | 0.148 | 0.132 | +0.016 |
| 4 | 1 | 1 | 0.145 | 0.133 | +0.012 |

## b. Shared KV

| form | shared CE | full per-loop KV CE | full - shared (SE) | baseline gap | shift |
|---|---|---|---|---|---|
| teacher-forced | 3.1704 | 3.4638 | +0.293 (0.005) | 0.2022 | +0.091 |
| decode (prefix recompute, pos 0-63, 512 tok) | 3.3395 | 3.4888 | +0.149 | 0.1723 | -0.023 |

Decode max |logit diff| vs teacher-forced: 1.3e-05 (shared), 1.5e-05 (full).

## c. QAT

| forward | CE | baseline CE | delta vs baseline |
|---|---|---|---|
| fake-QAT (trained) | 3.1704 | 3.7598 | -0.589 |
| float | 3.1246 | 3.7224 | -0.598 |

Float minus QAT: -0.046 (SE 0.001); baseline -0.0374.

## d. Length (512-token windows, positions 0-255 vs 256-511, trained path)

| positions | CE (QAT) | baseline | delta | CE (float) |
|---|---|---|---|---|
| 0-255 | 2.9906 | 3.1817 | -0.191 | 2.9646 |
| 256-511 | 3.3503 | 4.3379 | -0.988 | 3.2846 |
| late - early | +0.360 (SE 0.022) | 1.1563 | -0.797 | |

Per 64-position bucket (QAT): 3.227, 2.945, 2.916, 2.874, 2.856, 3.121, 3.478, 3.947; baseline: 3.398, 3.138, 3.103, 3.088, 3.051, 3.403, 5.048, 5.850

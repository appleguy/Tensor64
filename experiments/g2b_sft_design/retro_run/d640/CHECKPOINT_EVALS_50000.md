# D640 checkpoint checks, step 50000

Checkpoint `final.pt` step 50000 (tokens_seen 7349993472), CPU, eval mode, no training. Baseline = step 9540 (`checkpoint_evals.json`); delta = this step - baseline (negative = better).
Held-out: P2 DEV, 240 docs, 419 non-overlapping 512-token windows, n = 214528 target tokens. Script `checkpoint_evals.py`; raw `CHECKPOINT_EVALS_50000.json`.

## a. MoE routing

| route executed | CE | baseline CE | delta vs baseline |
|---|---|---|---|
| live prev_token_early | 2.8099 | 3.7598 | -0.950 |
| same-token | 3.7614 | 4.3065 | -0.545 |

Same-token minus live: +0.952 (SE 0.012); baseline 0.5467.

| group | layer | loop | top-1 agree | baseline | delta |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0.291 | 0.260 | +0.031 |
| 0 | 0 | 1 | 0.256 | 0.220 | +0.036 |
| 0 | 1 | 0 | 0.183 | 0.167 | +0.016 |
| 0 | 1 | 1 | 0.180 | 0.169 | +0.011 |
| 1 | 0 | 0 | 0.160 | 0.154 | +0.006 |
| 1 | 0 | 1 | 0.156 | 0.147 | +0.009 |
| 1 | 1 | 0 | 0.193 | 0.188 | +0.005 |
| 1 | 1 | 1 | 0.181 | 0.176 | +0.005 |
| 2 | 0 | 0 | 0.166 | 0.161 | +0.005 |
| 2 | 0 | 1 | 0.156 | 0.153 | +0.003 |
| 2 | 1 | 0 | 0.172 | 0.164 | +0.008 |
| 2 | 1 | 1 | 0.172 | 0.160 | +0.012 |
| 3 | 0 | 0 | 0.150 | 0.151 | -0.001 |
| 3 | 0 | 1 | 0.153 | 0.146 | +0.007 |
| 3 | 1 | 0 | 0.124 | 0.159 | -0.035 |
| 3 | 1 | 1 | 0.117 | 0.154 | -0.038 |
| 4 | 0 | 0 | 0.147 | 0.149 | -0.002 |
| 4 | 0 | 1 | 0.130 | 0.136 | -0.006 |
| 4 | 1 | 0 | 0.152 | 0.132 | +0.020 |
| 4 | 1 | 1 | 0.154 | 0.133 | +0.021 |

## b. Shared KV

| form | shared CE | full per-loop KV CE | full - shared (SE) | baseline gap | shift |
|---|---|---|---|---|---|
| teacher-forced | 2.8099 | 3.0581 | +0.248 (0.003) | 0.2022 | +0.046 |
| decode (prefix recompute, pos 0-63, 512 tok) | 3.2129 | 3.3674 | +0.155 | 0.1723 | -0.018 |

Decode max |logit diff| vs teacher-forced: 1.2e-05 (shared), 2.1e-05 (full).

## c. QAT

| forward | CE | baseline CE | delta vs baseline |
|---|---|---|---|
| fake-QAT (trained) | 2.8099 | 3.7598 | -0.950 |
| float | 2.8144 | 3.7224 | -0.908 |

Float minus QAT: +0.005 (SE 0.001); baseline -0.0374.

## d. Length (512-token windows, positions 0-255 vs 256-511, trained path)

| positions | CE (QAT) | baseline | delta | CE (float) |
|---|---|---|---|---|
| 0-255 | 2.8949 | 3.1817 | -0.287 | 2.9037 |
| 256-511 | 2.7248 | 4.3379 | -1.613 | 2.7251 |
| late - early | -0.170 (SE 0.022) | 1.1563 | -1.326 | |

Per 64-position bucket (QAT): 3.146, 2.853, 2.814, 2.767, 2.733, 2.755, 2.709, 2.702; baseline: 3.398, 3.138, 3.103, 3.088, 3.051, 3.403, 5.048, 5.850

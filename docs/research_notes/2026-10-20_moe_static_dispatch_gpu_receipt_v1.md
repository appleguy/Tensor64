# MoE static dispatch GPU receipt (2026-10-20)

## Outcome

The Lead waived the absolute sanity stop for within-stack comparisons after replaying the exact X3 legacy-eager argv in the actual queue environment: `english_facts_venv`, PyTorch 2.3.1+cu121, GPU 1, median 97.6k tok/s over steps 20–80. This is within noise of the task venv replay (97,457 tok/s, PyTorch 2.14.1). All nine remaining arms then completed with exit code 0. No performance recommendation is made here; compiled runs show nonzero logged training-trajectory differences.

The original W5E X3 real-run reference was 75,794 tok/s median over steps 100–950 (task X3 sanity was 97,457 tok/s, +28.6%); the X4 reference was 102,327 tok/s over steps 100–450. The Lead attributed this absolute gap to host state based on the 2.3.1 replay and waived that gate. **Absolute tok/s in this receipt are quiet-host reference numbers** under the GPU 1 idle gate (GPU utilization <5% for two minutes before each arm), and should not be read as predictions for a contended multi-lane run.

An earlier Lead diagnostic used `T:\z-scratch\t64q1-venv` PyTorch 2.6.0+cu124 (not the queue environment): about 92.8k tok/s, exit 0. It is retained only as the initial misidentified-venv replay. The authoritative replay is `english_facts_venv` PyTorch 2.3.1+cu121 at about 97.6k. CPU sampling was unavailable for both Lead replays and the original X3 sanity.

## Measurements

All nine arms: MEASURED-HOST-GPU, WRX80 RTX 4090 physical GPU 1, PyTorch 2.14.1 venv, trainer scratch copy from commit `2690c6316a9ba170915ef2b4dde0ab8223aba000`, with `docs/research_notes/2026-10-20_torch_compile_trainer_flag_v1.patch` applied only in scratch. Each row reports the arithmetic mean of logged `tok_s` at steps 20–80, ratio against the X3 legacy-eager sanity (97,457.3), and whole-host CPU utilization sampled by `typeperf "\Processor(_Total)\% Processor Time"` at 5 s intervals during that arm. CPU values include the training process; they are not a background-only measurement. Compiled diagnostic counts are log event counts (`Graph break in user code at` and `Recompiling function`), not unique code-site counts.

| Arm | Mean tok/s, steps 20–80 | Ratio vs X3 legacy eager | Host CPU avg | First step s | Peak GB | Graph-break events | Recompile events | Loss@100 | Grad norm@100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| X3 8x512 legacy eager sanity retry | 97,457 | 1.000x | unavailable | 2.82 | 10.63 | n/a | n/a | 5.6425 | 0.322 |
| X3 8x512 static eager | 93,557 | 0.960x | 29.2% (n=33) | 2.32 | 11.03 | n/a | n/a | 5.6493 | 0.505 |
| X3 8x512 legacy model compile | 62,572 | 0.642x | 30.6% (n=39) | 56.61 | 8.82 | 8 | 14 | 5.7213 | 0.512 |
| X3 8x512 static model compile | 118,744 | 1.218x | 28.7% (n=24) | 11.58 | 9.57 | 4 | 9 | 5.7298 | 0.337 |
| X3 8x512 legacy eager repeat | 95,214 | 0.977x | 32.8% (n=33) | 2.54 | 10.63 | n/a | n/a | 5.6425 | 0.322 |
| X3 8x512 static model compile + defer-stats | 55,926 | 0.574x | 17.4% (n=36) | 65.07 | 9.30 | 4 | 12 | 5.7380 | 0.437 |
| X4 32x512 legacy eager | 93,316 | 0.958x | 70.0% (n=36) | 2.66 | 11.97 | n/a | n/a | 5.7096 | 0.378 |
| X4 32x512 static eager | 91,568 | 0.940x | 81.1% (n=33) | 2.74 | 12.40 | n/a | n/a | 5.7096 | 0.378 |
| X4 32x512 legacy model compile | 74,003 | 0.759x | 98.3% (n=39) | 29.08 | 10.15 | 8 | 14 | 5.6863 | 0.324 |
| X4 32x512 static model compile | 97,696 | 1.002x | 98.4% (n=33) | 13.26 | 10.94 | 4 | 9 | 5.7081 | 0.585 |

Per-arm CPU sample CSVs are `T:\z-scratch\t64q1\moe_speed_20261020\logs\<arm>_cpu.csv`; samples: X3 static eager 33, X3 legacy model 39, X3 static model 24, X3 legacy eager repeat 33, X3 static model defer-stats 36, X4 legacy eager 36, X4 static eager 33, X4 legacy model 39, X4 static model 33. The isolated samples saw GPU 2 activity at some spot checks; GPU 2 (the 3090) was never used by this task. GPU 0 and GPU 2 stayed outside the run configuration.

## Step-100 routing/drop telemetry

| Arm | Expert drop fraction | Router balance | Router z | MoE entropy mean | MoE overflow mean |
|---|---:|---:|---:|---:|---:|
| X3 8x512 legacy eager sanity retry | 0.0000 | 1.0021 | 0.2167 | 0.9924 | 0.0000 |
| X3 8x512 static eager | 0.0000 | 1.0026 | 0.2214 | 0.9913 | 0.0000 |
| X3 8x512 legacy model compile | 0.0000 | 1.0026 | 0.2541 | 0.9858 | 0.0000 |
| X3 8x512 static model compile | 0.0023 | 1.0050 | 0.2168 | 0.9921 | 0.0023 |
| X3 8x512 legacy eager repeat | 0.0000 | 1.0021 | 0.2167 | 0.9924 | 0.0000 |
| X3 8x512 static model compile + defer-stats | 0.0164 | 1.0098 | 0.2354 | 0.9784 | 0.0164 |
| X4 32x512 legacy eager | 0.0779 | 1.0124 | 2.1037 | 0.9523 | 0.0779 |
| X4 32x512 static eager | 0.0779 | 1.0124 | 2.1037 | 0.9523 | 0.0779 |
| X4 32x512 legacy model compile | 0.0635 | 1.0071 | 1.3714 | 0.9553 | 0.0635 |
| X4 32x512 static model compile | 0.0823 | 1.0146 | 1.7825 | 0.9432 | 0.0823 |

## Per-logged-step parity

For each pair, vectors list absolute differences in logged `loss` and `grad_norm` at steps 10,20,…,100, in that order. Exact-match counts refer only to the rounded values stored in `progress.jsonl`, not tensor-level bitwise identity. Eager X4 matched at all logged values; compiled pairs did not. Static X3 eager began matching the legacy repeat through step 50, then the rounded trajectories diverged slightly. These are measurements, not a speed-only equivalence claim.

| Pair | Loss equal logged steps | Max abs loss Δ | Loss abs Δ at steps 10…100 | Grad equal logged steps | Max abs grad Δ | Grad abs Δ at steps 10…100 |
|---|---:|---:|---|---:|---:|---|
| X3 eager: repeat legacy vs static | 5/10 | 0.0145 | `0.0000,0.0000,0.0000,0.0000,0.0000,0.0019,0.0013,0.0098,0.0145,0.0068` | 5/10 | 0.697 | `0.000,0.000,0.000,0.000,0.000,0.036,0.055,0.430,0.697,0.183` |
| X3 compiled: legacy vs static | 0/10 | 0.0456 | `0.0001,0.0007,0.0091,0.0166,0.0257,0.0156,0.0456,0.0383,0.0071,0.0085` | 1/10 | 1.598 | `0.000,0.025,0.046,1.598,0.065,0.646,0.835,0.208,0.941,0.175` |
| X3 compiled: legacy vs static + defer-stats | 0/10 | 0.0666 | `0.0001,0.0004,0.0220,0.0391,0.0014,0.0324,0.0666,0.0534,0.0002,0.0167` | 1/10 | 1.532 | `0.000,0.247,0.286,1.532,0.636,0.999,0.655,0.862,0.537,0.075` |
| X4 eager: legacy vs static | 10/10 | 0.0000 | `0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000` | 10/10 | 0.000 | `0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000` |
| X4 compiled: legacy vs static | 1/10 | 0.0806 | `0.0000,0.0072,0.0178,0.0418,0.0204,0.0272,0.0225,0.0806,0.0512,0.0218` | 1/10 | 2.419 | `0.000,0.184,0.605,2.419,1.236,0.114,0.391,0.649,0.848,0.261` |

## Failed first attempt

First attempt: launcher put `command.json` inside the fresh `--save-dir`; trainer refused the nonempty unpinned directory with `FileExistsError` before training; no GPU step ran. Retry used a fresh empty save directory per arm and kept launcher/gate logs separate.

## Provenance and raw evidence

- Scratch root: `T:\z-scratch\t64q1\moe_speed_20261020`; per-arm argv/env JSON, train logs, and CPU CSVs are under `logs`; per-arm `progress.jsonl` files are under `runs/<arm>`.
- Sanity retry artifacts: `logs\x3_legacy_eager_sanity_retry.command.json`, `logs\x3_legacy_eager_sanity_retry.log`, and `runs\x3_legacy_eager_sanity_retry\progress.jsonl`.
- Lead replay evidence: `logs\x3_legacy_eager_t64q1venv_diag_t64lead.log` (2.6.0+cu124, initial wrong-venv replay) and `logs\x3_legacy_eager_qvenv231_diag_t64lead.log` (2.3.1+cu121, actual queue venv replay); both corresponding `.exit.txt` markers report success.
- Initial failed gate exit was 5. Remaining-arm gate exit: `gate_runner_remaining_exit.txt` reports 0. `T:\z-scratch\t64q1\lane1_release_t64lead.txt` was rewritten when the runner finished.
- No Tensor64 source code was changed. Receipt update is the only repository artifact in this task.

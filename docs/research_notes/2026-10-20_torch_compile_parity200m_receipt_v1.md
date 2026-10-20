# Receipt: 200M-token eager vs whole-model `torch.compile` parity (2026-10-20)

Task: [torch compile parity test brief](2026-10-20_task_torch_compile_parity200m_v1.md). Lane M. WRX80 native Windows, one RTX 4090 (GPU 0), scratch-only runs. No queue job was changed or run directory/checkpoint/tokenizer modified; all new run outputs stayed under `T:\z-scratch\t64q1\torch_upgrade_20261020\runs\`.

## Verdict

**Whole-model compile was 1.59x faster at 200M tokens (276,094 vs 173,666 tok/s), but strict parity is FAIL: fixed-set validation NLL differences pass, while the 10-point train-loss curve reaches a 0.0588 nats/token gap, above the 0.05 limit.** The largest adoption risk is that early training trajectories exceed the preregistered tolerance even though final validation scores are close.

## Environment, recipe, and provenance

- Existing isolated environment: `T:\z-scratch\t64q1\torch_upgrade_20261020\venv`, Python 3.12.9, torch 2.14.1+cu126, CUDA 12.6, triton-windows 3.8.0.post29; driver 617.14. The prior upgrade receipt [a523948](2026-10-20_torch_upgrade_compile_receipt_v1.md) records the full `pip freeze`, MSVC 14.44.35207 setup, and toy compile check. This run reused that venv and the existing Inductor/Triton cache.
- Recipe: W5P X0 dense control, seed 1996, 1,526 steps × 131,072 tokens = **200,015,872 tokens**; batch 64 × grad-accum 8 × sequence 256, LR 1e-3, warmup 76, WSD cooldown 0.1, QAT start 0.85, 4-bit QAT, same X0 architecture, mix, frozen tokenizer, corpora, exclusions, and exposure caps as the 2026-10-13 W5P control run. Fresh initialization for each arm; no resume.
- GPU 0 only (`CUDA_DEVICE_ORDER=PCI_BUS_ID`), BelowNormal priority, OMP/MKL ≤8 threads, >200 GB free RAM at preflight. The reused gate runner was restricted to GPU 0 and required GPU utilization <5% for 2 minutes plus no queue job on that lane before each run. It watched for queue reassignment and returned rc=0 for the eager and compiled arms; no abort occurred.
- Scratch trainer copy SHA-256 (WRX80 `zhash`): `7b882df1705dce1d7d88050783adb7ecd0219b93c1aaf1ee57cdeb5c2eb7cb49`. Job list SHA-256: `17d2ff2be52ba5b9cc5292af0ca7f6a2814df71fa108419c8e4c6991a46cfbd0`.
- Mac repository source HEAD used for this receipt: `6343f1fb84332a961a714c141c203e18b73c4c5f`; compile trainer flag/100-step receipt: `a523948`.

## 200M throughput and runtime

Steady rate is derived from elapsed timestamps in `progress.jsonl` across steps 250–1,200 (950 steps; excludes initial compile/warm-up). Peak memory is from the trainer telemetry.

| Arm | Steady tok/s | First-step seconds | Peak GPU memory | Recompile / graph-break markers |
|---|---:|---:|---:|---:|
| Eager, seed 1996 | 173,666 | 1.48 | 8.81 GB | 0 / 0 |
| `--compile model`, seed 1996 | 276,094 | 6.10 | 7.64 GB | 5 / 5 |

Speed ratio: **1.5897×**. The compiled run used the existing warm Inductor cache. The 5 graph-break markers were all Engram telemetry `Tensor.tolist()` breaks; Dynamo also logged recompiles for the Engram stats guard, loop KV tuple/`None` variants, and the QAT transition. No MoE dynamic routing was exercised.

## Fixed-set validation at 200M

Scored each `final.pt` with `val_rescore_v1_cfgtol.py --val-seed 1996 --val-seqs 1024` (fixed validation set). Deltas are compiled minus eager.

| Metric | Eager | Compile | Delta | Limit | Result |
|---|---:|---:|---:|---:|---|
| General NLL | 3.4326 | 3.4331 | +0.0005 | 0.0057 | Pass |
| SimpleWiki NLL | 3.1992 | 3.1986 | −0.0006 | 0.02 | Pass |
| Facts NLL | 0.7515 | 0.7511 | −0.0004 | 0.02 | Pass |

The general delta is **0.36×** the preregistered 0.0014 old-stack seed-pair spread (3.4332 vs 3.4318). All fixed-set final-NLL checks pass.

## Ten evenly spaced training-loss checkpoints

Aligned at the listed exact steps in both progress logs. Delta is compile minus eager.

| Step | Eager loss | Compile loss | Delta |
|---:|---:|---:|---:|
| 150 | 4.6670 | 4.7258 | +0.0588 |
| 300 | 3.7579 | 3.7895 | +0.0316 |
| 450 | 3.6392 | 3.6389 | −0.0003 |
| 600 | 3.0430 | 3.0496 | +0.0066 |
| 750 | 3.1436 | 3.1502 | +0.0066 |
| 900 | 3.1425 | 3.1386 | −0.0039 |
| 1,050 | 3.1498 | 3.1465 | −0.0033 |
| 1,200 | 3.0990 | 3.0955 | −0.0035 |
| 1,350 | 3.1019 | 3.0974 | −0.0045 |
| 1,500 | 3.1837 | 3.1760 | −0.0077 |

Maximum absolute gap: **0.0588 nats/token at step 150** (limit 0.05). This makes the preregistered parity result **FAIL**, despite close fixed-set final NLL.

## Deferred Engram stats follow-up (100 steps)

Ran after both 200M arms, using `--compile model --defer-stats`, seed 1996, and the prior 100-step receipt's logging cadence (`--log-every 10`). Compared elapsed-time throughput across steps 20–80 against the prior plain-compile 100-step run in the same scratch environment.

| Arm | Steps 20–80 tok/s | First-step seconds | Graph-break markers | Recompile markers |
|---|---:|---:|---:|---:|
| Plain `--compile model` (prior 100-step run) | 262,144 | 31.9 | 5 | 5 |
| Compile + `--defer-stats` (this run) | 280,869 | 48.88 | 5 | 8 |

The deferred-stats flag composes and improves measured steps 20–80 throughput by **7.1%**, but it does **not** eliminate the Engram `tolist()` graph breaks at this logging cadence. The scratch trainer sets `collect_stats` only on the final accumulation microbatch when `(step + 1) % log_every == 0`, so telemetry host syncs remain periodically. Graph-break markers stayed at five and recompilation markers rose to eight as the stats guard toggled. The 100-step run ended at loss 5.7467, peak 7.34 GB; this short follow-up is a throughput/graph-break probe, not the parity verdict.

## Commands and retained run evidence

- Main run gate: `T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe T:\z-scratch\t64q1\torch_upgrade_20261020\gate_runner.py T:\z-scratch\t64q1\torch_upgrade_20261020\jobs_200m.json`
- `run_one.cmd` executed the W5P X0 argv at 1,526 steps for `parity200m_eager1996` and with `--compile model` plus `TORCH_LOGS=graph_breaks,recompiles` for `parity200m_model1996`.
- Rescore command per run: `T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe T:\z-scratch\t64q1\rescore\val_rescore_v1_cfgtol.py --run-dir <scratch-run-dir> --val-seed 1996 --val-seqs 1024 --out <scratch-run-dir>\val_rescore_v1.json`.
- Follow-up gate: `...\gate_runner.py ...\jobs_followup.json`; third command: `...\run_100_deferstats.cmd 0`.
- Full raw logs, progress curves, checkpoints, rescore JSON, and commands remain on WRX80 under `T:\z-scratch\t64q1\torch_upgrade_20261020\` (including `logs\parity200m_{eager1996,model1996}.log`, `logs\parity200m_compile_deferstats_100.log`, both run dirs, and `runs\{...}\val_rescore_v1.json`).
- Both 200M checkpoints were hashed with WRX80 `zhash`: eager `343e1d6c07afe7c6cd04af3834009ca6876597b1d6610df3f97a2ff993ac8c97`; compile `fca90ab681f952e53e00a6e33ede71e0e5334b874543c44c2418ff630c7dfd35`.
- The receipt-only commit hash is recorded in the task result JSON.

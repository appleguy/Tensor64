# L7b paired 200M MoE dispatch/compile receipt (partial; stopped on disk floor)

**State:** stopped after three of four training arms because `T:` fell below the task's 25 GiB minimum. The fourth arm (`static_s1997`) was not started. No adoption verdict: this run is incomplete and the Lead owns the verdict. WRX80 RTX 4090 GPU 1 only; MEASURED-HOST-GPU, torch `2.14.1+cu126`; trainer source snapshot commit `e400edf023163f83be35b1eec2fce8c109cb12e6`. Absolute throughput depends on host load and is not an N64 performance projection.

The first runner launch failed before the trainer started because `cmd /c` quoted the launcher incorrectly; no run directory was created. The wrapper invocation was corrected and the first arm then completed. Run directories were fresh and empty; launcher/gate/CPU logs were kept separately under `logs/`.

## Recipe and execution

All three completed runs used the W5E X3 8x512 metadata: batch 64, accumulation 8, sequence 256, 1,526 optimizer steps (200,015,872 tokens), WSD, QAT int4 at 85%, mix `general=.78,simplewiki=.06,facts=.16`; one flag varied between legacy/static MoE dispatch. All used `--compile model`, `--log-every 10`, `--val-every 100`, `--ckpt-every 1526`, no `--defer-stats` and no `--device-telemetry`. GPU gate required two minutes at <5% utilization and no non-UI compute process before each arm. The 2.5-hour slot began at 17:13:24 PDT; release marker was written at stop.

Commands were produced by `logs/<arm>.command.json`; each contains the full argv and environment. Common trainer command:

```text
T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe -u T:\z-scratch\t64q1\moe_l7b_20261020\experiments\t64_quality\train_t64cs.py [W5E X3 argv from command JSON] --save-dir T:\z-scratch\t64q1\moe_l7b_20261020\runs\<arm> --seed <1996|1997> --log-every 10 --val-every 100 --ckpt-every 1526 --compile model --moe-dispatch <legacy|static>
```

Each successful fixed-val command used the task's `val_rescore_v1.py --run-dir <run> --val-seed 1996 --val-seqs 1024 --out <run>\val_rescore_v1.json`, with `CUDA_VISIBLE_DEVICES=1`, OMP/MKL 8. The trainer does not emit `receipt.json`, which the rescorer requires for checkpoint integrity. Scratch-only sidecars were created with the `zhash` SHA-256 of `final.pt`; the first arm's sidecar had an empty `final_val` because fixed-set mode consumes only the hash, while later sidecars also contained the trainer's final logged validation fields. The rescorer copy normalized argparse's string `"None"` for optional `locked_eval_recipe` and `training_order_file` paths to `None`; trainer/model source was not changed. This allowed the prescribed fixed-set evaluation to complete for the first two arms.

## Results

Rates below are marginal rates computed from the logged cumulative `tok_s`: `T_k=k*131072/tok_s_k`; each 100-step window is `100*131072/(T_k-T_(k-100))`, with the first 100-step rate equal to `tok_s_100`. Median covers windows ending at steps 100 through 1500. Values are tokens/s.

| Arm | Seed | Median marginal tok/s | Paired ratio | Peak GB | First step s | graph-break marker lines / recompile marker lines | final train loss (step 1520) | fixed-val general / simplewiki / facts | final router balance / z / drop | CPU avg |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| legacy + compile | 1996 | 113,499 | — | 8.82 | 63.36 | 518 / 83 | 2.9956 | 3.4756 / 3.2445 / 0.7601 | 1.0043 / 0.0165 / 0.0090 | 42.26% |
| static + compile | 1996 | 190,992 | 1.683x vs legacy 1996 | 9.57 | 17.91 | 246 / 67 | 2.9840 | 3.4727 / 3.2423 / 0.7608 | 1.0038 / 0.0164 / 0.0178 | 42.40% |
| legacy + compile | 1997 | 135,230 | — | 9.36 | 15.77 | 518 / 83 | 2.9203 | not rescored | 1.0061 / 0.0170 / 0.0679 | 40.58% |
| static + compile | 1997 | — | — | — | — | — | — | not run | — | — |

The last available training telemetry is step 1520; step 1526 contains final validation/checkpoint metadata but no router fields. No non-finite values were found in any completed-arm training log/progress data. Marker counts above are occurrences of `__graph_breaks` and `__recompiles` in each raw trainer log, respectively.

### Marginal tok/s by 100-step window

| End step | legacy 1996 | static 1996 | legacy 1997 |
|---:|---:|---:|---:|
| 100 | 73,970 | 140,433 | 119,074 |
| 200 | 113,499 | 179,466 | 135,230 |
| 300 | 114,838 | 184,862 | 135,997 |
| 400 | 114,509 | 188,861 | 139,875 |
| 500 | 124,708 | 190,992 | 138,330 |
| 600 | 104,261 | 191,604 | 144,747 |
| 700 | 111,348 | 190,778 | 141,000 |
| 800 | 112,376 | 192,111 | 135,417 |
| 900 | 113,908 | 191,496 | 137,494 |
| 1000 | 114,598 | 192,883 | 135,201 |
| 1100 | 114,911 | 191,891 | 134,416 |
| 1200 | 121,408 | 193,485 | 134,924 |
| 1300 | 87,094 | 165,375 | 132,012 |
| 1400 | 109,922 | 196,492 | 132,487 |
| 1500 | 111,334 | 190,633 | 133,682 |

The dip in the legacy-1996 and static-1996 windows ending at 1300 occurred while other host GPUs were active; this is retained as measured host-load variation, not filtered out.

### Train-loss / val-step curve

Each sequence is the training loss logged at optimizer steps 100, 200, ..., 1500.

- legacy 1996: `5.6435, 4.5452, 3.8187, 3.4825, 3.3530, 3.0701, 3.2975, 3.0768, 3.1678, 3.3139, 2.9075, 3.1288, 3.1869, 2.9057, 3.2232`
- static 1996: `5.6398, 4.5273, 3.8039, 3.4748, 3.3627, 3.0711, 3.2964, 3.0749, 3.1691, 3.3181, 2.9129, 3.1238, 3.1899, 2.8996, 3.2241`
- legacy 1997: `5.5699, 4.3661, 3.5707, 3.4104, 3.6832, 3.3659, 3.3483, 2.9983, 3.0589, 3.1185, 3.1287, 3.3294, 3.4365, 3.2229, 2.8141`
- static 1997: not run.

### Per-arm host-load notes

`typeperf '\Processor(_Total)\% Processor Time'` averages: legacy 1996 42.26% (379 samples), static 1996 42.40% (223 samples), legacy 1997 40.58% (301 samples). Periodic read-only `nvidia-smi` snapshots showed GPU 0 and/or GPU 2 activity during each arm: legacy 1996 later snapshots GPU0 82–86%, GPU2 7–63%; static 1996 GPU0 83–87%, GPU2 11–27%; legacy 1997 GPU0 90–93% early/late and GPU2 30% at an early sample, both idle in other samples. These GPUs were not used by this task. Measurements are host-load-sensitive, and the early/late windows reflect observed co-tenant activity.

## Pre-registered adopt rule: status

1. **Speed:** first pair only: median static/legacy ratio 1.683 (190,992/113,499), above 1.05. Overall four-arm rule cannot be evaluated; static seed 1997 was not run.
2. **Fixed-set general-NLL parity:** seed 1996 absolute delta is `|3.4727-3.4756|=0.0029`, within 0.0057. The legacy-1997 fixed-set score is missing and static-1997 was not run, so the two-seed condition and its legacy-seed gap threshold cannot be evaluated.
3. **Non-finite values:** zero found in the three completed arms; four-arm condition incomplete.
4. **Final expert-drop parity:** seed 1996 absolute delta at step 1520 is `|0.0178-0.0090|=0.0088`, within 0.02. Seed 1997 pair is incomplete.

**Overall decision:** inconclusive/incomplete; do not treat as adoption evidence. Lead to record the verdict after resolving storage capacity and completing the missing work if reauthorized.

## Stop, raw evidence, and release

After legacy seed 1997 completed, the fixed-val runner observed `T:` free space below 25 GiB and terminated the rescore as required by the task stop rule. Measured free space was 23.99 GiB. No further arm was started; no files were deleted. `T:\z-scratch\t64q1\moe_l7b_release_t64lead.txt` records the stop. The 2.5-hour slot clock began at 17:10:53 PDT (first gate opening); this stop occurred before its deadline. The Lead should address the storage floor before any continuation.

Raw task files remain on WRX80 under `T:\z-scratch\t64q1\moe_l7b_20261020\`: `runs\{legacy_s1996,static_s1996,legacy_s1997}\`, `logs\{legacy_s1996,static_s1996,legacy_s1997}*`, task command JSONs, gate snapshots, and CPU samples. Fixed-val JSONs exist for the first two arms. The legacy-1997 rescore was interrupted before output. The GPU slot was released; no queue, pause, lane, GPU0, or GPU2 controls were touched.

# L2 telemetry-sync and L19 thread/CPU GPU receipt

**Run date:** 2026-10-20 (PDT)  
**Raw run data:** `T:\z-scratch\t64q1\l2_l19_20261020\`  
**Released GPU:** RTX 4090 GPU 1; `T:\z-scratch\t64q1\l2_release_t64lead.txt` records completion after A5d. GPU 0 and the 3090 were not used for this work.

## Provenance and recipe

- Staged Windows checkout: `974c4c29b4c07cf0ae336f44adaad12a00a6cb02`; it contains the accepted CPU commits `06a12a9` and `1bc322c` and the compile timing/graph controls. At staging, `HEAD = origin/main = 974c4c29`; `git diff --stat origin/main...HEAD` was empty. The canonical Mac main was later at `4399c779153a9304b6bfe7ca78fa758e99d0e93d` while this receipt was prepared.
- Torch `2.14.1+cu126`, triton-windows; same L255 recipe and seed 1996/data order for all arms. `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=1`; compiled model path in every arm. OMP/MKL were 4 unless the arm says 2 or 1.
- `--compile-fullgraph` and `--compile-dynamic {auto,off}` were added default-off/behavior-preserving in `aad8489`; timing backend wrapper in `498dbaf`; elapsed time captured before final validation in `be8e698`. Rates use float-resolution `progress.jsonl.elapsed_s`, enabled by `--step-timing`; it reads the host clock and adds no CUDA event or host synchronization. The option remains default-off.
- Re-ran the fixed-seed three-step CPU parity check for the compile flag: outputs matched HEAD bitwise. The accepted CPU audit commits were `06a12a9` (compile flag) and `1bc322c` (deferred Engram telemetry reads). The scratch checkout diff against its staged `origin/main` was empty.
- The preregistration is ledger commit `ae5136a`, entry “PRE-REGISTRATION, L2 TELEMETRY-SYNC REMOVAL + L19 THREAD/CPU MEASUREMENT.”

Steady rate is `(tokens_seen at last record - tokens_seen at step 20) / (elapsed_s at last - elapsed_s at step 20)`. Peak memory is the max 10-second `nvidia-smi` sample (MiB converted to GiB). Break/recompile counts are event counts from the retained `TORCH_LOGS=graph_breaks,recompiles` logs, not unique source sites. Non-finite count is zero across progress losses/grad norms and no NaN/Inf value was found in the run logs.

## Per-arm results

The preregistered 300-step T2/T1/A3/A5 runs did not all provide the required 120-second step-20-to-last window. They are retained below; the `d` runs are longer duration-qualified repeats. `A2cpu` is an additional same-config, 320-step A2 repeat used to obtain the CPU sample after the first A2 run’s cold compilation. CPU numbers for T2/T1 therefore come from `T2d`/`T1d`; the original helper attempts exited after the trainer process ended before sampling and their `.err` files are retained.

| Arm/run | Flags; OMP/MKL; steps | Window s | Steady tok/s | Peak GiB | First step s | Backend compile s | Breaks / recompiles | Loss @100 / @300 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A0a | baseline; 4; 300 | 136.2 | 269,390.4 | 8.18 | 5.47 | 1.968 | 2 / 5 | 5.7287 / 4.0027 |
| A1 | `--defer-stats`; 4; 300 | 133.6 | 274,649.8 | 7.81 | 56.40 | 38.369 | 2 / 8 | 5.7289 / 3.9997 |
| A2 | `--device-telemetry`; 4; 300 | 216.0 | 169,919.3 | 7.69 | 33.03 | 133.042 | 0 / 3 | 5.7349 / 4.0268 |
| A0b | baseline; 4; 300 | 135.5 | 270,823.4 | 8.18 | 6.51 | 2.338 | 2 / 5 | 5.7206 / 3.9984 |
| T2 (short) | device telemetry; 2; 300 | 114.2 | 321,315.0 | 7.69 | 5.34 | 3.005 | 0 / 3 | 5.7091 / 3.9741 |
| T2d | device telemetry; 2; 320 | 127.2 | 309,084.6 | 7.69 | 4.04 | 2.371 | 0 / 3 | 5.7525 / 4.0075 |
| T1 (short) | device telemetry; 1; 300 | 114.5 | 320,612.0 | 7.69 | 5.58 | 3.170 | 0 / 3 | 5.7422 / 4.0073 |
| T1d | device telemetry; 1; 320 | 125.8 | 312,487.7 | 7.69 | 5.99 | 3.259 | 0 / 3 | 5.7282 / 3.9855 |
| A2cpu | device telemetry; 4; 320 | 127.2 | 309,075.1 | 7.69 | 5.16 | 3.024 | 0 / 3 | 5.7041 / 3.9564 |
| A3 (short) | device telemetry + `--compile-fullgraph`; 4; 300 | 116.1 | 316,201.3 | 7.69 | 6.17 | 3.323 | 0 / 3 | 5.7291 / 3.9872 |
| A3d | device telemetry + `--compile-fullgraph`; 4; 340 | 135.4 | 309,851.2 | 7.69 | 5.78 | 3.644 | 0 / 3 | 5.7025 / 3.9864 |
| A4 | device telemetry; batch 128 × accum 4; 4; 300 | 206.3 | 177,922.1 | 13.36 | 48.58 | 121.659 | 0 / 3 | 5.5024 / 3.9327 |
| A5 (short) | device telemetry + `--compile-dynamic off`; 4; 300 | 114.8 | 319,667.0 | 7.69 | 5.85 | 4.057 | 0 / 3 | 5.7204 / 3.9774 |
| A5d | device telemetry + `--compile-dynamic off`; 4; 340 | 134.5 | 311,869.0 | 7.69 | 6.63 | 4.216 | 0 / 3 | 5.7311 / 3.9916 |

A3 fullgraph completed; no graph-break failure occurred. A2’s cold compile produced `compile_backend_seconds=133.042` and a much slower measured step-20-to-300 rate than its later CPU-sampled repeat (`A2cpu`, 309,075.1 tok/s, backend compile 3.024 s). Tier-2 comparisons below show the preregistered direct arithmetic against A2 and, as context, the cached A2cpu repeat; these are not conflated.

## CPU and host load

Host CPU and other-GPU utilization are averages from the step-20 monitoring window. Qwen and external Python job names are from the per-run start snapshot. The snapshot does not encode job ownership; “screen/eval” below means the listed G1/G2/G3/G4 process names, not an independently verified owner attribution. Qwen status refers to the named llama server being present at Idle priority.

| Run | CPU s / 1M tokens | Threads start→end | Host CPU % / GPU 0 % | Qwen Idle | Data/screen/eval activity visible in snapshot |
|---|---:|---:|---:|---|---|
| A0a | 3.615 | 27→22 | 96.2 / 0.0 | No | No external Python script identified |
| A1 | — | — | 94.0 / 84.2 | Yes | G1, G2, G3b, G4a screen/eval; GPU logger/manager |
| A2 | — | — | 97.9 / 33.9 | Yes | G1, G2, G3b, G4a screen/eval; GPU logger/manager |
| A0b | — | — | 99.5 / 25.2 | Yes | G1, G2, G3b, G4a screen/eval; GPU logger/manager |
| T2 (short) | unavailable: trainer exited before helper sample | — | 99.6 / 47.7 | Yes | G1, G2, G3b, G4a; normalizer; GPU logger/manager |
| T2d | 3.187 | 24→18 | 67.6 / 52.3 | Yes | G2 locked eval, 3090 sweep, GGUF fetch; GPU logger/manager |
| T1 (short) | unavailable: trainer exited before helper sample | — | 99.4 / 49.9 | Yes | G1, G2, G3b, G4a; normalizer; GPU logger/manager |
| T1d | 3.101 | 21→16 | 57.4 / 36.3 | Yes | G2 locked eval, 3090 sweep, GGUF fetch; GPU logger/manager |
| A2cpu | 3.209 | 27→22 | 79.0 / 44.3 | Yes | G1, G2, G3b, G4a screen/eval; GPU logger/manager |
| A3 (short) | — | — | 76.4 / 42.3 | Yes | G2 locked eval, pod-slice runner, 3090 sweep; GPU logger/manager |
| A3d | — | — | 49.5 / 77.7 | No | G2 locked eval, pod-slice runner, OpenAI servers/clients; GPU logger/manager |
| A4 | — | — | 55.6 / 64.1 | Yes | G2 locked eval, pod-slice runner; GPU logger/manager |
| A5 (short) | — | — | 51.0 / 7.7 | No | G2 locked eval, pod-slice runner, OpenAI servers/clients; GPU logger/manager |
| A5d | — | — | 46.1 / 10.4 | No | G2 locked eval, pod-slice runner, OpenAI servers/clients; GPU logger/manager |

CPU helpers sampled A0a, A2cpu, T2d and T1d for 120 seconds. Initial T2/T1 helper errors were `Get-Process: Cannot find a process with PID ...` because those 300-step runs ended before the helper got its first sample; the duration-qualified repeats produced the reported measurements. No process priority, affinity, host thread cap, queue, or host setting was changed. The only varied thread caps were OMP/MKL environment variables in the experiment’s own run process.

## Preregistered arithmetic (numbers only; no verdict)

- Baseline mean: `(269,390.3679 + 270,823.3792) / 2 = 270,106.8735 tok/s`.
- Observed baseline drift: `|A0a − A0b| / mean = 0.5305%`; therefore `f = max(1.5%, 0.5305%) = 1.5%`.
- A1 vs baseline mean: `274,649.777 / 270,106.874 − 1 = +1.6819%`; step-100 loss difference from A0a is `+0.0002`.
- A2 vs baseline mean: `169,919.264 / 270,106.874 − 1 = −37.0921%`; step-100 loss difference from A0a is `+0.0062`. A2cpu repeat vs baseline mean is `+14.4271%`; it is reported separately because its backend compile time was 3.024 s versus 133.042 s on the first A2 run.
- Direct tier-2 arithmetic against preregistered A2: A3d `+82.3524%`, A4 `+4.7101%`, A5d `+83.5403%`. Against A2cpu’s cached repeat instead: A3d `+0.2508%`, A4 `−42.4342%`, A5d `+0.9039%`. Step-100 loss deltas from A0a were −0.0262 (A3d), −0.2263 (A4), and +0.0024 (A5d); parity tolerance in the registration is 0.044.
- Against the preregistered A2 primary rate, the L19 99% rate floor is `168,220 tok/s`; T2d and T1d are `181.93%` and `183.92%` of that rate. CPU cost is available from the same-config A2cpu repeat: relative to its `3.2089 CPU-s/Mtok`, T2d is `3.1867` (reduction `0.6899%`) and T1d is `3.1011` (reduction `3.3586%`). The registration’s CPU-reduction comparison point is 20%. Against A2cpu’s repeat rate of 309,075 tok/s, T2d/T1d are `100.0032%`/`101.1041%`; this is supplemental repeat arithmetic, not a replacement of the registered A2 primary rate.

## Evidence paths and caveats

Raw `progress.jsonl`, full trainer/Torch logs, host samples, CPU helper JSON/errors, process snapshots, and the derived `analysis\metrics.json` remain at `T:\z-scratch\t64q1\l2_l19_20261020\`. GPU-memory values are sampled every 10 seconds and may miss a shorter transient peak. Host CPU was heavily loaded (46–100% across windows), and GPU 0 had unrelated activity in most windows; absolute rates are therefore recorded with host load rather than labeled quiet-host measurements. The A0a baseline rate was within the registered 264–276k tok/s range. All arms completed without non-finite loss/grad-norm values; the runner saw no unrelated GPU 1 compute process during any arm.

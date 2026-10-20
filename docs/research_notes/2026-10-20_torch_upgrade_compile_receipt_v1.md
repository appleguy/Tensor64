# Receipt: torch 2.14 + torch.compile on the L255-recipe looped step (2026-10-20, WRX80 GPU 0)

Task: `2026-10-20_task_torch_upgrade_compile_test_v1.md`. No spend, no cloud. Nothing outside `T:\z-scratch\t64q1\torch_upgrade_20261020\`.

## Verdict
**`--compile model` (whole model): 1.55x steady tok/s (264,294 vs 170,142 eager, same new venv, same code/argv), parity PASS** (all differences from eager are far below the eager seed-to-seed noise). Versus the old-stack profile baseline (torch 2.3.1, 174,763): 1.51x. A local compile lever exists, so a paid cloud trial adds less than the cloud plan assumed. Block-only compile gives 1.14x (below 1.3x).

## 1. Venv
- Path `T:\z-scratch\t64q1\torch_upgrade_20261020\venv`; Python 3.12.9 (system `Python312`); torch **2.14.1+cu126** (CUDA 12.6, official `download.pytorch.org/whl/cu126`; driver 617.14 / CUDA 13.4 UMD); **triton-windows 3.8.0.post29** (PyPI). Newest stable torch on the cu126 index; cu128 stopped at 2.11.
- `pip freeze`: certifi 2026.10.19, charset-normalizer 3.5.2, colorama 0.4.6, filelock 3.32.3, fsspec 2026.7.0, huggingface_hub 0.36.2, idna 3.20, Jinja2 3.1.6, MarkupSafe 3.0.3, mpmath 1.3.0, networkx 3.6.1, numpy 1.26.4, packaging 26.3, PyYAML 6.0.3, regex 2026.9.29, requests 2.34.2, sentencepiece 0.2.2, setuptools 78.1.0, sympy 1.14.0, tokenizers 0.20.3, torch 2.14.1+cu126, tqdm 4.70.1, triton-windows 3.8.0.post29, typing_extensions 4.16.0, urllib3 2.8.0 (also `pip_freeze.txt` there).
- C compiler: Triton builds its launcher stubs with MSVC `cl.exe` from the existing VS 2022 BuildTools (14.44.35207). `run_one.cmd`/`toy.cmd` call `...\BuildTools\VC\Auxiliary\Build\vcvars64.bat` inside the process only (no PATH/system change, no admin). Inductor/Triton caches redirected to `...\cache\` via `TORCHINDUCTOR_CACHE_DIR`/`TRITON_CACHE_DIR`.
- Toy: `torch.compile(f)(x)` on GPU 0 compiled and ran in 6.3 s (`logs\toy.log`; maxdiff 0.5 vs eager is bf16 rounding on large-magnitude sums, not checked further).

## 2. Throughput (steps 20-80 steady, same definition as the profile receipt; 100-step runs, fresh init, argv identical to the profile `run_base.cmd`, batch 64 x accum 8, seq 256)
| run | steady tok/s | vs eager (new venv) | peak GB | first-step s | recompiles |
|---|---|---|---|---|---|
| eager (seed 1996) | 170,142 | 1.00 | 8.81 | 1.5 | - |
| eager (seed 1997) | 170,229 | 1.00 | 8.81 | 1.5 | - |
| `--compile block` (core block per layer step, seed 1996) | 194,139 | **1.14** | 7.30 | 21.0 | 7 |
| `--compile model` (whole model, seed 1996) | **264,294** | **1.55** | 7.12 | 31.9 | 5 (+ graph breaks) |
Eager in the new venv is 2.7% slower than the old-stack baseline (170.1k vs 174.8k); the old venv also had `Dynamo not supported`, so no compile there. Warm-up: first step 21 s (block) / 32 s (model); the QAT switch at step 85 (Python bool `qat` guard) triggers further recompiles of attention/SwiGLU/engram, within the same 100-step run (total run wall 2m31s for model including startup, data and eval). Max-autotune / CUDA graphs not run: the plain result is already above 1.3x, which was the condition for trying them.
Recompiles/graph breaks (`TORCH_LOGS=graph_breaks,recompiles`, raw in `logs\*.log`): (a) `qat == False` guard on attention, SwiGLU and engram_v2 forward at step 85 (expected, once per function); (b) `kv is None` / tuple-type guard on `attention` for loop 0 vs loops 1-3 (kv_share_loops), 2 recompiles; (c) graph break in the Engram v2 path: `tolist()` on a non-integer tensor (`engram_v2.py` lines 161/174, the host-sync telemetry), and "graph break in a for/while loop -> skip frame, fall back to eager" for the outer function that contains it, so the Engram/telemetry code runs eager while the rest is compiled. Dynamic-shape MoE routing not exercised: this recipe has `use_moe=false`. No dynamic-shape recompiles seen. Note the L255 recipe has the Engram v2 module active (stats like `engram_gate_mean` are logged), so the block mode keeps it eager after layer step 0.
Not measured: GPU-time per kernel after compile (no profiler run), `--defer-stats` combined with compile (would remove the tolist breaks; likely further gain), first-class numbers for MoE arms.

## 3. Parity gate (fresh init, 100 steps, QAT at step 85, WSD unchanged; same argv and data order)
| run | loss@100 | val general | val simplewiki | val facts |
|---|---|---|---|---|
| eager 1996 | 5.7457 | 6.0059 | 5.7636 | 4.0735 |
| eager 1997 | 5.7016 | 5.9044 | 5.7551 | 4.1603 |
| **noise = abs(1996 - 1997)** | **0.0441** | **0.1015** | **0.0085** | **0.0868** |
| compile model 1996 | 5.7443 | 6.0031 | 5.7649 | 4.0814 |
| abs diff vs eager 1996 | 0.0014 | 0.0028 | 0.0013 | 0.0079 |
| compile block 1996 | 5.7507 | 6.0139 | 5.7760 | 4.0900 |
| abs diff vs eager 1996 | 0.0050 | 0.0080 | 0.0124 | 0.0165 |
Model compile: every difference is below the noise on all four metrics: **PASS**. Block compile: general/facts/loss below noise but simplewiki (0.0124 vs noise 0.0085) is slightly above, so a strict reading is FAIL for block (irrelevant: it is under 1.3x). Not bitwise: step-1 loss is 7.6861 eager vs 7.6862 (block) / 7.6861 (model); trajectories diverge by float ordering, e.g. grad_norm at step 50: 3.02 eager vs 1.29 compiled model (grad norm is spiky between seeds too: 1997 gives 5.95). A 100-step test is a weak parity test; a longer parity run (and a check of val on the 50M-token control) is still needed before trusting this for a production arm.

## 4. Verdict line
**1.55x (whole-model torch.compile, torch 2.14.1 + triton-windows 3.8), parity PASS (within eager seed noise on 100 steps); the cloud trial has a weaker case: a local compile lever exists.**

## Files, commands, risks
- Patch (scratch copy only; the Mac repo's `train_t64cs.py` untouched): `docs/research_notes/2026-10-20_torch_compile_trainer_flag_v1.patch` (`--compile {off,block,model}`, `--compile-mode`, `first_step_seconds` print, `T64CSHybrid.enable_compile_block`). Default off.
- Run files on WRX80: `run_one.cmd`, `gate_runner.py` (waits for util < 5% for 2 min and no queue job on the lane, kills the run if the queue starts a job on it), `jobs.json`, `jobs2.json`, `logs\{eager1996,eager1997,block1996,model1996,toy}.log`; `logs\block1996_noeffect.log` and `model1996_bug.log` are the first attempts (bugs: block path skipped because engram present; `fwd_model or model` truthiness) kept for provenance.
- All runs on GPU 0 after the gate opened (07:49 to 08:12 PDT), BelowNormal, one process; the queue's lane 0 was idle at each gate and no abort fired.
- Risks: `torch.compile` changes numerics at float level (not bitwise, breaks the repo's "eager bitwise" property); Windows compile needs `vcvars64` in the process env; first-step compile 20-30 s per process plus QAT-step recompiles; the Engram telemetry `tolist()` breaks should be deferred/removed before relying on it; torch 2.14.1 is a different wheel family from the queue venv, so adoption needs a separate decision and a longer parity check.

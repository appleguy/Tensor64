# Receipt: Engram telemetry sync removal and trainer CPU audit

Task: `2026-10-20_task_telemetry_sync_and_cpu_audit_v1.md`, CPU phase only. No GPU, WRX80 process, queue state, or cloud-probe files were touched.

## Step 0 — compile flag

Applied `2026-10-20_torch_compile_trainer_flag_v1.patch` from `experiments/t64_quality/` with `patch -p0`. Commit `06a12a9` (`feat: add opt-in torch.compile trainer path`) contains only `train_t64cs.py` and `t64cs_hybrid.py`. `--compile` defaults to `off`. A fixed-seed 3-step CPU run before and after the patch on PyTorch 2.3.1 matched bitwise for all losses, gradient norms, stats, and final model state (SHA-256 `22e35e00a5a98e01c2559009035951d34a27b1584542ba6c8497de3f7f04c05f`). The optimizer patch was not applied.

## Part A — deferred device telemetry

Commit `1bc322c` (`perf: defer Engram telemetry reads to log steps`) adds `--device-telemetry`, default off. With the flag enabled, Engram gate histogram, table occupancy, and mean remain as device tensors during forward; one read happens through `stats_for_log()` at a log step. Collection is gated to the final microbatch of log steps, as with `--defer-stats`. The default eager path retains its original host telemetry calculation. The persistent model state is unchanged (`_device_stats` is a nonpersistent buffer).

Fixed-seed tiny CPU run, 3 optimizer steps: telemetry ON and OFF matched bitwise for each loss and gradient norm, and exactly for each rounded logged-stat dictionary. `python -m pytest -q experiments/t64_quality/test_mor_step_opts_v1.py`: **3 passed**.

On Mac CPU, PyTorch 2.3.1, tiny `T64CSHybrid` Engram-v2 config, `torch._dynamo.explain` plus an actual `torch.compile(backend="aot_eager")` forward gave:

| Mode | Graphs | Graph breaks | Main reason |
|---|---:|---:|---|
| `--device-telemetry` off | 10 | 9 | Tensor `.cpu().tolist()` in `EngramV2._telemetry` cannot be captured (`Input tensor for tolist must be an integer tensor`); explain surfaced this at the telemetry call and its context wrapper. |
| `--device-telemetry` on | 1 | 0 | None. |

Both AOT-eager forwards completed. These counts are Mac/PyTorch 2.3.1 evidence for the tiny config; they do not substitute for the queued PyTorch 2.14.1/GPU measurement.

### Forward/loss scalar-transfer source inventory

The prior CUDA profiler receipt reports **14 runtime** `aten::item` / `_local_scalar_dense` materialization events, including paired profiler rows. That is not 14 distinct source `.item()` expressions. In the source inventory below, there is one explicit `.item()` in `t64cs_hybrid.py` and three in the trainer; the telemetry conversion is in `engram_v2.py`.

| Source | Use | Category / treatment |
|---|---|---|
| `experiments/t64_quality/engram_v2.py:72-73` | Move input IDs and optional left context to CPU for the MPS hash fallback, then return indices to MPS. | MPS backend transfer, not telemetry; unchanged. |
| `experiments/t64_quality/engram_v2.py:188` | `.cpu().tolist()` for gate histogram/mean and touched-row fractions in legacy host telemetry. | Telemetry sync/graph break; remains only when device telemetry is off. |
| `experiments/t64_quality/engram_v2.py:196` | `.cpu().tolist()` to materialize the deferred stats vector. | Telemetry; now called once at a log step when the flag is on. |
| `experiments/t64_quality/t64cs_hybrid.py:185-187` | CPU fallback for MPS n-gram slot hashing (`.cpu()` on IDs and optional context). | MPS backend transfer, not telemetry; unchanged. |
| `experiments/t64_quality/t64cs_hybrid.py:461` | `torch.poisson(...).item()` chooses training loop depth and affects control flow. | Control-flow scalar; left unchanged. |
| `experiments/t64_quality/t64cs_hybrid.py:639-643` | `float(gate_mean.detach())` and host Engram stats merge in the default forward stats path. | Telemetry sync; skipped in the device telemetry path and read once for logging. |
| `experiments/t64_quality/train_t64cs.py:386-387` | Validation loss sum and valid-token count `.item()` per validation batch. | Eval aggregation outside training forward; unchanged. |
| `experiments/t64_quality/train_t64cs.py:792` | Restore saved RNG state with `.cpu()`. | Checkpoint state/device transfer, not scalar telemetry; unchanged. |
| `experiments/t64_quality/train_t64cs.py:888-891` | Training log loss `.item()`, plus `float(aux)` and `float(gnorm)`. | Log-step scalar reads, outside compiled forward; unchanged. |

## Part B — CPU audit

No Part B code changes were made to the trainer or sampler. This audit proposes measurement-led follow-up only; it makes no numerical or sampling changes.

| CPU consumer | File:line | Expected cost | Possible follow-up | Numerical risk |
|---|---|---|---|---|
| Mixture sampling from memory-mapped uint16 corpora | `train_t64cs.py:223-262` | Per step, samples source/start in Python for each row, slices/casts to int64 and stacks the batch; likely scales with batch size and sequence length. | Profile a steady run first; if material, vectorize source/start selection while preserving the NumPy RNG draw order. | High if RNG call order, sampled offsets, or dtype changes; no change made. |
| Document-masked v2 sampler | `document_masked_sampler_v2.py:334-395` | Python row loop, up to 64 rejection attempts, span lookup, mask checks, and three synchronous host-to-device copies per batch. | Measure rejection counts and copy time; consider persistent pinned slabs only with lifetime-safe ownership and a parity check. | Sampling changes can alter examples; asynchronous reuse can corrupt inputs. No change made. |
| Host-to-device staging | `train_t64cs.py:260-262`; `document_masked_sampler_v2.py:388-394` | One batch transfer on legacy sampler (CUDA nonblocking); three blocking transfers on v2. No DataLoader or pinned staging is used. | Compare measured transfer and sampler time before considering pinned persistent buffers. | Buffer lifetime/order errors can alter inputs. No change made. |
| CPU thread pool | `train_t64cs.py` (no `torch.set_num_threads` or `set_num_interop_threads`); `queue_english_facts_long_wrx80_v2.py:1022-1025` | Queue child environment caps OMP and MKL at 4 threads; PyTorch intra/inter-op caps are not set here. | Sample process CPU seconds and thread counts; compare only in a separately authorized host window. | Thread choices may affect floating-point reduction order. No change made. |
| Tokenization/persona packing | `train_t64cs.py:175-186`, `532-533`, `644` | Tokenizer load and optional persona corpus construction occur at startup; not per training step. | No hot-loop change indicated by source inspection. | N/A. |
| Train-step metric/log scalar reads | `train_t64cs.py:856-897` | Once per configured logging interval (default 100; queue rows 50), plus telemetry; reads synchronize device scalars. | Device telemetry now batches the Engram stats read to the log step. Other scalar reads remain. | Changing loss/gradient math would affect numerics; unchanged. |
| Validation aggregation | `train_t64cs.py:377-389`; queue cadence `queue_english_facts_long_wrx80_v2.py:791` | Two scalar materializations per validation batch; default every 1000 steps, queue rows every 500. | If measurements show material cost, aggregate tensors and read once after validation. | Reduction/rounding may alter logged values; unchanged. |
| Progress/log output | `train_t64cs.py:883-903` | JSONL record output at log/eval/checkpoint cadence; small relative to batch work, not measured here. | Include in a steady-window profile if CPU budget suggests it matters. | None expected for model math; unchanged. |

The WRX80 queue v2 imports `PYTHON` from `experiments/t64_quality/queue_english_facts_long_wrx80_v1.py:29` (`E:\Tensor64\corpus-cache\tools\english_facts_venv\Scripts\python.exe`). It supplies `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `TOKENIZERS_PARALLELISM=false`, and repo `PYTHONPATH`; train rows log every 50 steps and validate every 500 by default.

Added read-only helper [`scripts/measure_trainer_cpu.ps1`](../../scripts/measure_trainer_cpu.ps1). It samples process CPU seconds/thread counts and `tokens_seen` from the final `progress.jsonl` record before/after a steady window and emits JSON including CPU-seconds per million tokens. `pwsh` is unavailable on this Mac, so the PowerShell executable was not run. Its JSONL token-delta and rate arithmetic were checked with a local two-record fixture: 1,000 → 1,600 tokens and 15 CPU seconds produced 25,000 CPU-seconds / million tokens. No WRX80 execution occurred.

## Cloud-probe fork (read-only comparison)

No `experiments/cloud_probe/*` files were edited. Its trainer imports `experiments.cloud_probe.t64cs_hybrid`, carries its own Inductor backend compile timer and a custom backend for `--compile model`, and its validation loop skips all but `fineweb`. Its hybrid has the block compile path, but it predates the `device_telemetry` attribute and `stats_for_log()` path; it still converts the Engram gate mean to a Python float during forward. The cloud fork also has the MPS `.cpu()` hash fallback and the training-loop Poisson `.item()` control-flow read.

## Commits

- `06a12a9` — opt-in torch.compile flag (Step 0, two explicit trainer/model paths).
- `1bc322c` — deferred device telemetry, trainer flag, and 3-step CPU parity test (four explicit paths).
- Part B helper and this receipt are committed separately after the CPU audit.

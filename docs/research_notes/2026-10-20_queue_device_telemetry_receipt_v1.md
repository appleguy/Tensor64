# Receipt: L1 queue deploy prep, CPU phase: `device_telemetry` queue key + trainer deploy audit (2026-10-20)

## Summary of Changes

This task prepares the WRX80 training queue and trainer deployment for compiled and eager workloads with device-resident telemetry:

1. **Queue Key (`device_telemetry`):**
   In `experiments/t64_quality/queue_english_facts_long_wrx80_v2.py`:
   - Added optional boolean train key `device_telemetry` to `validate_append_entry` (validated like `vc_env`).
   - Rejects non-boolean values (`"true"`, `1`, `0`, `None`, etc.) with `ValueError("train.device_telemetry must be a bool")`.
   - In `command(row)`: when `tr.get("device_telemetry") is True`, appends `--device-telemetry` to argv exactly once. When absent or `False`, does not add `--device-telemetry` or alter argv.
   - Works for both compiled and eager rows (no coupling rule enforced).
   - Rows without the key produce byte-identical command argv and child process environment.

2. **Smoke Rows:**
   Updated `experiments/t64_quality/queue_long_v2_append_smoke_compile_l1.json` with 2 validation rows (ready for post-deploy testing, not appended to any live queue):
   - `SMOKE_compile_queue_l1`: 100 steps, L255 architecture, `compile=model`, `vc_env=true`, and now `"device_telemetry": true`.
   - `SMOKE_eager_queue_l1`: 20 steps, identical L255 architecture and data keys, NO `python`, NO `compile`, NO `device_telemetry`, NO `vc_env` (proves the updated trainer runs on the queue's default interpreter, torch 2.3.1).

3. **Contract Unit Tests:**
   Updated `experiments/t64_quality/test_queue_compile_integration_v1.py`:
   - Updated `test_compile_flags_and_interpreter_are_opt_in` to validate both smoke rows from `queue_long_v2_append_smoke_compile_l1.json`.
   - Added `test_device_telemetry_key_validation_and_argv`: tests acceptance of `True`/`False`, rejection of non-bools, exact argv generation (`--device-telemetry` present exactly once when `True`, 0 times when `False` or absent, and correct eager interpreter prefix `[PYTHON, "-u"]`).
   - Existing fixture test `test_existing_append_train_rows_keep_exact_argv` passed unchanged.

## Test Verification

Run on Mac Anaconda Python 3.11.7 (PyTorch 2.3.1):

```text
/opt/anaconda3/bin/python3 -m unittest experiments.t64_quality.test_queue_compile_integration_v1 experiments.t64_quality.test_queue_long_v2_append experiments.t64_quality.test_queue_lanes
Ran 36 tests in 5.951s
OK

/opt/anaconda3/bin/python3 -m unittest discover -s experiments/t64_quality -p "test_queue*"
Ran 40 tests in 6.024s
OK

/opt/anaconda3/bin/python3 -m unittest experiments.t64_quality.test_train_t64cs_long_v1 experiments.t64_quality.test_train_t64cs_ddp_cpu_v1 experiments.t64_quality.test_t64cs_hybrid experiments.t64_quality.test_engram_v2 experiments.t64_quality.test_moe_static_dispatch_v1
Ran 27 tests in 7.329s
OK
```

`git diff --check` passed with 0 errors or warnings.

## Trainer Deploy Audit (Item 3)

The deployed trainer on WRX80 (`T:\z-scratch\t64q1\repo\experiments\t64_quality\train_t64cs.py`, last written 9:21 AM PDT, SHA-256 `04af1d49760088c59817540e06824e646a3461b34adfd5875d2f1da4cd77343d`) was retrieved via read-only `scp` and diffed against repository HEAD (`experiments/t64_quality/train_t64cs.py`, SHA-256 `5672c553c86b0e10fee3ae3099deb4031952adf5a66f1f57783f9195ffde0e60`).

### Hunk Classification Table (`train_t64cs.py`)

| Hunk | Lines (HEAD) | Content Summary | Classification | Rationale & Impact on Unchanged Eager Row |
|---|---|---|---|---|
| 1 | 56-68 | Global `_COMPILE_BACKEND_SECONDS = 0.0` and helper `_timed_inductor_backend` | (a) Opt-in flag only | Defined at module level; executed only when `args.compile == "model"`. No top-level torch._inductor execution at import. Eager runs never execute this function. |
| 2 | 464-478 | Argparse CLI arguments: `--compile`, `--compile-mode`, `--compile-fullgraph`, `--compile-dynamic`, `--step-timing`, `--defer-stats`, `--device-telemetry`, `--moe-dispatch` | (a) Opt-in flag only | All default values preserve previous behavior: `--compile` defaults to `"off"`, `--step-timing` to `False`, `--device-telemetry` to `False`, `--moe-dispatch` to `"legacy"`. An unchanged row passes none of these flags and receives exact legacy defaults. |
| 3 | 673-679 | Model attribute bindings: `model.device_telemetry`, `model.engram.device_telemetry`, `model.moe_dispatch`, and `block.experts.dispatch_mode` | (a) Opt-in flag only | With default flags (`device_telemetry=False`, `moe_dispatch="legacy"`), model uses legacy dispatch and telemetry. Does not change execution or weights. |
| 4 | 699-712 | Compilation dispatch: `fwd_model = None`; `if args.compile == "block": model.enable_compile_block()` elif `"model": fwd_model = torch.compile(...)` | (a) Opt-in flag only | When `--compile` is `"off"` (default eager), `fwd_model` remains `None`. No compilation or Inductor backend invocation occurs. |
| 5 | 880-886 | Telemetry check `if args.defer_stats or args.device_telemetry:`, and forward call `(ddp_model if ddp_model is not None else (fwd_model if fwd_model is not None else model))(x, left_ctx=left)` | (a) Opt-in flag only | When `--defer-stats` and `--device-telemetry` are absent (default eager), stats collection is not deferred. With `fwd_model is None`, evaluates to `(ddp_model if ... else model)`, identical to legacy forward call. |
| 6 | 904-905 | First-step elapsed time print: `if done == start_step + 1 and is_main: print(f"[*] first_step_seconds={time.time() - t0:.2f}", flush=True)` | (b) Default-path behaviour change | **Default-path stdout output change**: On step 1 (`done == start_step + 1`), prints `[*] first_step_seconds=...` to stdout on rank 0. Does NOT alter model math, gradients, loss values, checkpoint files, or JSON progress log records. |
| 7 | 917-922 | Progress dictionary: `**({"elapsed_s": el} if args.step_timing else {})`, and `**{k: round(v, 4) for k, v in model.stats_for_log().items()}` | (a) Opt-in flag only | `elapsed_s` is only injected when `--step-timing` is passed. When `model.device_telemetry` is `False`, `model.stats_for_log()` returns `dict(self.last_stats)`, generating progress log records with identical keys and values to legacy code. |
| 8 | 959-960 | Final summary print: `if args.compile == "model": print(f"[*] compile_backend_seconds=...", flush=True)` | (a) Opt-in flag only | Only prints when `--compile model`. In eager runs (`--compile off`), this condition is False and nothing is printed. |

### Differing Imported Dependencies (`experiments.t64_quality.*`)

The trainer import closure was audited across WRX80 deployed files vs repo HEAD:

1. `experiments/t64_quality/t64cs_hybrid.py`:
   - Deployed SHA-256: `eae560f73d7cfb41d44ca071c3ff181b46bf7f91c941d2d59d0d0151f44ba247`
   - HEAD SHA-256: `24f35ddc146bec3e29e7f748f0c4facac06d09e1b04d05346b39eba7e17c4a04`
   - Hunks classified:
     - `_expert_positions`: (a) Opt-in flag only. When `static=False` (used when `dispatch_mode == "legacy"`), executes the exact same one-hot and cumsum logic as legacy code.
     - `self.dispatch_mode = "legacy"`: (a) Opt-in flag only. Preserves legacy dynamic routing.
     - `self.device_telemetry = False`, `self.compile_block = False`, `self.collect_stats = True`: (a) Opt-in flag only.
     - `enable_compile_block()` / `_dense_block()`: (a) Opt-in flag only.
     - `stats_for_log()`: (a) Opt-in flag only. Returns `dict(self.last_stats)` when `device_telemetry=False`.

2. `experiments/t64_quality/engram_v2.py`:
   - Deployed SHA-256: `cf3e90931eb863bef5595f98379090a7b66e109dd59602747c33f7c07ebcb790`
   - HEAD SHA-256: `74531b29ebaf1cb5ddcd54aa5267cfe23c7538b2993a262e7fbaa1be58828ced`
   - Hunks classified:
     - `_device_stats` buffer: Registered with `persistent=False`, guaranteeing it is excluded from `state_dict()` and checkpoint serialization.
     - `_telemetry`: When `self.device_telemetry` is `False` (default eager), falls back to immediate CPU `.tolist()` and `_set_stats_from_values`, reproducing exact legacy telemetry.
     - Classification: (a) Opt-in flag only.

3. `experiments/t64_quality/eltwise_jit.py`:
   - Present at HEAD (SHA-256 `3ed87f30e5a7438d0d10b9fd1747a386e1c010bacb3334224075adb00803c452`), not present on WRX80.
   - Classification: (a) Opt-in flag only. Lazy-imported only when `--jit-eltwise` is supplied.

4. `experiments/t64_quality/step_profiler.py`:
   - Present at HEAD (SHA-256 `5e1a110acbabc2d4bfcde256f80c1b973258ba8a615de158c34e005487dd6c79`), not present on WRX80.
   - Classification: (a) Opt-in flag only. Lazy-imported only when `--torch-profile-dir` is supplied.

5. All other files in the trainer import closure (`eval_persona_quality.py`, `v2_training_adapter.py`, `document_masked_sampler_v2.py`, `locked_eval_exclusion_sampler_v1.py`, `lr_schedule.py`, `training_mix.py`, `moe_lookahead.py`, `model.py`) are content-identical between WRX80 and HEAD.

### Numerical and Checkpoint Format Parity Verdict

Replacing the deployed trainer and its dependency files with HEAD **CANNOT change the numerical result or checkpoint format of an UNCHANGED eager row**:

- **Numerical Parity**: Verified via direct script execution comparing the deployed model implementation against HEAD with identical random seed and architecture. Logits, aux loss, cross-entropy loss, and parameter gradients after backward pass are bit-for-bit identical (`torch.equal` true across all parameters).
- **Checkpoint Parity**: Verified that `state_dict()` keys, shapes, and tensor values are identical. The newly added `_device_stats` buffer in `EngramV2` is explicitly registered with `persistent=False`, preventing any addition to checkpoint state dictionaries.
- **Old Interpreter Importability**: All touched and imported modules import without error under the default queue interpreter's environment (PyTorch 2.3.1). No top-level Torch 2.4+ APIs or syntax constructs are evaluated during module load.

## Deploy List (Item 4)

The exact file list to copy to `T:\z-scratch\t64q1\repo\` (under `experiments/t64_quality/`):

| File Path in Repo | Role | Tested HEAD Commit SHA-256 |
|---|---|---|
| `experiments/t64_quality/queue_english_facts_long_wrx80_v2.py` | Queue runner script (adds `device_telemetry`, keeps `compile`/`vc_env`) | `e9c66a69a28612ff667e10fddfee1b838def00bec709ddb717a4577f594b6f1e` |
| `experiments/t64_quality/train_t64cs.py` | Trainer script (adds `--compile`, `--compile-mode`, `--device-telemetry`) | `5672c553c86b0e10fee3ae3099deb4031952adf5a66f1f57783f9195ffde0e60` |
| `experiments/t64_quality/t64cs_hybrid.py` | Model architecture (adds `device_telemetry`, `stats_for_log`, `moe_dispatch`) | `24f35ddc146bec3e29e7f748f0c4facac06d09e1b04d05346b39eba7e17c4a04` |
| `experiments/t64_quality/engram_v2.py` | Engram module (adds `_device_stats` persistent=False, `read_device_stats`) | `74531b29ebaf1cb5ddcd54aa5267cfe23c7538b2993a262e7fbaa1be58828ced` |
| `experiments/t64_quality/eltwise_jit.py` | Opt-in TorchScript JIT kernels (needed if `--jit-eltwise` used) | `3ed87f30e5a7438d0d10b9fd1747a386e1c010bacb3334224075adb00803c452` |
| `experiments/t64_quality/step_profiler.py` | Opt-in step profiler (needed if `--torch-profile-dir` used) | `5e1a110acbabc2d4bfcde256f80c1b973258ba8a615de158c34e005487dd6c79` |
| `experiments/t64_quality/queue_long_v2_append_smoke_compile_l1.json` | Smoke row definitions (ready to append post-deploy) | `eb775dfddb88f53c9a85171995fbbed2d69ae5d8a636798b4a361df46521a557` |

*(Note: Per instructions, no files were copied to WRX80).*

### Rollback Procedure

To roll back `T:\z-scratch\t64q1\repo\experiments\t64_quality\`, restore the previous versions of the 4 deployed files from backup or git checkout at commit `546df75` (or restore from saved copies): `train_t64cs.py` (SHA-256 `04af1d49760088c59817540e06824e646a3461b34adfd5875d2f1da4cd77343d`), `queue_english_facts_long_wrx80_v2.py` (SHA-256 `f3b82ae60f3897aaaabec368116f95eac3897fafa35eafb0f2d4483936f8dd86`), `t64cs_hybrid.py` (SHA-256 `eae560f73d7cfb41d44ca071c3ff181b46bf7f91c941d2d59d0d0151f44ba247`), and `engram_v2.py` (SHA-256 `cf3e90931eb863bef5595f98379090a7b66e109dd59602747c33f7c07ebcb790`). If `eltwise_jit.py` and `step_profiler.py` were copied, remove them from `T:\z-scratch\t64q1\repo\experiments\t64_quality\`. If `queue_long_v2_append_smoke_compile_l1.json` was copied, remove or revert it. No live queue jobs, database state, or GPU processes are affected by this file-level rollback.

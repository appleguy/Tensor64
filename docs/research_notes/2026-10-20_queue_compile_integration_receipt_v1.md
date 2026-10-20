# Receipt: L1 compiled-row queue integration (CPU phase, 2026-10-20)

## Change

Appended train rows may now provide these optional fields:

- `python`: interpreter path override; absent keeps the queue's existing `PYTHON`.
- `compile`: `off`, `block`, or `model`; absent keeps the trainer's existing default and does not add an argv token.
- `compile_mode`: optional value passed as `--compile-mode`.
- `vc_env`: bool, default false; true runs the pinned `vcvars64.bat` through `cmd /c` for that job and merges its environment into a copied child environment.

The default command and environment builders preserve the prior argv and environment for rows without these fields. A non-off compile setting requires an explicit `python`. If a row's interpreter path is missing, that row is failed with a row-local error before GPU admission; later queue work remains eligible. No telemetry flags are injected.

Files changed: `experiments/t64_quality/queue_english_facts_long_wrx80_v2.py`, `experiments/t64_quality/test_queue_compile_integration_v1.py`, and the ready-to-append example `experiments/t64_quality/queue_long_v2_append_smoke_compile_l1.json`. The smoke example uses the wave33 L255 architecture, 100 steps, the torch 2.14.1 compile venv, `compile=model`, and `vc_env=true`. It has **not** been appended to the live queue.

## Verification

On Mac Anaconda Python 3.11.7:

```text
/opt/anaconda3/bin/python3 -m unittest experiments.t64_quality.test_queue_compile_integration_v1 experiments.t64_quality.test_queue_long_v2_append experiments.t64_quality.test_queue_lanes
Ran 35 tests in 6.139s
OK
```

The new tests compare every train row in wave33, wave34, and wave27 against a fixture of the pre-change command builder; verify the default child environment; test compiled argv, interpreter override, validation, and stubbed `vcvars64` merge; and validate the smoke JSON. `git diff --check` passed. These are Mac CPU tests; no WRX80 execution was performed.

## WRX80 deployment

The queue worker must be restarted to load the pushed code. The T64 Lead / WRX80 Lead decides who restarts it and when; the stated safe state is that the queue remains paused and empty. This task did not inspect or change queue state, pause/lane files, worker processes, or GPU state, and did not restart the worker. Until that restart, the WRX80 worker continues to use the old queue code. The smoke row is ready to append after deployment, but remains only a local JSON example for now.

Before using the smoke row, the Lead should verify on WRX80 that:

1. The pinned VS 2022 BuildTools `vcvars64.bat` path exists and succeeds.
2. The new venv works with the queue's `CUDA_VISIBLE_DEVICES` selection.
3. Triton/Inductor cache directories are writable under the queue process identity.
4. First-step compilation costs about 21–32 seconds as observed in the prior receipt, and the QAT transition may trigger further recompiles.

Those platform and runtime details cannot be confirmed by the Mac tests.

## Commit

Implementation, tests, and smoke example: `93cc019` (`Add opt-in compiled queue rows`).

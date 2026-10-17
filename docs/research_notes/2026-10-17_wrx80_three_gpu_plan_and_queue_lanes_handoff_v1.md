# WRX80 three-GPU plan + queue lanes handoff (2026-10-17)

Hardware now: cuda:0 RTX 4090, cuda:1 RTX 4090 (both power-limited to 300 W, startup task `T64-GPU-PowerLimit`),
cuda:2 RTX 3090 (350 W). Second 3090 + NVLink pending PSU work. Torch device order = nvidia-smi order (verified).

## Plan (owner: "consider the best way to use the 3 GPUs", co-residency on separate GPUs approved)
- **cuda:0 + cuda:1: two training lanes** of the existing queue. Identical 4090s keep arm timings comparable; the sweep is
  many independent 1B arms (~88 min + ~8 min evals each), so two lanes ~double sweep throughput. Our ~25M model gains
  little from DDP, so parallel arms beat one DDP job.
- **cuda:2 (3090): teacher server** for sequence-KD / S4 condense queue / IF constraint answers. Per
  `2026-10-17_teacher_model_survey_v1.md`, Qwen/Qwen3.5-4B (BF16 fits; Ampere supports BF16). Native Windows: no WSL, so
  vLLM is not an option without WSL; candidate is llama.cpp `llama-server` (CUDA) with parallel slots. Start only when
  request files exist (S4 condense queue from Flash; IF constraint requests from luna-if-gen).
- **Later, 3090 NVLink pair:** quality teacher/judge Qwen3.5-35B-A3B GPTQ-Int4 TP=2 (survey rank 2), via WSL+vLLM if adopted.

## Queue lanes task (delegated; coordinator deploys)
File: `experiments/t64_quality/queue_english_facts_long_wrx80_v2.py` (+ new tests). Rules: CPU-only tests, main in the
canonical checkout, guard script, stage only your files, small commits. Do NOT touch WRX80; the coordinator deploys
between jobs.
1. Add lanes: config `LANES` (default `["0"]`, so behaviour and state files are unchanged unless enabled) and CLI
   `--set-lanes JSON` persisted in a sidecar like pause.json/priority.json. Each admitted job records its lane; the
   subprocess gets `CUDA_VISIBLE_DEVICES=<lane>` (and keeps `--device cuda`).
2. A tick admits at most one new job per free lane, honouring priority order, dependencies (evals wait for their train
   job), skip list, pause (pause blocks all lanes), disk floor (E: 20 GiB reserve) and attempts. Prefer running a train
   job's eval companions on the lane that is free first; never run two jobs on one lane.
3. `--status` shows lane per running job. Backward compatible with existing state (jobs without lane = lane "0").
4. Tests with a fake runner: two lanes admit two independent jobs; dependency respected; pause blocks both; default
   single lane identical to current admission order on a recorded status fixture.
Finish: append results here, commit, push, stop.

## Implementation & Verification Results (2026-10-17)

1. **Lanes configuration & persistence:**
   - `LANES` defaults to `[QUEUE_GPU]` (which in turn respects `T64_QUEUE_GPU`, default `"0"`).
   - `read_lanes()` reads `lanes.json` sidecar if present, falling back to `[QUEUE_GPU]`.
   - `set_lanes(spec)` / `--set-lanes JSON` validates lane format (unique list of strings/integers, non-empty) and persists atomically to `lanes.json`.

2. **Multi-lane admission & execution:**
   - `pick_next_for_lane(state, path, lane, assigned_ids)` admits at most one job per free lane while respecting:
     - Effective priority order and chained dependencies.
     - Skip list and pause (`pause.json` blocks all lanes).
     - Disk reserves (E: 20 GiB floor).
     - Eval affinity: prefers scheduling an eval companion on the lane that completed its parent training job.
   - `admission(lane=...)` passes lane index to `nvidia-smi -i <lane>` preventing cross-GPU telemetry crosstalk.
   - `execute_job()` runs child processes with per-lane environment isolation: `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=<lane>`.
   - `tick()` executes multiple admitted jobs concurrently using `ThreadPoolExecutor` with thread-safe disk state synchronization (`threading.Lock`).
   - `tick_chain()` continuously chains new jobs onto lanes as they complete without waiting for all lanes to finish.

3. **Backward compatibility & status:**
   - `--status` displays `lane` for each running job (`str(j.get("lane", QUEUE_GPU))`), active lanes (`lanes: [...]`), and running lanes mapping (`running lanes: {...}`). Legacy state files without a lane key default cleanly to `QUEUE_GPU`.
   - Single-lane behavior without `lanes.json` remains strictly identical to baseline single-GPU execution.
   - Added `fcntl.flock` support to `lock()` on POSIX (`os.name != 'nt'`) allowing full CPU test execution on Mac while preserving `msvcrt.locking` on native Windows WRX80.

4. **Test Suite Verification:**
   - Created `experiments/t64_quality/test_queue_lanes.py` with 7 CPU-only tests:
     - `test_set_lanes_validation_and_persistence`: valid JSON/list parsing, error handling on empty or duplicate lists.
     - `test_two_lanes_admit_two_independent_jobs`: two lanes admit two jobs concurrently with separate `CUDA_VISIBLE_DEVICES`.
     - `test_dependency_respected`: eval jobs wait for training completion before admission.
     - `test_pause_blocks_both_lanes`: active pause suppresses admission across all lanes.
     - `test_default_single_lane_identical_to_baseline_order`: matches baseline execution sequence `L10_g11` -> `L10_g11_eval` -> `L20_g3` -> `L20_g3_eval`.
     - `test_prefer_running_eval_companion_on_freed_lane`: verifies eval companion affinity for the training lane.
     - `test_status_shows_lane_per_running_job_and_backward_compatible`: verifies status formatting and fallback for legacy unannotated jobs.
   - Fixed `SftWave` test fixture globbing in `experiments/t64_quality/test_queue_long_v2_append.py` (restricting `wave[234]*.json` regex so `wave20` is not mistakenly matched).
   - All 27 tests across `test_queue_lanes.py` (7), `test_queue_long_v2_append.py` (16), and `test_queue_english_facts_wrx80_v1.py` (4) pass cleanly on CPU.

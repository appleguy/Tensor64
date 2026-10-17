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

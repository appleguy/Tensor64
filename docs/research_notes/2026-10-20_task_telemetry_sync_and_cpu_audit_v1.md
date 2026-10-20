# Task: Engram telemetry sync removal (L2) + trainer CPU audit (L19), CPU phase only, 2026-10-20, T64 Lead

From the T64 Lead (`t64-lead`). Program doc: `docs/research_notes/2026-10-20_training_perf_program_v1.md` (rows L2, L19). Prior evidence: `docs/research_notes/2026-10-20_torch_compile_seed2_profile_receipt_v1.md` (14 `aten::item` / `_local_scalar_dense` syncs, about 51 ms per profiled step; `fullgraph=True` fails at the Engram telemetry `.cpu().tolist()`; `--defer-stats` +10.2 % vs its own baseline in one run but 0 % at the earlier probe: both rates had 1-s timestamp resolution over 27 s, so the size of the gain is UNRESOLVED). Owner words behind L19 (verbatim, relayed): "can the training jobs be optimized to use the CPU more efficiently? Let's of course ensure torch.compile is being used and anything else."

## Goal
Part A: the Engram telemetry scalar materialization is removed from the compiled forward behind a flag, with proof that numerics are unchanged and the graph breaks are counted before and after. Part B: a written audit of every CPU consumer in the trainer with a ready-to-run measurement helper. NO GPU and no WRX80 host change in this task; the GPU re-measure is a later slot the Lead schedules.

## Part A steps (exact targets)
1. Trainer: `experiments/t64_quality/train_t64cs.py` (and the model/Engram modules it imports; find the 14 `.item()` / `.tolist()` / `.cpu()` sites with `grep -n "\.item()\|\.tolist()\|\.cpu()"` in the forward and loss path; list them in the receipt with file:line and what each feeds, telemetry or control flow).
2. Add a flag (suggested `--device-telemetry`, default OFF so existing behaviour is untouched) that keeps the stats as device tensors inside the step and reads them once per log step. Control-flow uses of a scalar (anything that branches on the value) are NOT telemetry: list them separately and do not change them without telling the Lead.
3. Count graph breaks with `torch._dynamo.explain` or `torch._dynamo.config.verbose` using `torch.compile(backend="aot_eager")` on CPU (no C++ compiler or Triton needed) on a tiny config of the same architecture, flag OFF vs ON: report break count and reasons.
4. Tests (CPU, tiny config, 3 steps, fixed seed): flag ON vs OFF in eager must be BITWISE equal for loss, grad_norm and the logged stats (the stats are read at the log step). Existing tests (`experiments/t64_quality/test_mor_step_opts_v1.py`) still pass. Run the narrowest relevant tests only.
5. Commit with explicit paths only (`git commit -m ... -- <paths>`); the shared checkout has other dirty files that are not yours.

## Part B steps (read-only audit plus one helper script)
1. Read the trainer and the data path for CPU use: `torch.set_num_threads` / `OMP_NUM_THREADS` / `MKL_NUM_THREADS` handling, DataLoader workers or an in-process sampler, tokenization or packing in the hot loop, `pin_memory`, per-step host syncs, logging cadence, eval cadence. Also read how the WRX80 queue builds each row's environment (module constant `PYTHON`, any env passed to the child; find it in the queue module under `scripts/` or `experiments/t64_quality/`).
2. Write a table: CPU consumer, file:line, expected cost, proposed change, risk. Mark what could change numerics (nothing in Part B should).
3. Write `scripts/measure_trainer_cpu.ps1` (PowerShell, for WRX80): given a trainer PID, sample `Get-Process` total CPU seconds and thread count at start and end of a steady window (default 60 s), plus tokens logged in the same window from the run's `progress.jsonl`, and print CPU-seconds per 1M tokens as JSON. It must be read-only. Test it on the Mac only by parsing logic on fixture data; do NOT run it on WRX80 in this task.

## STOP and report (do not improvise)
Any change that would alter default trainer behaviour, a failing existing test you did not cause, a need for the GPU or a WRX80 process change, or a numerics difference between flag ON and OFF.

## Never touch
GPUs, the WRX80 queue and its pause/lane files, running jobs, the frozen E: 8K tokenizer, the owner's accounts, anything outside the repo except `/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/`. WRX80 use, if you need torch 2.14.1 for the graph-break count: CPU only, <= 8 threads, BelowNormal; prefer the Mac.

## Report
Write `docs/research_notes/2026-10-20_telemetry_sync_cpu_audit_receipt_v1.md`: Part A site list, break counts before/after, test output, commit hash; Part B table and the helper's path. Commit only your files with explicit paths, push to main, then send the Lead a short note: `herdr agent prompt t64-lead "[peer <you> via herdr; not the owner] L2/L19 CPU phase: <done | stopped at X>, receipt docs/research_notes/2026-10-20_telemetry_sync_cpu_audit_receipt_v1.md"`. Sending that receipt is authorized by the Lead for this task. No reply needed from the Lead unless it says so.

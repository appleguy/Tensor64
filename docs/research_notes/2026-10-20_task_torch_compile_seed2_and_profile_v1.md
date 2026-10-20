# Task: compile parity seed 2 + profile of the compiled step + cheap speed probes (2026-10-20, T64 Lead)

From the T64 Lead (`t64-lead`). Follow-up to `2026-10-20_torch_compile_parity200m_receipt_v1.md` (93be926) and `2026-10-20_torch_upgrade_compile_receipt_v1.md` (a523948).
Owner words (verbatim): selector "Re-run compile with seed 2 first" = "No spend. Re-run the 200M compile parity with a second seed on an idle 4090 (about 1-2 h of GPU) to see if the step-150 loss-curve gap is noise, then decide on cloud." And: "Great, please make sure to continue working on optimizations. This is a significant win to just be calling torch.compile — any other wisdom or research on how to improve performance of our workloads? Make this a persistent, long-running part of your responsibility."
Program: `docs/research_notes/2026-10-20_training_perf_program_v1.md` (read sections 3 and 4 first). Nothing is adopted by this task; no spend, no cloud.

## Pre-registered rule (written before any run; also in ULTRA_DECISION_LEDGER.md)
Part 1 runs W5P X0 recipe at 200M tokens (1,526 steps), train seed **1997**, eager and `--compile model`, same argv/venv/scratch as the 93be926 run (only the seed differs; same val_rescore command and `--val-seed 1996`). Then, using the existing seed-1996 pair from 93be926 plus your seed-1997 pair:
- E(s) = |eager1996(s) - eager1997(s)| at each of the 10 checkpoint steps (the eager seed-pair gap, i.e. the noise).
- G_k(s) = |compile_k(s) - eager_k(s)| for k in {1996, 1997}.
- **Curve gate = NOISE-EXPLAINED** if for both seeds max over steps of (G_k(s) - E(s)) <= 0.02, i.e. compile never differs from its own-seed eager by more than the eager seed-pair gap plus 0.02 at the same step; also report the plain max G_k (the old flat limit 0.05) and the mean over the later 7 checkpoints. **FAIL** otherwise.
- Val gate unchanged: |compile - eager| general <= 0.0057, simplewiki <= 0.02, facts <= 0.02 for BOTH seeds.
- Verdict line: PASS only if curve gate NOISE-EXPLAINED and val gate holds for both seeds; otherwise FAIL (say which). Report every number either way.

## Part 2: profile of the compiled step and speed probes (only after part 1 is done; GPU 0 slot, one hour cap)
Use 100-step runs of the L255 recipe argv exactly as in the profile receipt (`2026-10-20_mor_kernel_profile_receipt_v1.md` section Setup), steady tok/s over steps 20-80, peak GB, first-step seconds, recompile and graph-break counts, in the torch 2.14.1 venv.
2a. torch.profiler on ONE optimizer step (8 micro-batches, after warm-up, no QAT step) of `--compile model`: per-kernel table like the eager one (top 20 by self CUDA time), GPU-busy %, summed GEMM time and achieved TFLOP/s by shape, summed elementwise/copy time, host-sync count, CPU launch gap. Say what dominates now and the three largest remaining slices. Compute exact analytic FLOPs per token for this recipe from the model config (state the formula) and report MFU against 165 TFLOP/s dense bf16 for eager and compiled.
2b. Speed-only probes on `--compile model` (parity not judged here; report loss@100 next to the baseline): `--defer-stats` (known +7.1 %), compile mode `max-autotune-no-cudagraphs`, mode `reduce-overhead` (CUDA graphs; say if it errors and why), `fullgraph=True` if it compiles, `dynamic=False` if not already; micro-batch x accum 128x4 and 32x16 (both keep 512 sequences per step; the eager sweet spot was 64x8). Use the scratch trainer copy; add flags only there. One table.
2c. One paragraph: the ranked next three levers you would try and why, from the profile only.

## Fixed decisions
- Same venv and scratch root as before (`T:\z-scratch\t64q1\torch_upgrade_20261020\`), reuse `gate_runner.py`, `run_one.cmd` and the scratch trainer copy; never `pip install` into the queue venv, never touch `T:\z-scratch\t64q1\repo`, queue state, other run dirs, checkpoints or the frozen tokenizer. New run dirs under your scratch root.
- GPU: ONE 4090, **GPU 0** only, once the Lead's handoff script has written `T:\z-scratch\t64q1\lane0_free_t64lead.txt` (it pauses the queue chain, waits for the lane-0 job to finish, removes lane 0 from `lanes.json`, clears the pause). Before every run your gate runner still requires GPU util < 5 % for 2 minutes and no queue job on the lane. Do not start before that file exists; wait for it with ONE blocking loop (for example a PowerShell `while (-not (Test-Path ...)) { Start-Sleep 20 }` with a 90-minute timeout), not repeated polling turns. GPU 1 and the 3090 (GPU 2) are off limits.
- When you finish, fail, or hit the 3-hour cap, create `T:\z-scratch\t64q1\lane0_release_t64lead.txt` (any content). The Lead's script then gives lane 0 back to the queue. If you stop early, still create it. Never edit `lanes.json` or queue files yourself.
- CPU/RAM: <= 8 threads, BelowNormal, >= 32 GB free RAM, T: I/O <= 200 MB/s. Batch files written from the Mac need CRLF line endings; ship `.ps1` files rather than inline commands over ssh (ssh to WRX80 defaults to cmd).

## Never
No spend, cloud, signup, system-wide change or admin step (stop and report). No change to the Mac repo's `train_t64cs.py`. No more than 3 hours of GPU 0 in total.

## Receipt
`docs/research_notes/2026-10-20_torch_compile_seed2_profile_receipt_v1.md` (tables, commands, logs path, shas, parity verdict with the E(s) and G_k(s) rows, the profile tables, the lever table). Commit only your own new files with explicit paths (`git commit -m "..." -- <paths>`; others stage files in that checkout), then `herdr agent prompt t64-lead "[peer <you> via herdr; not the owner] compile seed2: curve <NOISE-EXPLAINED/FAIL>, val <PASS/FAIL>, profile top slices <...>, receipt <path>"` (authorized by the Lead for this task).

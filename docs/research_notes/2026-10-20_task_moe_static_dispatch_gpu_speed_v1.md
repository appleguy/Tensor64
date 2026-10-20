# Task: MoE static dispatch, GPU speed phase on GPU 1 (2026-10-20, T64 Lead)

From the T64 Lead (`t64-lead`). Owner words (verbatim, 2026-10-20 ~13:0x): "Great, please make sure to continue working on optimizations. This is a significant win to just be calling torch.compile — any other wisdom or research on how to improve performance of our workloads? Make this a persistent, long-running part of your responsibility." Program: `docs/research_notes/2026-10-20_training_perf_program_v1.md` (lever L7, part of L2). CPU phase receipt: `docs/research_notes/2026-10-20_moe_static_dispatch_receipt_v1.md` (commit `2690c63`: opt-in `--moe-dispatch {legacy,static}`, default legacy; 6 graph breaks legacy vs 0 static on CPU; exact CPU output and gradient equality). The CPU microbenchmark says nothing about GPU speed; this task measures it. No spend, no cloud.

## Question
Does `--moe-dispatch static` speed up the MoE arms on the 4090, in eager and under `--compile model`, and is it numerically the same training step? The MoE arms (W5E X3 8x512 top-1, X4 32x512) run at roughly half the dense rate (80-102 k tok/s eager vs 175 k).

## Runs (100-step probes, fresh init, same recipe argv as the real W5E rows)
Take the argv from `T:\z-scratch\t64q1\runs\longq_W5E_X3_moe8x512_prevtokenearly_200m_20261013\run_meta.json` (and the X4 sibling `longq_W5E_X4_moe32x512_prevtokenearly_200m_20261013`): batch 64, grad-accum 8, seq 256, wsd, QAT int4 at 85 % (step 85 of 100), same seed, mix and data dirs. Only changes: `--steps 100 --warmup 20 --log-every 10 --val-every 50 --ckpt-every 100`, fresh `--save-dir` under your scratch root, plus the arm flags below. Same protocol as the compile profile: steady tok/s over steps 20-80, peak GB, first-step seconds, loss and grad_norm at every logged step.

Arms, per MoE model (X3 8x512 and X4 32x512), four each, 8 runs:
1. legacy eager; 2. static eager; 3. legacy `--compile model`; 4. static `--compile model`.
Also, for X3 only: the repeat of arm 1 (noise floor for tok/s) and arm 4 with `--defer-stats` if the flag exists in your scratch trainer (L2).
Report graph-break and recompile counts for the two compiled arms (`TORCH_LOGS=graph_breaks,recompiles` or the existing counters).

## Parity (report, do not decide)
- legacy eager vs static eager: are loss and grad_norm identical at every logged step (bitwise), and if not, the max absolute difference per step. The CPU tests are exact; on GPU `index_add_` may reorder atomics.
- legacy compiled vs static compiled: same table. Compiled vs eager is NOT a parity comparison (arms never mix stacks); report it only as speed.
- Expert drop fraction and router stats at step 100 for legacy vs static (static must not change routing or drops).

## Sanity gate before trusting any number
Legacy eager tok/s must be within 10 % of the same arm's steady rate in the real run (`progress.jsonl` of the W5E run dir above). If it is not, stop and report what differs (code version, data path, background load) before running the other arms.

## Setup (fixed decisions)
- GPU: **GPU 1 only** (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=1`). GPU 0 is another worker's, the 3090 (GPU 2) is the WRX80 Lead's: off limits. The queue lane is held for you by my script: file `T:\z-scratch\t64q1\lane1_free_t64lead.txt` already exists. Before every run your gate runner still requires GPU 1 util < 5 % for 2 minutes. Cap: **90 minutes of GPU 1 in total**. When you finish, fail or hit the cap, create `T:\z-scratch\t64q1\lane1_release_t64lead.txt` (any content); my script then gives the lane back. If you stop early, still create it. Never edit `lanes.json`, the queue state or any other run dir.
- Stack: the torch 2.14.1 venv and scratch root `T:\z-scratch\t64q1\torch_upgrade_20261020\` (reuse `gate_runner.py`, `run_one.cmd`, the venv; never `pip install` into the queue venv, never touch `T:\z-scratch\t64q1\repo`). New run dirs and a NEW scratch trainer copy under `T:\z-scratch\t64q1\moe_speed_20261020\`. Build the scratch trainer from the Mac repo at commit `2690c63` (`experiments/t64_quality/t64cs_hybrid.py`, `train_t64cs.py`, plus whatever modules they import at that commit); the WRX80 queue repo's `t64cs_hybrid.py` is dirty from another worker, so do not copy it. If the Mac-commit trainer cannot reproduce the real run's argv or data layout, say exactly what differs.
- CPU: each process <= 8 threads, BelowNormal priority. Temp files under `/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/` on the Mac, scratch root above on WRX80.

## Never
No spend, cloud, signup, system-wide change or admin step (stop and report). No change to the Mac repo's trainer or `t64cs_hybrid.py` (if you find a bug, describe it in the receipt). No force-push. No commit of files that are not yours. No claim that a host speedup predicts N64 performance.

## Receipt
`docs/research_notes/2026-10-20_moe_static_dispatch_gpu_receipt_v1.md`: the exact commands, a table (arm, steady tok/s, ratio vs legacy eager, peak GB, first-step s, graph breaks, recompiles, loss@100, grad_norm@100), the parity table, the sanity-gate line, the raw file paths. Label everything MEASURED-HOST-GPU (WRX80 RTX 4090, torch 2.14.1). Commit only your own files with explicit paths (`git commit -m "..." -- <paths>`, from the repo root), push to main, then `herdr --session claude agent prompt t64-lead "[peer <you> via herdr; not the owner] MoE static dispatch GPU: <static eager / compiled speedup X3, X4>, parity <bitwise yes/no>, receipt <path>"` (authorized by the Lead for this task; it is a peer message, never owner approval).

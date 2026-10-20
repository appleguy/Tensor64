# Task: is whole-model torch.compile safe to adopt? 200M-token parity of the L255-recipe step (2026-10-20, T64 Lead)

From the T64 Lead (`t64-lead`). Follow-up to `2026-10-20_torch_upgrade_compile_receipt_v1.md` (a523948): whole-model `torch.compile` gave 1.55x
(264,294 vs 170,142 tok/s eager, same venv) at 100-step parity PASS, and the receipt itself says "a 100-step test is a weak parity test".
Scope is the same owner selector ("Hold, test torch upgrade": no spend, a separate local venv, one idle 4090), so this is the longer test of the
same lever, not a new authorization. Nothing is adopted by this task.

## Goal and evidence bar
Outcome: a measured answer to "at a realistic training budget, does `--compile model` stay inside eager seed noise, and can the Engram `tolist()`
graph breaks be removed for more speed?" Proof, all in a receipt:
1. Eager (new venv) vs `--compile model` (new venv) at **200M tokens**, same argv, same data order, seed 1996, QAT/WSD as in the W5 control row
   `longq_W5P_X0_*_200m_20261013` (find its argv in the queue append JSON for wave "W5P"/X0 under `experiments/t64_quality/`, and the run dir under
   `T:\z-scratch\t64q1\runs\`; use that row's config, dense arm, not the MoE arms). Report final val NLL (general/simplewiki/facts) from
   `val_rescore_v1`-compatible scoring (use `T:\z-scratch\t64q1\rescore\val_rescore_v1_cfgtol.py`, `--val-seed 1996 --val-seqs 1024`), the
   train loss curve at 10 evenly spaced steps, steady tok/s, warm-up and recompile counts.
2. Noise reference (pre-registered, no new run): the old-stack X0 seed pair at 200M is general 3.4332 (seed 1996) vs 3.4318 (seed 1997), spread
   0.0014; the full-recipe seed floor used elsewhere is 0.0057 nats/token. **PASS** if `|compile - eager|` on general val NLL <= 0.0057 AND on
   simplewiki and facts <= 0.02 AND the loss curves do not diverge (max abs gap at the 10 checkpoints <= 0.05); report all numbers whichever way it
   goes. Also report `compile - eager` against the 0.0014 spread so the reader can see how tight the margin is.
3. Third run (only after 1 is done): `--compile model` plus the trainer's `--defer-stats` (or an equivalent flag that removes the Engram telemetry
   `tolist()` host syncs; if no such flag composes cleanly, say so), 100 steps like the receipt, tok/s and graph-break count versus plain compile.
4. A one-line verdict: speed-up at 200M, parity PASS/FAIL with the numbers, and the one risk you consider largest for adoption.

## Fixed decisions
- Same venv and scratch as the earlier task (`T:\z-scratch\t64q1\torch_upgrade_20261020\`); never `pip install` into the queue venv, never touch
  `T:\z-scratch\t64q1\repo`; reuse your earlier `gate_runner.py`, `run_one.cmd` and patched `train_t64cs.py` copy. Write new run dirs under your
  scratch root, not under `T:\z-scratch\t64q1\runs\`.
- GPU: ONE 4090, GPU 0 (`CUDA_DEVICE_ORDER=PCI_BUS_ID`), run the eager and compiled 200M runs one after the other (about 20 min eager, 13 min compiled
  plus evals). The queue lanes are empty now. Stop at once and keep partial logs if the queue starts a job on your lane (never slow a queue job);
  the Lead will not append tokenizer-arm rows to GPU 0 before 09:30 PDT, so you have the lane until then. The 3090 (GPU 2) and GPU 1 are off limits.
- CPU/RAM: <= 8 threads, BelowNormal, >= 32 GB free RAM, T: I/O <= 200 MB/s. Batch files written from the Mac must have CRLF line endings
  (an LF-only `.cmd` silently does nothing when run through ssh).

## Never
No spend, no cloud, no signup, no change to the running queue, run dirs, checkpoints or the frozen tokenizer. Nothing under `~`. Do not edit the Mac
repo's `train_t64cs.py`. If a step needs admin rights or a system-wide change, stop and report.

## Receipt
`docs/research_notes/2026-10-20_torch_compile_parity200m_receipt_v1.md` (tables, logs, commands, commit hashes), commit only your own new files with
explicit paths, then `herdr agent prompt t64-lead "[peer <you> via herdr; not the owner] torch compile 200M: <ratio>x, parity <PASS/FAIL>, receipt <path>"`
(authorized by the Lead for this task).

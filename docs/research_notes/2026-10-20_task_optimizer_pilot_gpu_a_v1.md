# Task: optimizer pilot (lever L18), GPU phase A1 + A2 (2026-10-20, T64 Lead)

From the T64 Lead (`t64-lead`). Owner words (verbatim, 2026-10-20 ~13:0x): "Great, please make sure to continue working on optimizations. This is a significant win to just be calling torch.compile — any other wisdom or research on how to improve performance of our workloads? Make this a persistent, long-running part of your responsibility." Rule and arms: ledger entry "PRE-REGISTRATION, OPTIMIZER PILOT" in `docs/research_notes/ULTRA_DECISION_LEDGER.md` (read it first; it overrides anything below if they differ). Your CPU-phase receipt (`2026-10-20_optimizer_pilot_cpu_receipt_v1.md`) is reviewed and accepted: patch, tests, arm manifest, launcher.

## Do
Phase A1 (AdamW lr grid {5e-4, 1e-3, 2e-3}, seed 1996, QAT off, compiled) then Phase A2 (hybrid NorMuon, `--muon-lr-mult` {0.5, 1, 2} with AdamW groups at AdamW*), selection and one grid-edge extension exactly as pre-registered. Stop after A2. **Do not run Phase B** (the Lead reviews A first) and do not decide any verdict.

## Setup (fixed)
- Scratch trainer: Mac commit `2690c63` + compile patch + your optimizer patch (verify the patch SHA-256 equals `3cfd34ac...4a3e` from your receipt), under `T:\z-scratch\t64q1\optimizer_pilot_20261020\`. Stack: torch 2.14.1 venv `T:\z-scratch\t64q1\torch_upgrade_20261020\venv`, `--compile model` in every arm, `vcvars64`, inductor and triton caches as in `run_one.cmd` there.
- **GPU**: a hold script on WRX80 (pid 77248, log `T:\z-scratch\t64q1\pilot_hold_t64lead.log`) has paused the queue and will write `T:\z-scratch\t64q1\pilot_gpu_t64lead.txt` containing `0` or `1` when a 4090 frees up (the two other workers are finishing on GPU 0 and GPU 1). **Wait for that file in ONE blocking command (no polling turns), use only that GPU** (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=<n>`); the other 4090 and the 3090 are off limits. Your gate runner still requires that GPU's utilization < 5 % for 2 minutes before every arm. When done or at the cap, write `T:\z-scratch\t64q1\pilot_release_t64lead.txt` (any content); the script then clears the queue pause.
- Cap: 100 minutes of GPU time from the moment the GPU file appears. CPU <= 8 threads, BelowNormal. Launcher metadata outside every trainer save-dir (as in your launcher).
- After each arm run your post-run script including the `val_rescore_v1` fixed-val rescore (val-seed 1996, n=1024, general/simplewiki/facts) on the same GPU.

## Report (table, MEASURED-HOST-GPU, WRX80 RTX 4090, torch 2.14.1)
Per arm: id, optimizer, lr, muon-lr-mult, final train loss, fixed-val NLL general/simplewiki/facts, in-run val at steps 100/200/300, median tok/s (steps 100-350), peak GB, first-step seconds, non-finite count, grad-norm min/median/max. Also the production startup lines `optimizer_group=... params=... tensors=...` of one hybrid arm (the real partition on the L255 model), AdamW*, NorMuon*, whether an edge extension ran, and the arm-to-arm tok/s ratio NorMuon*/AdamW* (informational; the verdict needs Phase B). Anything unexpected (NaN, recompiles per step, optimizer step slower than 10 % of the step) goes in plain words at the top.

## Never
No spend, cloud, signup, system-wide change or admin step. No edit of the Mac repo's trainer. No Phase B. No claim about N64 quality. If an arm crashes, keep the log, report it, and run the remaining arms of that stage if the crash is arm-specific.

## Receipt
`docs/research_notes/2026-10-20_optimizer_pilot_gpu_a_receipt_v1.md` with the table, commands, raw file paths (`T:\...` run dirs and result JSON) and a SHA list of the per-arm `final.pt`. Commit only your own files with explicit paths (`git commit -m "..." -- <paths>`), push to main, then `herdr --session claude agent prompt t64-lead "[peer <you> via herdr; not the owner] Optimizer pilot A: AdamW* <lr>, NorMuon* <mult>, receipt <path>"` (authorized by the Lead for this task).

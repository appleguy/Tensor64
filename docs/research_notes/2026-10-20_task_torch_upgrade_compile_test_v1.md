# Task: does a newer torch + torch.compile speed up the L255-recipe looped step >= 1.3x? (2026-10-20, T64 Lead)

From the T64 Lead (`t64-lead`). Owner selector (verbatim, 2026-10-20 ~06:5x PDT): "Hold, test torch upgrade (Recommended)" = "No spend. Test a newer
torch with torch.compile in a separate local venv on one idle 4090, then revisit cloud after the tokenizer verdict. Nothing is bought."
Background: the 10-20 kernel profile (`docs/research_notes/2026-10-20_mor_kernel_profile_receipt_v1.md`) found 1.3x NOT reachable on the current
stack (torch 2.3.1 + Python 3.12: "Dynamo is not supported on Python 3.12+", no Triton); eager = 174.8k tok/s, GPU 95% busy, best parity-clean
lever 1.07x. The step is dominated by elementwise/cast kernels (aten::mul 17%, copy_ 13%, add_ 7%) that Inductor fusion targets. The paid cloud
trial depends on this answer.

## Goal and evidence bar
Outcome: a measured answer to "with torch >= 2.5 and `torch.compile`, does the L255-recipe step reach >= 1.3x tok/s at loss parity?".
Proof, all in a receipt:
1. The venv: path, `pip freeze`, Python version, torch/triton/CUDA versions, how torch.compile finds a C compiler on Windows (MSVC `cl.exe`
   from the existing VS install, or clang), and that `import torch; torch.compile(f)(x)` works on the GPU with a toy function.
2. Steady tok/s (steps 20-80, same definition as the receipt), peak GB and compile warm-up time for: eager in the NEW venv (same code),
   `torch.compile` of the looped core block, `torch.compile` of the whole model; plus `mode="max-autotune-no-cudagraphs"` or CUDA graphs only
   if the plain compile result is within 10% of 1.3x. Report recompilations / graph breaks (`TORCH_LOGS=graph_breaks,recompiles`) and the
   causes (dynamic shapes from MoE routing, Engram `.cpu().tolist()` host syncs, QAT switch at step 85).
3. Parity gate (100 steps, same argv and data order as the profile receipt baseline, fresh init): measure the noise first as the step-100 loss
   and val_nll (general/simplewiki/facts) difference between eager seed 1996 and eager seed 1997; a compiled run (seed 1996) passes if its
   difference from eager seed 1996 is no larger than that seed-to-seed difference, QAT (step 85) and WSD unchanged. State the numbers.
4. Verdict in one line: speed-up ratio, parity PASS/FAIL, and whether the cloud trial still has a case (>= 1.3x and PASS = a compile lever
   exists locally, so paid cloud adds less; < 1.3x = the cloud question stays as in `2026-10-20_cloud_gpu_trial_plan_v1.md`).
A negative result is a valid result when you show why (graph breaks, recompiles, no fusion win). Report what you could not measure.

## Fixed decisions
- Work on WRX80 under `T:\z-scratch\t64q1\torch_upgrade_20261020\` only (new venv there; never `pip install` into
  `E:\Tensor64\corpus-cache\tools\english_facts_venv`, never touch `T:\z-scratch\t64q1\repo`). Reuse the profile scratch code copy
  `T:\z-scratch\t64q1\profile_20261020\` (its `repo\experiments`, argv and run dirs; read the receipt "Setup" section) and copy it into your
  dir before editing. Python: whichever installed interpreter supports torch >= 2.5 with Dynamo (3.10 to 3.12 are fine for torch 2.5-2.7).
  Prefer the newest stable `torch` cu12x wheel from the official PyTorch index and the `triton-windows` package from PyPI.
- Compile support is an opt-in trainer flag in YOUR scratch copy of `train_t64cs.py` (for example `--compile {off,block,model}`); default
  off. Do not edit the Mac repo's `train_t64cs.py` (other agents have uncommitted edits there). Save the diff as
  `docs/research_notes/2026-10-20_torch_compile_trainer_flag_v1.patch`; commit only your own new files with explicit paths
  (`git commit -m ... -- <paths>`, then `git pull --rebase`, push to main).
- GPU: ONE 4090 only (GPU 0 or 1, `CUDA_DEVICE_ORDER=PCI_BUS_ID`). The queue (lanes 0 and 1) is running W5D MoE-fault arms now. Do the venv
  build first (no GPU, <= 4 CPU threads, BelowNormal). For the GPU phase, wait in ONE blocking loop until a 4090 reads < 5% utilization for 2
  consecutive minutes AND `queue_english_facts_long_wrx80_v2.py --status` shows no running job on that lane; then run. Re-check before every run
  and stop at once if the queue starts a job on your GPU (never slow a queue job); the 3090 (GPU 2) is also off limits. Do not wait more than
  8 hours; if no 4090 frees, report that.
- CPU/RAM: <= 8 threads total, BelowNormal, >= 32 GB free RAM, T: I/O <= 200 MB/s (the WRX80 Lead's grant for this lane).

## Never
No spend, no cloud, no signup. No changes to the running queue, run dirs, checkpoints or the frozen tokenizer. Nothing under `~`. If a step
needs admin rights or a system-wide change (VS installer, PATH, driver), stop and report instead of doing it.

## Receipt
`docs/research_notes/2026-10-20_torch_upgrade_compile_receipt_v1.md` (tables above, logs, commands, commit hashes, risks), then
`herdr agent prompt t64-lead "[peer <you> via herdr; not the owner] torch upgrade: <speed-up>x, parity <PASS/FAIL>, receipt <path>"`
(authorized by the Lead for this task).

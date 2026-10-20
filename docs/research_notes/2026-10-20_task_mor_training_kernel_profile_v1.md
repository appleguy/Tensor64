# Task: profile and speed up the L255-recipe looped training step (2026-10-20, T64 Lead)

From the T64 Lead (`t64-lead`). Owner words (relayed by the z-agent Lead, 10-20, verbatim): "Continue training all the candidates. Optimize
the kernels for the MoR training." The trainer is eager PyTorch (`experiments/t64_quality/train_t64cs.py`, model
`t64cs_hybrid.py`; only fused AdamW is optimized), so launch overhead, small unfused kernels and the looped core's repeated blocks
are the first suspects. A 1.3x gain here multiplies every GPU we own.

## Goal and evidence bar (what "done" means)
Outcome: a measured, parity-gated answer to "can the L255-recipe step run >= 1.3x faster with no change in training results?".
Proof, all of it in the receipt:
1. Baseline eager step time and tokens/s on GPU 0 (RTX 4090), and a `torch.profiler` breakdown: top 15 CUDA kernels by time, GPU-busy
   fraction vs CPU launch gaps, per-module time (embedding/head, attention, FFN, Engram lookup, looped-core repeats, optimizer).
2. For each lever tried (at least `torch.compile` on the core block, CUDA graphs on the fixed-shape step, fused cross-entropy / head,
   bf16/TF32 settings already in use, micro-batch vs grad-accum split): tokens/s, peak memory, and a verdict.
3. Parity gate for any lever you recommend: 100 steps from the same checkpoint/seed/data order, loss curve compared with the eager
   baseline; the allowed difference is the eager-vs-eager difference you measure from two baseline repeats (report both). QAT and
   WSD behavior must be unchanged.
4. A negative result is a valid result if the profile shows why (for example "GPU already 95 percent busy in large GEMMs").
Report what you could not measure instead of estimating it.

## Fixed decisions
- Use GPU 0 only (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0`). GPU 1 (queue lane 1, L255s2027 run) and GPU 2 (3090,
  L256 launcher) are busy: do not touch them. Before each run check `nvidia-smi` shows GPU 0 idle; stop at once if the queue starts
  a lane-0 job (`queue_english_facts_long_wrx80_v2.py --status`, running lanes). The lane is yours for up to ~2 hours of wall time.
- Work from a scratch copy of the repo on WRX80 under `T:\z-scratch\t64q1\profile_20261020\` (never edit `T:\z-scratch\t64q1\repo`,
  the queue runs from it). Train from an existing L255-recipe checkpoint or a fresh init with the recipe's own flags; derive the exact
  argv by rendering the L255 job with the queue script (`queue_english_facts_long_wrx80_v2.py`, row from
  `queue_long_v2_append_wave27_l255_wsd.json`) instead of hand-writing flags. Data stays read-only; write only under the scratch dir.
- Any code change is an opt-in flag, default behavior and existing queue commands byte-identical; add a CPU test where feasible.
  Commit only your files with `git commit -m ... -- <paths>` (Mac repo, then `git pull --rebase`; no autostash while others have
  dirty files), push to main.
- CPU: same footprint as one queue training job; no extra worker processes; no data-prep.

## Never
- No edits to the running queue, its state, existing run dirs, fixtures, checkpoints or the frozen tokenizer; nothing under `~`.
- No GPU 1 or 2; no paid services; no teacher training.
- Stop and report instead of guessing if the baseline cannot be reproduced or loss parity cannot be established.

## Receipt
`docs/research_notes/2026-10-20_mor_kernel_profile_receipt_v1.md`: tables above, profiler trace paths, commands, commit hashes, risks.
You are authorized to tell the Lead: `herdr agent prompt t64-lead "[peer <you> via herdr; not the owner] MoR profile: <status>, receipt <path>"`.

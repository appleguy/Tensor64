# D640 post-training plan for step 50000 (b-913l.9; owner t64-train-sonnet)

Run state (SEQ512_SWITCH.md, 2026-11-17): seq 512, 262,144 tokens/update, step 44200 at 46.5k tok/s. Remaining 5800 steps = about 9.1 h (computed). Step 50000 ends WSD cooldown (lr 4e-5).

## Order after step 50000
1. Freeze: copy final `latest.pt` and the numbered ckpt to Vault/Tensor64-Private (model-only copy for CPU evals; never touch the live run files).
2. Checkpoint evals (b-913l.9.2): rerun `checkpoint_evals.py` (a routing, b shared KV, c fake-QAT, d position loss 0-255 vs 256-511) on the step-50000 copy, CPU only, P2 DEV slice. The step-9540 baseline is in CHECKPOINT_EVALS.md; the report adds a delta column. Also run on the last pre-seq512 checkpoint (41976) so the seq-512 effect on positions past 256 is isolated.
3. Telemetry (b-913l.9.1): telemetry keys already appeared in the live run at step 44100 (moe_expert_counts, dead-expert frac, engram touched/collision). At step 50000 read progress.jsonl and confirm engram values are not constant 1.0 and expert counts show no dead experts; close 9.1 with that readout.
4. SFT: recipe A from SFT_RECIPE_RESULT.md (assistant-only, LR 1e-4, 2 epochs), gated by the frozen PREREG two-reader check. Open blockers there: kappa 0.44 vs 0.60, seed 1997, BPB, data admission. Do not scale the chat supply until those clear. First SFT slice: seed 1996 on the step-50000 base, GPU2 only after the base run exits, with held-out BPB measured before and after.
5. Benchmarks: t64-eval-38 zero-shot pack and t64-eval-37 comparison rerun on step 50000 (router-tie handling needed first, see its RESULT).

## First slice queued
Claude Sonnet medium lane t64-eval-d640-50k: waits for step-50000 ckpt copy, runs item 2, commits report. Lane files in lanes/t64-eval-d640-50k.

# Task: optimizer pilot (lever L18c), 200 M-token confirmation, GPU 0 (2026-10-20, T64 Lead)

From the T64 Lead (`t64-lead`). Owner words (verbatim, 2026-10-20 ~13:0x): "Great, please make sure to continue working on optimizations. This is a significant win to just be calling torch.compile — any other wisdom or research on how to improve performance of our workloads? Make this a persistent, long-running part of your responsibility." Rule and arms: ledger entry "PRE-REGISTRATION, L18c 200 M-TOKEN CONFIRMATION OF THE OPTIMIZER" in `docs/research_notes/ULTRA_DECISION_LEDGER.md`; it overrides anything below if they differ. Phase B (receipt 7a5f5f1) is reviewed and recomputed: the verdict was PROMISING at 50 M tokens, with a gap that shrinks as tokens grow, so this test decides whether any of it survives at 200 M tokens. AdamW* = lr 0.002, NorMuon* = AdamW groups 0.002 with `--muon-lr-mult 2.0`, recipe-lr AdamW = 0.001.

## Do
Run six arms exactly as pre-registered, `--steps 1526` (1526 x 131,072 = 200.0 M tokens), QAT on (`--qat-start-frac 0.85`), train seeds 1997 and 2001:

| arm id | optimizer | lr | muon-lr-mult | seed |
|---|---|---:|---:|---:|
| C_normuon_s1997 | normuon | 0.002 | 2.0 | 1997 |
| C_adamw2e3_s1997 | adamw | 0.002 | n/a | 1997 |
| C_normuon_s2001 | normuon | 0.002 | 2.0 | 2001 |
| C_adamw2e3_s2001 | adamw | 0.002 | n/a | 2001 |
| C_adamw1e3_s1997 | adamw | 0.001 | n/a | 1997 |
| C_adamw1e3_s2001 | adamw | 0.001 | n/a | 2001 |

Build each argv from the matching Phase B `.command.json` (`B_normuon_s1997_q0.85`, `B_adamw_s1997_q0.85`, `B_adamw_recipe_s1997_q0.85`, and the 2001 equivalents in `T:\z-scratch\t64q1\optimizer_pilot_20261020\launcher\`) and change ONLY: `--steps 381` to `--steps 1526`, `--ckpt-every 381` to `--ckpt-every 1526`, and `--save-dir` to `T:\z-scratch\t64q1\optimizer_pilot_20261020\runs\<arm id>`. Everything else stays (same scratch trainer, same torch 2.14.1 venv, `--compile model`, `--log-every 10`, `--val-every 100`, the policy-exclusion SHA, mix, exposure caps, tokenizer, data). Same `run_one.cmd` / gate runner / post-run chain as Phase B, including `val_rescore_v1` (val seed 1996, 1,024 sequences, same GPU) after each arm and the scratch `receipt.json` glue. Run in the order of the table (it is the pre-registered order).

Before the first arm, check that the trainer accepts 1526 steps with the exposure caps (`--max-exposure 4`, `--family-max-exposure simplewiki=6,facts=6.5`): if it refuses, stop and report the exact message and the available token counts; do not change a cap.

## Setup (fixed)
- **GPU 0 only** (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0`). The other 4090 (MoE paired test, `T:\z-scratch\t64q1\moe_l7b_20261020`) and the 3090 are off limits. CPU <= 8 threads, BelowNormal. Your gate runner still requires GPU utilisation < 5 % for 2 minutes before every arm.
- Cap: 120 minutes of GPU time from your first arm start (about 15-17 min per arm). At the cap or when done write `T:\z-scratch\t64q1\l18c_done_t64lead.txt` (any content).
- **Lane request rule:** before starting arm 5 (`C_adamw1e3_s1997`) check whether `T:\z-scratch\t64q1\gpu0_wanted_t64lead.txt` exists. If it does, write the done marker (the four primary arms are finished), say so in the receipt, and stop; the two recipe-lr arms are then run later as a separate slot.
- If an arm crashes, keep the log, report it, and continue with the remaining arms unless the crash is stack-wide.

## Report (table, MEASURED-HOST-GPU, WRX80 RTX 4090, torch 2.14.1)
Same columns as the Phase B receipt per arm (final train loss, fixed-val NLL general/simplewiki/facts, peak GB, first-step seconds, non-finite count, grad-norm min/median/max) plus **in-run validation at every 100 steps (general/simplewiki/facts)** for all 15 checkpoints, because the gap-versus-step curve is the main question. Speed: report BOTH the median of the logged cumulative `tok_s` and the MARGINAL median (elapsed_k = tokens_seen_k / tok_s_k, interval rate = delta tokens / delta elapsed, median over intervals ending at steps 100-1500). Give, per seed, the fixed-val general NLL of each arm and the arithmetic NLL(NorMuon) minus NLL(AdamW 2e-3) and minus NLL(AdamW 1e-3) (nats/token), the marginal speed ratios, and the absolute difference between seeds 1997 and 2001 for each AdamW lr (f_obs200). Those are arithmetic for the table; **the verdict stays with the Lead.** Anything unexpected (NaN, per-step recompiles, a QAT-transition recompile or spike near step 1297 (85 %), a very large gradient norm) goes in plain words at the top.

## Never
No spend, cloud, signup, system-wide change or admin step. No edit of the Mac repo's trainer. No seed 2003, no verdict, no claim about N64 quality, no change to the arm list, steps, seeds or optimizer settings.

## Receipt
`docs/research_notes/2026-10-20_optimizer_pilot_gpu_c_receipt_v1.md` with the table, commands, raw file paths and a SHA list of the per-arm `final.pt` (use `zhash` on WRX80). Commit only your own files with explicit paths (`git commit -m "..." -- <paths>`), push to main, then `herdr --session claude agent prompt t64-lead "[peer <you> via herdr; not the owner] Optimizer pilot C receipt <path>, commit <hash>"` (authorized by the Lead for this task). No reply is needed.

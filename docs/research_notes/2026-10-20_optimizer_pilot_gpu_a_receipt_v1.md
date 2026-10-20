# Optimizer pilot GPU phase A1 + A2 receipt (2026-10-20)

**Evidence class:** MEASURED-HOST-GPU, WRX80 RTX 4090 physical GPU 0; torch 2.14.1+cu126, triton-windows, --compile model. These are host training/validation results, not physical N64 measurements or an N64 quality claim. Scope ends after A2; Phase B and a verdict were not run.

## Exceptions and run observations

- All eight completed training arms had **0 non-finite losses or grad norms**. No per-step recompilation/graph-break warning strings appeared in the completed console logs. Optimizer-step wall time was not separately instrumented, so the pre-registration's “over 10% of step time” check is unmeasured.
- The post-run helper selects the upper-middle tok/s sample when its even-sized step window has 26 values. The table reports the conventional median (average of the two middle values), recomputed from the same logged steps; the raw summary JSON retains the helper's upper-middle field.
- The first A1 5e-4 launch stopped at argument parsing because the dry-run manifest omitted the required policy-exclusion SHA. No training started in that attempt. Its log is preserved at T:\z-scratch\t64q1\optimizer_pilot_20261020\launcher\A1_adamw_lr0.0005.failed_attempt1.console.log; the subsequent command included the pinned SHA.
- The pinned trainer revision completed training but does not emit receipt.json, which val_rescore_v1.py requires. Scratch-only compatibility glue wrote that file using zhash and the final in-run validation fields. The scratch rescorer also needed to interpret serialized optional values "None" as absent paths for locked_eval_recipe and training_order_file. The Mac repository trainer was not edited. The subsequent fixed-set rescore and post-run summaries completed for every arm.
- A1 5e-4 had a 30.88 s first step, while later arms ranged from 4.92–6.58 s. This is consistent with cold torch.compile startup/cache warming; per-step recompilation was not observed in the logs.

## Selection and A2 comparison

Selection used only fixed-set val_nll_general at validation seed 1996, 1024 sequences, from val_rescore_v1.

- **AdamW\***: lr 0.002, general NLL 4.1041. It was best on the initial grid and sat at the upper edge, so the one registered 0.004 extension ran; its general NLL was 4.3362. The selected lr remains 0.002.
- **NorMuon\***: AdamW groups at lr 0.002 and muon-lr-mult 2.0, general NLL 3.7246. It was best on the initial grid and sat at the upper edge, so the one registered multiplier 4.0 extension ran; its general NLL was 3.7628. The selected multiplier remains 2.0.
- Informational steady-speed ratio: NorMuon* / AdamW* = 254,634.5 / 266,441.5 = **0.956**. This is not a verdict; Phase B remains for Lead review.

Production startup lines from A2_normuon_m1:

    [*] optimizer_group=decay_2d params=7208960 tensors=23
    [*] optimizer_group=decay_other params=0 tensors=0
    [*] optimizer_group=no_decay params=4205056 tensors=11
    [*] optimizer_group=engram params=100666368 tensors=8
    [*] optimizer=normuon matrix_params=7208960 matrix_tensors=23 adamw_params=104871424 adamw_tensors=19

## Per-arm measurements

In-run validation values are general / simplewiki / facts at the listed step. Fixed-val values are from the shared seed-1996, n=1024 rescore. Grad norms summarize the logged series.

| Arm | Optimizer | LR | Mult | Final train loss | Fixed val G/S/F | Median tok/s (100–350) | Peak GB | First step s | Nonfinite | Grad norm min/med/max |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| A1 AdamW 5e-4 | AdamW | 0.0005 | 1 | 3.9321 | 4.2835 / 4.0765 / 1.3677 | 222,973 | 7.12 | 30.88 | 0 | 0.546 / 1.3935 / 3.442 |
| A1 AdamW 1e-3 | AdamW | 0.001 | 1 | 3.7413 | 4.1164 / 3.8998 / 1.1127 | 272,793 | 7.12 | 4.92 | 0 | 0.428 / 1.0755 / 1.569 |
| A1 AdamW 2e-3 | AdamW | 0.002 | 1 | 3.7329 | 4.1041 / 3.8913 / 1.0613 | 266,441.5 | 7.12 | 5.34 | 0 | 0.279 / 0.7445 / 1.669 |
| A1 AdamW 4e-3 extension | AdamW | 0.004 | 1 | 3.9759 | 4.3362 / 4.1426 / 1.3171 | 260,347 | 7.12 | 6.13 | 0 | 0.185 / 0.4665 / 1.117 |
| A2 NorMuon 0.5 | NorMuon | 0.002 | 0.5 | 3.4417 | 3.8141 / 3.5885 / 0.9435 | 255,410 | 7.09 | 5.84 | 0 | 0.556 / 1.6075 / 16.799 |
| A2 NorMuon 1 | NorMuon | 0.002 | 1 | 3.3754 | 3.7547 / 3.5222 / 0.8698 | 252,714.5 | 7.09 | 6.40 | 0 | 0.377 / 1.3945 / 15.559 |
| A2 NorMuon 2 | NorMuon | 0.002 | 2 | 3.3561 | 3.7246 / 3.4954 / 0.8598 | 254,634.5 | 7.09 | 6.05 | 0 | 0.249 / 0.8735 / 10.731 |
| A2 NorMuon 4 extension | NorMuon | 0.002 | 4 | 3.3887 | 3.7628 / 3.5348 / 0.8789 | 252,318.5 | 7.09 | 6.58 | 0 | 0.212 / 0.741 / 10.533 |

| Arm | Step 100 G/S/F | Step 200 G/S/F | Step 300 G/S/F |
|---|---|---|---|
| A1 AdamW 5e-4 | 6.1329 / 5.8808 / 4.2577 | 5.0102 / 4.7890 / 2.8952 | 4.5566 / 4.3441 / 1.7861 |
| A1 AdamW 1e-3 | 5.9555 / 5.7065 / 4.0211 | 4.8701 / 4.6389 / 2.8507 | 4.4379 / 4.2236 / 1.6248 |
| A1 AdamW 2e-3 | 5.8686 / 5.6476 / 3.9292 | 4.8865 / 4.6815 / 2.8386 | 4.4365 / 4.2102 / 1.4576 |
| A1 AdamW 4e-3 extension | 6.0256 / 5.7917 / 4.0369 | 5.0785 / 4.8454 / 3.0292 | 4.6859 / 4.5075 / 2.3550 |
| A2 NorMuon 0.5 | 4.7823 / 4.5732 / 2.6371 | 4.2673 / 4.0434 / 1.6245 | 4.0226 / 3.7919 / 1.1379 |
| A2 NorMuon 1 | 4.7273 / 4.5123 / 2.5151 | 4.2205 / 3.9780 / 1.3142 | 3.9590 / 3.7037 / 0.9725 |
| A2 NorMuon 2 | 4.7848 / 4.5834 / 2.3831 | 4.1179 / 3.8878 / 1.0785 | 3.8999 / 3.6570 / 0.9443 |
| A2 NorMuon 4 extension | 4.7418 / 4.5127 / 1.6847 | 4.1451 / 3.8977 / 1.0600 | 3.9395 / 3.7100 / 0.9637 |

## Commands and raw artifacts

All arms used seed 1996, 381 steps, batch 64, sequence 256, grad accumulation 8, WSD cooldown 0.1, warmup 20, weight decay 0.1, Engram lr multiplier 5, mix general=0.78,simplewiki=0.06,facts=0.16, qat-start-frac 1.0, compile model, and policy-exclusion SHA 0e5034d4eb22bebba6402d86c191d6e85164ba74286132ab3826ff72c586fdac. Each arm's exact argv is in its launcher command JSON; the corresponding .cmd calls vcvars64, pins CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=0, sets CPU thread caps to 8 and the Inductor/Triton caches, then trains, writes the scratch compatibility receipt, runs val_rescore_v1.py with val-seed 1996, val-seqs 1024, batch-size 16, and runs optimizer_pilot_postrun.py. The gate runner confirmed GPU-0 utilization below 5% at 13 samples spaced 10 seconds apart before each training arm; each trainer process was set to BelowNormal.

Scratch root: T:\z-scratch\t64q1\optimizer_pilot_20261020\

For each <id> below, the raw checkpoint is runs\<id>\final.pt; command and exact argv are in launcher\<id>.command.json, full console output in launcher\<id>.console.log, fixed-val output in launcher\<id>.val_rescore_v1.json, and post-run output in launcher\<id>.summary.json.

| Arm | Run directory | SHA-256 of final.pt (zhash) |
|---|---|---|
| A1 AdamW 5e-4 | T:\z-scratch\t64q1\optimizer_pilot_20261020\runs\A1_adamw_lr0.0005 | 7fc4e5d1631680b0270310e7bb2a83dd74defdd232472b12d00e66897a1afa20 |
| A1 AdamW 1e-3 | T:\z-scratch\t64q1\optimizer_pilot_20261020\runs\A1_adamw_lr0.001 | 143d6b668c4a14ce49e200387d0a356499bd4835801b3366968166ea5b1070c3 |
| A1 AdamW 2e-3 | T:\z-scratch\t64q1\optimizer_pilot_20261020\runs\A1_adamw_lr0.002 | d8e2521179342082891fc5bb23c9f9ab497f30b1712f2b83a8db081b64efd62a |
| A1 AdamW 4e-3 extension | T:\z-scratch\t64q1\optimizer_pilot_20261020\runs\A1_adamw_edge_lr0.004 | f91f3187ab0747c6df7bd3a17be77c66ec6f18f75ba38fb20c3a365dbd0b5cdf |
| A2 NorMuon 0.5 | T:\z-scratch\t64q1\optimizer_pilot_20261020\runs\A2_normuon_m0.5 | d7dae8e07492fe3f867d1ffd0e94a5a87e875d1dfe24caccc42c3cdb85384181 |
| A2 NorMuon 1 | T:\z-scratch\t64q1\optimizer_pilot_20261020\runs\A2_normuon_m1 | d67bf88ba60293863cc4beb1156e014b46bb61ccd0f2405b36d919df10353b8c |
| A2 NorMuon 2 | T:\z-scratch\t64q1\optimizer_pilot_20261020\runs\A2_normuon_m2 | ea855601cb5acccac0b1b4c6d93b2b0dbad61372766c0796c2bfc29c61fa9a33 |
| A2 NorMuon 4 extension | T:\z-scratch\t64q1\optimizer_pilot_20261020\runs\A2_normuon_edge_m4 | 7259567ddcf429d76a735b0ddcc8457ef1d51c8c629f8cb3519d724db867c722 |

Plan/result JSON files are launcher\A1.plan.json, launcher\A1.extension.plan.json, launcher\A1.results.json, launcher\A2.plan.json, launcher\A2.extension.plan.json, and launcher\A2.results.json. The required GPU-free wait observed GPU 0 at 3:00:32 PM PDT; the 100-minute cap was 4:40:32 PM PDT. After the final A2 extension and rescore, T:\z-scratch\t64q1\pilot_release_t64lead.txt was written to return the queue slot.

The optimizer patch SHA was verified with zhash as 3cfd34acae10fcb2fabc63e3484b59a3e1d7fc87d8c9e60e985e487d4acd4a3e. No Phase B arm or verdict was run.

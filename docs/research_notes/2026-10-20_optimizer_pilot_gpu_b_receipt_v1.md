# Optimizer pilot — GPU phase B receipt

**Evidence class:** MEASURED-HOST-GPU (WRX80 RTX 4090, physical GPU 0; PyTorch 2.14.1). This is host training/validation evidence, not physical N64 evidence. **No verdict is made here; the Lead applies the preregistered rule.** Seed 2003 was not run.

## Run and anomalies

- Registered 10-arm Phase B completed on 2026-10-20. First arm process started 16:06:49 PDT; the last arm and validation chain completed at 17:08:48 PDT, within the 100-minute cap. Completion marker: `T:\z-scratch\t64q1\pilot_b_done_t64lead.txt`.
- All arms used the scratch trainer and PyTorch 2.14.1 venv, `--compile model`, 381 steps, GPU 0 (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0`), eight CPU threads, BelowNormal process priority, and the per-arm <5% GPU-utilization gate for two minutes. Fixed validation rescored each final checkpoint with seed 1996, 1,024 sequences, same GPU.
- No NaN/non-finite events (all counts zero) or recompile/graph-break messages matched in the arm console logs. QAT-on arms first logged `qat=true` at step 330 (the 85% transition is between logged 10-step records); no transition-time compile message was present. Peak gradient norm reached 19.569 (recipe-lr seed 2001), with no non-finite gradients. Optimizer-step share was not separately profiled.
- Throughput reports both the historical cumulative median and the requested marginal median. Marginal calculation: `elapsed_k=tokens_seen_k/tok_s_k`; each interval rate is `delta(tokens_seen)/delta(elapsed)` for intervals ending at steps 100, 110, …, 350 (26 intervals); median over those rates.

## Per-arm results

Fixed-val and in-run NLL entries are ordered `general / simplewiki / facts`. In-run entries are ordered steps `100; 200; 300`; each step shows `general / simplewiki / facts`. Speeds are tokens/s.

| Arm | Final train loss | Fixed-val NLL G/S/F | In-run NLL at 100; 200; 300 (G/S/F) |
|---|---:|---|---|
| B_adamw_s1997_q0.85 | 3.6596 | 4.1452 / 3.9280 / 1.0880 | 5.8240 / 5.6782 / 4.0491; 4.8832 / 4.7837 / 3.0209; 4.4740 / 4.3095 / 1.4913 |
| B_normuon_s1997_q0.85 | 3.3248 | 3.7717 / 3.5398 / 0.8772 | 4.7593 / 4.6098 / 2.4316; 4.1161 / 3.9212 / 1.0295; 3.8962 / 3.6894 / 0.8974 |
| B_adamw_s2001_q0.85 | 3.6161 | 4.2007 / 3.9897 / 1.1980 | 6.0686 / 5.8288 / 4.2338; 5.0936 / 4.7880 / 3.1570; 4.5970 / 4.2870 / 2.0014 |
| B_normuon_s2001_q0.85 | 3.2015 | 3.7724 / 3.5392 / 0.8704 | 4.8310 / 4.5298 / 2.5532; 4.1815 / 3.8554 / 1.1112; 3.9465 / 3.6361 / 0.9404 |
| B_adamw_s1997_q1 | 3.6231 | 4.1200 / 3.8985 / 1.0626 | 5.8331 / 5.6884 / 4.0709; 4.8745 / 4.7777 / 2.9971; 4.4550 / 4.2569 / 1.3878 |
| B_normuon_s1997_q1 | 3.2759 | 3.7308 / 3.4956 / 0.8618 | 4.7453 / 4.5934 / 2.4395; 4.1115 / 3.9246 / 1.0226; 3.8894 / 3.6968 / 0.8891 |
| B_adamw_s2001_q1 | 3.6281 | 4.2137 / 3.9967 / 1.1729 | 6.1057 / 5.8699 / 4.2772; 5.1369 / 4.8428 / 3.1879; 4.6424 / 4.3200 / 1.9402 |
| B_normuon_s2001_q1 | 3.1705 | 3.7344 / 3.5040 / 0.8540 | 4.8360 / 4.5301 / 2.5361; 4.1850 / 3.8695 / 1.1114; 3.9351 / 3.6114 / 0.9476 |
| B_adamw_recipe_s1997_q0.85 | 3.6260 | 4.1131 / 3.8852 / 1.0513 | 5.8328 / 5.6681 / 4.0631; 4.8457 / 4.7170 / 2.7856; 4.3587 / 4.1401 / 1.2273 |
| B_adamw_recipe_s2001_q0.85 | 3.5879 | 4.1831 / 3.9600 / 1.1587 | 6.0243 / 5.7724 / 4.1942; 5.0113 / 4.7127 / 3.0552; 4.5543 / 4.2345 / 1.7756 |

| Arm | Cumulative median tok/s (100–350) | Marginal median tok/s (100–350) | Peak GB | First-step s | Non-finite | Grad norm min / median / max |
|---|---:|---:|---:|---:|---:|---|
| B_adamw_s1997_q0.85 | 258,709 | 276,868 | 7.12 | 5.96 | 0 | 0.259 / 0.700 / 1.388 |
| B_normuon_s1997_q0.85 | 250,479 | 271,198 | 7.61 | 6.68 | 0 | 0.283 / 0.853 / 14.960 |
| B_adamw_s2001_q0.85 | 258,326 | 276,267 | 7.64 | 6.51 | 0 | 0.329 / 0.794 / 5.154 |
| B_normuon_s2001_q0.85 | 267,750 | 279,393 | 7.61 | 5.14 | 0 | 0.291 / 0.970 / 16.141 |
| B_adamw_s1997_q1 | 271,054 | 279,417 | 7.12 | 4.30 | 0 | 0.240 / 0.623 / 1.470 |
| B_normuon_s1997_q1 | 266,552 | 278,244 | 7.09 | 5.86 | 0 | 0.237 / 0.899 / 14.960 |
| B_adamw_s2001_q1 | 253,980 | 269,347 | 7.12 | 6.86 | 0 | 0.298 / 0.732 / 2.713 |
| B_normuon_s2001_q1 | 239,712 | 257,771 | 7.09 | 7.52 | 0 | 0.219 / 0.918 / 16.141 |
| B_adamw_recipe_s1997_q0.85 | 255,873 | 276,939 | 7.64 | 7.25 | 0 | 0.521 / 1.044 / 5.550 |
| B_adamw_recipe_s2001_q0.85 | 257,596 | 279,452 | 7.64 | 7.38 | 0 | 0.478 / 1.102 / 19.569 |

## Registered comparisons (derived; no verdict)

| Seed | QAT | NorMuon* − AdamW* fixed general NLL (nats/token) | Marginal speed ratio NorMuon* / AdamW* |
|---:|---|---:|---:|
| 1997 | on | -0.3735 | 0.9795 |
| 1997 | off | -0.3892 | 0.9958 |
| 2001 | on | -0.4283 | 1.0113 |
| 2001 | off | -0.4793 | 0.9570 |

AdamW* QAT-on seed difference `f_obs = |NLL(1997) − NLL(2001)|`: **0.0555 nats/token**.

## Commands and raw evidence

Dry-run/registered argv generation used:

```text
python scripts/optimizer_pilot_dryrun.py B --a1-result T:\z-scratch\t64q1\optimizer_pilot_20261020\launcher\A1.results.json --a2-result T:\z-scratch\t64q1\optimizer_pilot_20261020\launcher\A2.results.json --json
python make_commands.py T:\z-scratch\t64q1\optimizer_pilot_20261020\launcher\B.dryrun.json 0
```

The generated per-arm `.cmd` files were run through `gate_run.ps1` in this order (each exact argv and SHA-256 are recorded in the sibling `.command.json`):

1. `B_adamw_s1997_q0.85`; `B_normuon_s1997_q0.85`
2. `B_adamw_s2001_q0.85`; `B_normuon_s2001_q0.85`
3. `B_adamw_s1997_q1`; `B_normuon_s1997_q1`
4. `B_adamw_s2001_q1`; `B_normuon_s2001_q1`
5. `B_adamw_recipe_s1997_q0.85`; `B_adamw_recipe_s2001_q0.85`

For every arm, raw evidence is under `T:\z-scratch\t64q1\optimizer_pilot_20261020\`: `runs/<arm>/progress.jsonl`, `runs/<arm>/final.pt`, `runs/<arm>/receipt.json`; and `launcher/<arm>.cmd`, `.command.json`, `.console.log`, `.val_rescore_v1.json`, `.summary.json`. Aggregate arithmetic is in `launcher/B.results.json`; the registered dry-run is `launcher/B.dryrun.json`. A1/A2 source results are `launcher/A1.results.json` and `launcher/A2.results.json`.

## Final checkpoint SHA-256

| Arm | `final.pt` SHA-256 |
|---|---|
| B_adamw_s1997_q0.85 | `b73d16a35405c6e3f73e3dd62fd5a4a987c77810b7462176d4dbd8bdf27b2b4a` |
| B_normuon_s1997_q0.85 | `b9bc2dbad94c8b3e7729348676a40a89dff05408ef820a16c105f7cf8a78c1b1` |
| B_adamw_s2001_q0.85 | `58f5f6c922b1ed5f86ec7e190bf8879012f83cefe4cf9d4634da881f5a57fdb9` |
| B_normuon_s2001_q0.85 | `635f1da0718d184edd6b40232b8bc80f2dfe630f31224dc15ceec2b56e26e2e6` |
| B_adamw_s1997_q1 | `9d2a277addb8ce9de7617f8543232c0c30c874de9072fd9205647057c80efd72` |
| B_normuon_s1997_q1 | `8d47486a07e870aee95012bea624079d6d7d7eb987f891434189c70358f3694e` |
| B_adamw_s2001_q1 | `b0f9dc8037334db3a9507523126f0b1f8c0d80cd94c9e269e9030fc9bd2316cc` |
| B_normuon_s2001_q1 | `cf43b696b2a82c6e8eabd9c28d635f3582ad5d1380e3b493d64d9c335b18ac60` |
| B_adamw_recipe_s1997_q0.85 | `4211d0d274a02800fbba026514003c633166ab82ee57ed02fa7b0b51327c9469` |
| B_adamw_recipe_s2001_q0.85 | `3dbe779f7b97e344c55c1d9dac5f94ba757094410c58db5497ba4650b1dd7964` |

Hashes were computed with WRX80 `zhash` against each completed `final.pt`; they match the scratch receipt SHA entries printed by the per-arm postrun chain.

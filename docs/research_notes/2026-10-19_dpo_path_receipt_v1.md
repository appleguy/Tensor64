# DPO path receipt (2026-10-19)

## Outcome

Implemented a verified IFEval pass@k diagnostic, a decontaminated on-policy miner, a teacher-pair converter, a summed-response-token DPO trainer with the SFT QAT path, and queue support for `dpo` train rows. Nothing was deployed to WRX80, and no queue state or wave JSON was edited.

Implementation commit: `dfabfc7` (`Add Tensor64 DPO training path`). This receipt is finalized in a follow-up commit; the required zd result file records both commit hashes.

The requested `git pull --rebase --autostash` was skipped because local `main` and `origin/main` were both `36e03c750c357f0d3b9191977dc9838f68e207b0`. The checkout also contained another agent's dirty cursor and untracked SFT receipt/wave JSON; autostash could disturb that work. The main-only guard passed before committing.

## Checks

- `python3 -m py_compile` for all seven changed/added Python modules: passed.
- `nice -n 10 /opt/anaconda3/bin/python3 -m pytest -q experiments/t64_quality/test_dpo_path_v1.py experiments/t64_quality/test_queue_long_v2_append.py`: **28 passed**.
- `git diff --check` and staged `git diff --cached --check`: passed.
- SHA-256 was checked with `zhash`; the copied L97k checkpoint matched its receipt (`52311503ef81337d27b4655894639da347debbc23c93da4008fd4ee5b1e1750b`), and each trainer final checkpoint matched its receipt.

## CPU smoke results

The owner authorized the requested Mac CPU smoke through the selector. Runs were `nice -n 10`, serialized, on CPU; no MPS/GPU or WRX80 compute was used.

**On-policy miner:** seed `20261020`, 50 prompts (constraint-count mix 20/20/10), k=4, 200 samples, 96-token cap, 289.26 s, **0.6914 samples/s**, 7 pairs from 6 prompts (14% pair yield). Pass@1/pass@k by 1/2/3 constraints were 0.40/0.50, 0.10/0.15, and 0.10/0.10. Twelve length-stopped and one math-policy sample were excluded. Pair file SHA: `a178b479326fccfebcbe99387712881341164d6f1755b4777126e9609c689711`.

The miner produced seven unique pairs. For the 20-step CPU trainer smoke only, those rows were cycled to 20 training examples; this smoke does not estimate full-run quality. Initial and final metrics were loss `0.69315 → 0.00299`, reward accuracy `0.0 → 1.0`, reward margin `0.0 → 5.8124`. Steps 2, 5, 10, 15 and 20 had losses `0.68437`, `0.65606`, `0.02048`, `0.11159`, `0.00299`; reward accuracy was `1.0` at each. Final checkpoint SHA: `a3c258d757ca06a26c243b2b1f5adeaa6ea3a1ad57b0e6b52d07304dc6b67e34`; receipt SHA: `3a2f14f26c611231c7ae503203588bacbdef0d4255eb1518cd3f89647190382d`.

**Teacher-pair trainer:** used a 200-row subset from the converted pairs, batch size 10, 20 steps (all 200 rows seen). Loss fell `0.69315 → 0.52205`; reward accuracy rose `0.0 → 1.0` and exceeded 0.5 from step 2. Steps 2, 5, 10, 15 and 20 had losses `0.69101`, `0.65778`, `0.64945`, `0.54085`, `0.52205`; reward accuracy was `0.60`, `0.90`, `0.70`, `1.0`, `1.0`. Final checkpoint SHA: `5f52d797e451e8114c616120fffdf801c3a61b0d6f0cf60b388a5d5a80218ba9`; receipt SHA: `4ba656895fad5cb1e01fb4efa18078567a50148bd8f561accc0cf6fdb8864088`.

Both trainers saved quarter-epoch checkpoints at steps 5, 10 and 15, plus `final.pt`, `dpo_receipt.json` and `receipt.json`. The queue integration checks base-checkpoint receipt SHA and pair SHA before launch, then validates the final checkpoint SHA, base/pairs hashes and QAT receipt before returning the queue receipt.

## Teacher-pair conversion

Source: 15,190 verified teacher pairs; **14,320 kept**, **870 dropped** as `response_over_cap` (96-token cap, drop rather than truncate). No other drop reason occurred. Source SHA `40a7ab369c40cecc96f1a6cf535124df623cc830351a6f5bd0072e7bab4f9adc`; converted file SHA `f2a51fce11cf05ebe46eae647736ff0cd539c822a2f59b4c6060cd4397ed1cc0`; tokenizer SHA `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`.

## Queue JSON examples

These are exact, SHA-pinned examples for the tested off-policy and on-policy files. The pair files are on the Mac private volume and were **not copied to WRX80**. Before queue use, stage identical bytes at the shown `T:` paths and replace `<WAVE31_SFT_JOB_ID>` with the registered SFT job id. No queue rows were appended.

Off-policy teacher pairs:

```json
{
  "id": "DPO_OFF_IFC1",
  "dpo": {
    "base": "<WAVE31_SFT_JOB_ID>",
    "pairs": "T:\\z-scratch\\t64q1\\dpo_smoke_20261019\\teacher_pairs_15190.jsonl",
    "pairs_sha256": "f2a51fce11cf05ebe46eae647736ff0cd539c822a2f59b4c6060cd4397ed1cc0",
    "beta": 0.1,
    "lr": 5e-6,
    "epochs": 1.0,
    "batch_size": 8,
    "warmup": 100
  }
}
```

On-policy smoke pairs (the final 10,000-prompt mining run will need its own resulting path and SHA):

```json
{
  "id": "DPO_ON_DPO1_SMOKE",
  "dpo": {
    "base": "<WAVE31_SFT_JOB_ID>",
    "pairs": "T:\\z-scratch\\t64q1\\dpo_smoke_20261019\\onpolicy_smoke\\pairs.jsonl",
    "pairs_sha256": "a178b479326fccfebcbe99387712881341164d6f1755b4777126e9609c689711",
    "beta": 0.1,
    "lr": 5e-6,
    "epochs": 1.0,
    "batch_size": 8,
    "warmup": 100
  }
}
```

## Upstream-first note

Checked the official Hugging Face TRL DPOTrainer documentation on 2026-10-19: [TRL DPO Trainer](https://github.com/huggingface/trl/blob/main/docs/source/dpo_trainer.md). TRL provides the standard DPO objective, but its `DPOTrainer` uses Transformers model/data conventions. It does not directly preserve Tensor64's custom `t64cs_hybrid` architecture, fake-quant QAT path, and receipt/queue contracts, so this implementation uses the standard objective in a small PyTorch trainer and reuses Tensor64's own model and QAT code.

## IFEval pass@k table

The diagnostic rescored each receipt exactly (abort-on-mismatch), pooled the lite/ext fixtures, and used 10,000 prompt-bootstrap resamples with seed `20261019`. The table contains prompt-strict and instruction-strict mean pass@1, pass@5, ratios and prompt-bootstrap 95% CIs.

| Fixture | Arm | Seeds | Prompts | Prompt pass@1 | Prompt pass@5 | Ratio | Instruction pass@1 | Instruction pass@5 | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lite | L97g | 5 | 120 | 0.0533 [0.0250, 0.0850] | 0.1333 [0.0750, 0.2000] | 2.5000 [1.7857, 3.8636] | 0.2277 [0.1878, 0.2685] | 0.4286 [0.3684, 0.4878] | 1.8819 [1.7077, 2.0946] |
| ext | L97g | 5 | 197 | 0.1614 [0.1218, 0.2030] | 0.3401 [0.2741, 0.4061] | 2.1069 [1.8182, 2.4825] | 0.1787 [0.1410, 0.2180] | 0.3796 [0.3190, 0.4408] | 2.1244 [1.8721, 2.4503] |
| pooled | L97g | 5 | 317 | 0.1205 [0.0940, 0.1502] | 0.2618 [0.2145, 0.3123] | 2.1728 [1.9000, 2.5325] | 0.2044 [0.1765, 0.2330] | 0.4053 [0.3629, 0.4488] | 1.9828 [1.8302, 2.1622] |
| lite | L97i | 5 | 120 | 0.0650 [0.0383, 0.0934] | 0.2000 [0.1333, 0.2750] | 3.0769 [2.4038, 4.0323] | 0.2563 [0.2172, 0.2952] | 0.5042 [0.4463, 0.5604] | 1.9672 [1.7857, 2.1937] |
| ext | L97i | 5 | 197 | 0.2071 [0.1635, 0.2518] | 0.3756 [0.3096, 0.4416] | 1.8137 [1.6190, 2.0571] | 0.2435 [0.2000, 0.2865] | 0.4167 [0.3532, 0.4804] | 1.7110 [1.5574, 1.9004] |
| pooled | L97i | 5 | 317 | 0.1533 [0.1230, 0.1855] | 0.3091 [0.2587, 0.3596] | 2.0165 [1.8085, 2.2727] | 0.2502 [0.2207, 0.2795] | 0.4626 [0.4196, 0.5055] | 1.8486 [1.7261, 1.9903] |
| lite | L97j | 5 | 120 | 0.0867 [0.0533, 0.1250] | 0.2083 [0.1417, 0.2833] | 2.4038 [1.9318, 3.0769] | 0.2630 [0.2209, 0.3075] | 0.5042 [0.4397, 0.5690] | 1.9169 [1.7291, 2.1453] |
| ext | L97j | 5 | 197 | 0.2213 [0.1787, 0.2660] | 0.4010 [0.3350, 0.4670] | 1.8119 [1.6398, 2.0250] | 0.2481 [0.2077, 0.2889] | 0.4398 [0.3767, 0.5023] | 1.7724 [1.6279, 1.9467] |
| pooled | L97j | 5 | 317 | 0.1703 [0.1401, 0.2025] | 0.3281 [0.2776, 0.3785] | 1.9259 [1.7556, 2.1296] | 0.2559 [0.2263, 0.2861] | 0.4736 [0.4268, 0.5177] | 1.8503 [1.7275, 1.9901] |
| lite | L97k | 5 | 120 | 0.0917 [0.0550, 0.1333] | 0.2167 [0.1417, 0.2917] | 2.3636 [1.8750, 3.1250] | 0.2622 [0.2186, 0.3069] | 0.4706 [0.4118, 0.5311] | 1.7949 [1.6216, 2.0070] |
| ext | L97k | 5 | 197 | 0.1797 [0.1401, 0.2213] | 0.3553 [0.2893, 0.4213] | 1.9774 [1.7500, 2.2611] | 0.2139 [0.1751, 0.2537] | 0.3981 [0.3364, 0.4593] | 1.8615 [1.6809, 2.0773] |
| pooled | L97k | 5 | 317 | 0.1464 [0.1174, 0.1767] | 0.3028 [0.2524, 0.3533] | 2.0690 [1.8519, 2.3370] | 0.2392 [0.2088, 0.2691] | 0.4361 [0.3937, 0.4784] | 1.8232 [1.6929, 1.9739] |
| lite | L97l | 5 | 120 | 0.0633 [0.0317, 0.1017] | 0.1250 [0.0667, 0.1833] | 1.9737 [1.5000, 2.7500] | 0.2210 [0.1831, 0.2606] | 0.4412 [0.3833, 0.5000] | 1.9962 [1.7829, 2.2629] |
| ext | L97l | 5 | 197 | 0.1726 [0.1330, 0.2132] | 0.3299 [0.2640, 0.3959] | 1.9118 [1.6919, 2.1942] | 0.1944 [0.1550, 0.2347] | 0.3704 [0.3091, 0.4306] | 1.9048 [1.7088, 2.1505] |
| pooled | L97l | 5 | 317 | 0.1312 [0.1035, 0.1609] | 0.2524 [0.2050, 0.3028] | 1.9231 [1.7176, 2.1762] | 0.2084 [0.1811, 0.2371] | 0.4075 [0.3644, 0.4501] | 1.9556 [1.8004, 2.1346] |
| lite | L231 | 5 | 120 | 0.0450 [0.0183, 0.0767] | 0.1083 [0.0583, 0.1667] | 2.4074 [1.7073, 3.8466] | 0.1950 [0.1560, 0.2354] | 0.3908 [0.3333, 0.4464] | 2.0043 [1.7904, 2.2749] |
| ext | L231 | 5 | 197 | 0.1107 [0.0812, 0.1421] | 0.2741 [0.2132, 0.3350] | 2.4771 [2.1429, 2.9114] | 0.1222 [0.0950, 0.1516] | 0.3194 [0.2615, 0.3761] | 2.6136 [2.2973, 3.0102] |
| pooled | L231 | 5 | 317 | 0.0858 [0.0650, 0.1085] | 0.2114 [0.1672, 0.2587] | 2.4632 [2.1429, 2.8689] | 0.1604 [0.1358, 0.1862] | 0.3568 [0.3160, 0.3983] | 2.2253 [2.0370, 2.4558] |
| lite | L255 | 5 | 120 | 0.0450 [0.0200, 0.0750] | 0.1083 [0.0583, 0.1667] | 2.4074 [1.7391, 3.6842] | 0.1807 [0.1420, 0.2214] | 0.3403 [0.2803, 0.4008] | 1.8837 [1.6960, 2.1320] |
| ext | L255 | 5 | 197 | 0.1157 [0.0853, 0.1492] | 0.2944 [0.2284, 0.3604] | 2.5439 [2.1605, 3.0337] | 0.1278 [0.0981, 0.1598] | 0.3241 [0.2609, 0.3881] | 2.5362 [2.2000, 2.9458] |
| pooled | L255 | 5 | 317 | 0.0890 [0.0675, 0.1123] | 0.2240 [0.1798, 0.2681] | 2.5177 [2.1779, 2.9452] | 0.1555 [0.1302, 0.1819] | 0.3326 [0.2888, 0.3753] | 2.1388 [1.9529, 2.3576] |

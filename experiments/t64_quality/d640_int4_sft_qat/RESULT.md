# D640 SFT INT4 QAT quality review

**MEASURED-PHYS — quality BPB only; CPU review_pack comparison.** QAT candidate versus its unquantized SFT source:

| Set | N | SFT BPB | INT4 QAT BPB | Relative change |
|---|---:|---:|---:|---:|
| heldout200 | 200 | 1.51098082845439 | 1.3790138673778156 | -8.7339% |
| fixed95 | 95 | 1.8258867970896342 | 1.6370979448332341 | -10.3396% |

QAT: SFT `final.pt` SHA256 `a06bc844b27cb6dcc3fb5ab2f26747457699ff93d19cc52d4aeb2f30bf1829b1`; 1200 steps, lr `1e-4`, seq512, batch16, GA32, coalesce1, all tensors Q15 INT4 (`--qat-bits 4`, no hot INT3); final train loss 2.7803 and validation NLL 2.7806. Exported with `review_pack/export_ckpt.py` and scored using the CPU `cond_gap_nll` review path.

Checkpoint: `/Volumes/Vault/Tensor64/d640-int4-sft-qat/final.pt`, SHA256 `200d5d78061e7658205d11c4be33a5e9926ae38fe5aeee0cde2ef098e8d882d4`; `SHA256SUMS` accompanies it. Tokenizer SHA256 `27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611`.

Exact host sampler inputs (SHA256): fixed95 `1e8b5f752c862b684f54eb37da274188d140510c8f7172f2f6692bb616428a13`; heldout200 IDs `050003669fcecf7a947e05330e8450e6f4cecfd124917cb8dc626c1dea68ee36`; panel391 IDs `62a96f1343b60be094001cbd48970f088741c0ec2bd2207b980b6b0d55715a4c`.

Unquantized control queued as GPU2 item 04 after active queue item 03: 1200 steps from the same SFT checkpoint, seed1996, data mix, LR1e-4/WSD, seq512, batch16, GA32, coalesce1; `qat_start_frac=1.01` ensures QAT never starts. CPU watcher reuses the exact sampler bytes above and will report SFT vs INT4-QAT vs extra-trained-unquantized BPB; status pending at 2026-11-17T17:39Z.

## Unquantized extra-training control (MEASURED-PHYS; quality BPB only)
Queue item 04 completed rc=0: 1200 steps from the SFT checkpoint, seed1996, same mix/data, LR1e-4/WSD, seq512, batch16, GA32, coalesce1; `qat_start_frac=1.01` kept QAT disabled throughout. Full-precision checkpoint: `/Volumes/Vault/Tensor64/d640-sft-unquant-control/final.pt`, SHA256 `43a671945bf554781549133f33b0c8db7fc023547058db49a491f05137f442b2` (`SHA256SUMS` present).

| Set | N | SFT BPB | INT4 QAT BPB | Unquantized +1200 BPB | Extra-training vs SFT | INT4 vs unquantized control |
|---|---:|---:|---:|---:|---:|---:|
| heldout200 | 200 | 1.51098082845439 | 1.3790138673778156 | 1.365022115386887 | -9.6599% | +1.0250% |
| fixed95 | 95 | 1.8258867970896342 | 1.6370979448332341 | 1.628487984310079 | -10.8111% | +0.5287% |

Scored full precision with QAT disabled using review_pack `cond_gap_nll`; SFT export was shared RoPE context only. Exact sampler SHA256: fixed95 `1e8b5f752c862b684f54eb37da274188d140510c8f7172f2f6692bb616428a13`, heldout200 IDs `050003669fcecf7a947e05330e8450e6f4cecfd124917cb8dc626c1dea68ee36`, panel391 IDs `62a96f1343b60be094001cbd48970f088741c0ec2bd2207b980b6b0d55715a4c`; tokenizer SHA256 `27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611`.

## Selective INT3 retry queued
The initial 1200-step candidate (QAT active from step 0) missed the heldout gate by 1.648%. To delay quantization adaptation until training has progressed, queued a distinct run from the verified D640 step-50000 base (`1676a867c0a584d5a9dcdfd75be67256a593285b1c7b0d113405cd4803529477`), 1200 steps with otherwise matching data/seed/LR/optimizer settings and `--qat-start-frac 0.5` (47 census tensors INT3, remaining tensors Q15 INT4). GPU2 queue item `/srv/wNVM/AI_Agent_Runtime/t64-gpu2-queue/05-int3-delayed-qstart.sh`; output `/srv/wNVM/AI_Agent_Runtime/t64-d640-int3-qat-q50-run`. It will run after the current fallback shard; CPU scoring against paired INT4 remains pending.

## 2026-11-17T19:57Z delayed selective-INT3 run progress
Queue item 05 is running from the verified step-50000 base in /srv/wNVM/AI_Agent_Runtime/t64-d640-int3-qat-q50-run. At step175/1200: qat=false (scheduled start step600), loss2.8993, lr1e-4, 59,362 tok/s, elapsed773s; validation not reached. GPU2 only. CPU scoring watcher is armed for completion.

## 2026-11-17T20:02Z delayed selective-INT3 progress
GPU2 run q50 reached step250/1200 with qat=false as scheduled before step600; loss2.706, lr1e-4, 57,651 tok/s, elapsed1,137s. Checkpoint ckpt_step_200.pt is present; QAT candidate final and CPU BPB review remain pending.

## 2026-11-17T20:47Z delayed selective-INT3 step800
Selective QAT is active; at step800/1200 validation NLL is 2.7925, loss2.7708, lr1e-4, tok/s57,046, elapsed3,676s; checkpoint ckpt_step_800.pt is present. The run stays on WRX80 GPU2 only. Paired CPU review remains armed and pending.

## 2026-11-17T21:21Z delayed selective-INT3 run complete
Queue item05 finished cleanly at 1200 steps (QAT enabled at step600, 47 census tensors INT3/rest Q15 INT4): loss2.7706, validation NLL2.7761 for all validation sets, 314,572,800 tokens, 0 nonfinite, elapsed5,501.55s, 57,179 tok/s. Checkpoints: steps200/400/600/800/1000 and final.pt. Vault checkpoint /Volumes/Vault/Tensor64/d640-int3-qat-q50/final.pt, SHA256 5dab9ac97e3e1ac971667815d22500a98f8316299686c928fb4b92bfdd60d434; SHA256SUMS present. CPU paired score watcher has copied/verified the checkpoint; scoring/export pending.

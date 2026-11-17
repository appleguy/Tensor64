# D640 seq_len 512 switch (b-913l.9.3)

## 1. Resume command diff (WRX80)
Only two flags change; everything else in run_d640.sh stays the same.
```
--seq-len 256   ->  --seq-len 512
--grad-accum 32 ->  --grad-accum 16
(unchanged: --batch-size 16 --perf-coalesce 2 --lr 0.0004 --lr-schedule wsd --wsd-cooldown-frac 0.15 --steps 50000 --warmup 100 ...)
```
Tokens per update stay 16*512*16 = 131,072 (was 16*256*32). Resume from latest.pt (model-only ckpt_step_*.pt cannot restore optimizer/scheduler).
No trainer code change is needed: model max_seq_len is already 512 (`runtime_max_seq_len = max(512, seq_len)`), the MixtureSampler draws random windows (no positional cursor), and the resume checks cover lr_schedule/wsd_cooldown_frac/arch only, not seq_len/batch/accum.

CPU check (copy of latest.prev.pt, step 17725, 20 steps, same 1024 tok/update both ways):
- seq 256 x batch 4: mean loss 3.216, tok/s ~420, grad_norm 1.91
- seq 512 x batch 2: mean loss 3.247, tok/s ~337, grad_norm 2.22, expert_drop_frac 0.013 vs 0.005
- Resume at 17725 restored optimizer step, lr 4e-4, tokens_seen continuing. No shape errors. Loss is continuous (+0.03, within noise; different sampler draws).

## 2. Step to apply
WSD, 50000 steps, cooldown frac 0.15: cooldown start = 0.85 * 50000 = 42500 (checked with `lr_at`: lr is 4e-4 at 42500, 3.99952e-4 at 42501, 3.76e-4 at 43000, 4.0e-5 at 49999).
Stop the run and resume at the first latest.pt at or just after step 42500. Nearest numbered checkpoints are 41976 and 43884 (multiples of 1908) but they are model-only. The schedule is step-based, so a resume a few hundred steps late is harmless.

## 3. Expected tok/s change
CPU: seq 512 is about 20% slower at equal tokens per update (337 vs 420 tok/s, steps 6-20, noisy, 1 box). Attention cost grows with seq_len and the CPU run is small-batch. Not measurable for the WRX80 GPU from here: expect a smaller penalty, but treat as unknown.

## Risks
- With perf-coalesce 2 each forward is 32x512 = 16384 tokens (2x before): 2x activation memory, 2x MoE capacity base (ceil(cf*n*topk/E)). Check VRAM headroom first; fallback is `--perf-coalesce 1 --grad-accum 32`.
- New shapes recompile (recompile limit is 32).
- Val at --val-seqs 128 and seq 512 is not comparable with earlier val numbers. Expect the first-step loss to rise: positions 256-511 were 3.74 vs 3.10 at step 17172 (section d), so a mean near 3.4 is expected there, not a bug.
- expert_drop_frac was higher on CPU at seq 512 (0.013); watch it.
- The live trainer (train_t64cs_d640.py, train_t64cs_d640_perf.py) is uncommitted in WRX80's dirty tree and absent from this repo; this note was checked against copies of it.

Checked against commit ee4ca555: resumed latest.prev.pt (step 17725) with the committed train_t64cs_d640.py on this repo t64cs_hybrid.py, batch 2, seq 512, 12 steps: no errors, lr 4e-4, mean loss 3.153, ~500 tok/s.

## Lead decision 2026-11-16 (VRAM)
GPU2 read-only check 10:41Z: 22,903 of 24,576 MiB used at 100% utilization, so about 1.7 GiB free (allocator cache included). Doubling tokens per forward is not safe. Primary: `--seq-len 512 --perf-coalesce 1 --grad-accum 32` (16 x 512 = 8,192 tokens per forward, same as now; 131,072 per update). The coalesce-2 variant is only an option if a later read shows several GiB free.

## Correction — grad-accum arithmetic for coalesce=1 (2026-11-16)
The lead-decision line above says `--grad-accum 32` while claiming 131,072 tokens/update; that arithmetic is inconsistent with the checked-in wrapper, which fixes raw batch size at 16. Read-only `--d640-print-config` verifies that `seq_len=512, grad_accum=32, coalesce=1` yields 262,144 tokens/update. To preserve the current 131,072-token update and 8,192-token forward, use `--d640-grad-accum 16 --d640-perf-coalesce 1`. Baseline preflight is 16×256×32 with coalesce 2 = 131,072 tokens/update. No training process was started. This replaces only the mistaken arithmetic/action in the lead-decision note; historical source text remains above.

## Live WRX80 result (2026-11-17 UTC)

- Pre-switch checkpoint: `latest.pt` step 43924, `tokens_seen=5757206528`; stopped only D640 PID 1127881 after the next write and saved `latest.pre512.pt`. Pre-switch step 43900: 59,044 tok/s, loss 2.9765, GPU peak 19.89 GiB; GPU2 was 22,903/24,576 MiB.
- Updated only E: `/srv/wrx-windows/E/z-src/tensor64-g2b-canary`; all five `a40cf252` telemetry files matched canonical SHA256. CPU `py_compile` and import of `experiments.t64_quality.train_t64cs_d640_perf` passed with run `PYTHONPATH`; T: was untouched.
- Resumed latest at step 43924 with `--seq-len 512 --perf-coalesce 1 --grad-accum 32` (batch 16; all other run settings unchanged). Progress step 44000: loss 2.9764, LR 0.000328048, 32,962 tok/s. Step 44100: loss 2.7831, 42,132 tok/s. Telemetry keys `moe_expert_counts`, `moe_dead_expert_frac_window`, `engram_v2_touched_frac_o*`, and `engram_v2_collision_single_head_o*` appeared; first-window engram touched/collision values were 0 as expected.
- At step 44200 (276 steps since resume): loss 2.821, LR 0.000318448, 46,529 tok/s, `expert_drop_frac=0.0021`, `tokens_seen=5829558272`; no OOM. `latest.pt` was saved at step 44124 after 200 steps. GPU2 remained dedicated to PID 1450003 at 22,943/24,576 MiB (1,633 MiB free); trainer peak was 19.93 GiB. Throughput was 21.20% below pre-switch.
- Token-count discrepancy: `tokens_seen` increased by 262,144 per optimizer step (including steps 43924–44000), twice the brief's stated 131,072. Kept the explicitly authorized batch-16/grad-accum-32 flags; no additional restart made.
- Batch 32/accum 16 and batch 64/accum 8 were not attempted: 1,633 MiB free is not sufficient headroom for scale-up. Primary seq-512 run remains live on GPU2; no GPU0/1 process was touched.

## Lead decision 2026-11-17: keep 262,144 tokens/update
The live run took the lead brief's `--grad-accum 32` (the mistaken line the correction above fixes), so each update is 262,144 tokens, not 131,072. Kept as is: the run is in WSD cooldown (from step 42500), and a larger batch late in cooldown is safe. Restarting would put the live run at risk. Cost: steps 44200 to 50000 take 1.52B tokens, about 9.1 h at 46,529 tok/s, against 0.76B and about 4.5 h at 131,072 (computed with python). Total run tokens come out about 0.76B higher than planned.

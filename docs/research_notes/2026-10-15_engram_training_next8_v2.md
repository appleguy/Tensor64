# Engram WRX80: next eight increments v2 (2026-10-15)

## Completed now (1–5)
1. Verified main-only checkout with scripts/check_upstream_main_only.sh; did not alter unrelated dirty files.
2. Traced exact existing optimizer: train_t64cs.py param_groups assigns 0 decay to engram tables, 5x default multiplier; line 434 applies scheduled base LR times per-group lr_mult. **Correction to prior proposal:** 5x/no-decay is already implemented; do not treat as novel optimization.
3. Inspected L110 queue manifest: 2/3-gram, 4 heads, 64 dimensions/head, 98304/163840 rows, 8-bit table QAT, head rank 128, baseline L80. Current e2e Engram v2 has measured physical parity. L160 already explores 4x rows, L150 explores full head; avoid duplicate arms.
4. Reviewed WRX80 resource envelope: E: free ~25.1 GiB vs 20 GiB floor; active GPU processes; queue state file exists but current running job not yet reliably established. No competing GPU task permitted. Existing architecture has ablation/hash audits and quantized exporter.
5. Reprioritized experiments to maximize information per GPU hour: A=baseline L110 5x reproduction (read existing logs/checkpoint before retrain); B=1x or 3x sparse-row LR under identical token/data/seed only if original 5x loss curves warrant; C=teacher-grafted frozen table at same physical lookup bytes only after teacher hold resolved. Before any training, use existing L160/L150 outcomes to distinguish table capacity from head quality. Do not expand to hybrid unless C wins. Explicitly check whether training code's `engram_lr_mult` applies to v2 table parameter names (group membership), not just legacy names.

## Next (6–8)
6. Read exact WRX80 queue status, L110 checkpoint/config and logs, run read-only parameter-group membership test on CPU, and confirm real per-step LR telemetry; fix only a demonstrated defect with regression tests. No GPU job before coordinator admission.
7. Once current long queue admits, run at most one matched small sparse-LR experiment; score heldout NLL, factual likelihood, 48x128 generations, table-disabled and shuffled ablations, hit distribution. Retain only strong gains for longer run.
8. After quality winner selected, export compact active rows, test INT8/INT4, bit-exact host/C and physical N64 under hardware lock, full 128 context, 8MiB RDRAM, <=64MiB SC64 staging and >=1.5 tok/s sustained.

## Coordination
Companion notes: 2026-10-15_wrx80_engram_training_recommendation.md and 2026-10-15_engram_eight_increment_execution.md. This v2 note supersedes their suggestion that 5x/no-decay must be implemented. Principal cursor currently paused by owner until Friday 04:00 local. No changes to queue, GPU, checkpoint, principal cursor, or active agents. This is a handoff note, not an acknowledged message.

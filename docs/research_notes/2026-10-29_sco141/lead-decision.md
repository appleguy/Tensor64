# SCO-141 Lead decision (2026-10-29, ANALYTIC / UNCLEAN)

**Disposition: accepted as a literature/analysis deliverable. No independent reviewer was used; nothing in it is a Tensor64 result.** report.md sha256 566da30a3c186da9c983220eb468d8a9fb3a4a865b7d48ba88095d08d037dfc5 matches the issue document. I read the full report and compared its assumptions to `experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json` (canonical repo). I did not re-fetch the cited papers; effect sizes are REPORTED by the authors via the researcher, not reproduced by us.

## Where the report's assumptions differ from the actual draft (use the draft)
| Report assumed | Draft says | Consequence |
|---|---|---|
| context 256 | max_seq_len 512 | KV and eval windows must use 512 |
| KV per virtual layer (5 MiB, 10 MiB at 4 loops) | kv_share_loops=true, n_kv_heads=2, head_dim 64 | KV arithmetic in report §1 is an over-estimate; recompute from the draft before using it |
| MoE like teacher (64 experts) | 10 experts, top_k=1, expert_ffn 640, shared FFN 704, per_layer routing | no 64-expert coverage concern (report §7 tail); teacher-router transport (M4) is a poor fit, keep output KD |
| late router + predictor vs early router as options | `moe_route_source=prev_token_early`, route_detach, 3 prev passes | the "genuinely early router" arm (M5b) is already the design; the open question is its quality cost, not whether to build it |
| Engram plain n-gram table | engram_v2: orders 2,3, 4 heads x d_head 64, 1.18M/1.97M rows, table_bits 4 | E5 INT4-row QAT applies directly; `use_engram` is false in this draft, so the memory arm is off until enabled |
| 16K vocab, 5 groups x 2 loops | n_physical_layers 2, loops 2, n_groups 5, loops_per_group [2,2,2,2,2], head_rank 128 | consistent (loop_inject and train_loops_* exist as flags) |

## What I take from it
1. Report gate 1 (target alignment) is already covered by the projected-KD cache work and SCO-144 (ALM + CE challenger, project before top-k). Do not repeat it; just keep the audit receipts (token boundary, shift, mask, role, normalization, tail mass, logZ per T) attached to each cache. Never renormalize top-k; keep tail bucket.
2. KD loss baseline: CE anchor + lambda 0.25/0.5, T=1 first; tail bucket as in J3. Sequence KD stays a baseline arm, not a replacement.
3. Router: top-1 only (top-2 doubles cold expert bytes, contradicts streaming budget). Compare aux balance vs loss-free bias (S3); z-loss only if logits blow up. Keep bias frozen at export; route must be batch-independent.
4. Engram: random-init rows + Adam (1x vs 5x LR, zero decay) versus row-wise Adagrad; short INT4 QAT with exact export quantizer on gathered rows. SVD/count init and SCONE generator are lower priority (no verified effect, large cost).
5. Loops: fixed 2 loops is the baseline. Loop embedding/reinjection is a cheap arm; adapters, 4 loops and intermediate supervision only if the 2-loop ablation shows a gain >= 0.02 nat. Quantize/QAT at deployed depth.
6. On-policy distillation deferred until an off-policy student is stable.

## Priority order of the report's 8 experiments for the Lead queue
(1) CE vs KD arms on the existing projected cache [report exp 2]; (2) router budget, top-1 aux vs bias [3]; (3) engram optimizer/init, requires `use_engram` true [4]; (4) export-matched QAT [6]; (5) loop utility [5]; (6) early-route quality cost vs predictor via trace replay [7]; exp 1 is already done in substance; exp 8 only after a winner exists.

## Gates and limits
- No GPU job was started by this review. Any job needs fresh timestamped, hashed WRX admission; artifacts UNCLEAN with the residual list; lockbox role never trained or scored; nothing initiated at or after 2026-10-29 18:00Z.
- GPU-hour ranges (13-90 total) are the researcher's planning assumptions (2k-10k positions/s), not measured; recalibrate on the first admitted run.
- Does not show: any Tensor64 quality, speed, packed-model correctness or N64 throughput.
- Next step: dispatch experiments (1)-(2) as Codex-lane jobs on the existing cache once SCO-139 teacher output and a fresh WRX admission are available; I am not launching them from this review turn.

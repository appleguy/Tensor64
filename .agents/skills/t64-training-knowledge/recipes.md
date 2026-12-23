# CDB training recipes · October 2026

The training lane recorded these settings for the October comparisons. Commands and pending experiments below refer to that trainer. For the N1 launcher and decisions, see [the training guide](SKILL.md).

## Code
- Trainer `experiments/t64_quality/train_t64cs.py` (flags: `--optimizer`, `--muon-lr-mult`, `--lr-schedule`,
  `--wsd-cooldown-frac`, `--min-lr-frac`, `--qat-start-frac`, `--qat-bits`, `--engram-lr-mult`, `--aux-coef`, `--moe-dispatch`,
  `--kd-record/--kd-cache/--kd-lambda`, `--reset-optimizer`, `--rewarm-steps`, `--mix`, `--max-exposure`,
  `--family-max-exposure`, `--extra-ckpt-steps`). Model `t64cs_hybrid.py`; Engram `engram_v2.py`; KD loss `kd_loss_v1.py`;
  upcycle `upcycle_cdb3_to_moe_v1.py`; MoE prefetch/routing `moe_lookahead.py`, `moe_routing_diagnostics_v1.py`.
- Arch rows are JSON `arch` dicts in `experiments/t64_quality/queue_long_v2_append_*.json` and
  `codesign_row_backlog_v1.json` (keys `n_groups`, `n_physical_layers`, `loops_per_group`, `shared_ffn_hidden`,
  `kv_share_loops`, `n_kv_heads`, `engram_v2{orders,heads,d_head,rows,table_bits}`, MoE keys).

## Common settings
- Sequence 256; 131,072 tokens/step (micro-batch 32 x accumulation 16; the 650M rows used 64 x 8); bf16; torch.compile;
  static MoE dispatch; arms never mix eager and compiled.
- Peak LR 2e-3, warmup 1,000 (250 in the 650M wave), WSD with cooldown 0.1 and min LR fraction 0.1; seed 1996 (1997 second).
- INT4 QAT from 0.85 of the run with the padded-tile quantizer (64-wide tiles).
- Optimizer: AdamW in EVERY long run so far (10B dense, A2 MoE and dense control, upcycle arms; run logs print
  `optimizer=adamw`). Hybrid NorMuon (momentum 0.95, Nesterov; single-device port after zichongli5/NorMuon; 2-D decay weights,
  AdamW for embeddings, norms, Engram tables and gates) was CONFIRMED better only at 650M tokens on CDB3 (Delta -0.0221 at
  0.962x throughput, ledger L18e) and at 200M; it is untested at 3B+ tokens and with MoE. Open: routers and experts in the
  matrix group or not (650M recipe: `--optimizer normuon --lr 2e-3 --muon-lr-mult 2.0`); whether the gain persists at 10B (a lever for goal A, not yet run).
- Data mix (10B run): general 0.938 / simplewiki 0.017 / facts 0.045 so knowledge tokens equal the 2.8B wave's
  (repeated facts hurt, L256); caps general 4.0, simplewiki 6, facts 6.5 epochs. Actual 10B-run epochs (start print): general ~0.25 of 38.0B train tokens, simplewiki ~2.94, facts ~3.24.

## MoE (A2 shape)
Shared FFN 704 + 10 experts x F640, top-1, capacity factor 2.0, router decided early from the previous token
(`prev_token_early`), per-layer router tied across the 2 loops, raw top-1 gate, balance aux loss on, telemetry on;
925.8M parameters including Engram tables. Tied, prefetchable routing was the October engine contract ([console limits](n64_limits.md)).
Other routing schemes require an implementable lookahead and memory schedule.

## Engram v2
Hashed n-gram tables, orders 2 and 3, 4 heads, d_head 64, rows 1,179,648 and 1,966,080 ("12x"), 4-bit tables, trained
from step 0 with AdamW; mean gate ~0.54 in the 10B run. Inference reads 8 rows per token from SD.

## Upcycle (pre-registered, ledger 7607acd + addendum)
From the CDB3 10B run's step-25000 full state: router std 0.002, experts = FFN copy/partition + noise 0.02, raw gate (exact
at zero router: 2.1e-6 error); optimizer reset + 200-step rewarm; 1B tokens per arm, WSD cooldown 0.1. Tripwires: loss
> +0.05 above dense in the first 500 steps -> rerun with a straight-through gate; expert cosine > 0.95 at 30% -> experts did
not differentiate.

## Distillation (plan `docs/research_notes/2026-10-22_kd_first_plan_v2.md`, principal review `..._principal_review_v1.md`)
Teacher Qwen3.5-0.8B untouched (2B-Base later; no teacher training). Offline top-32 cached teacher log-probs (64 if median
top-32 mass < 0.9), the teacher's softmax projected onto our 8K vocabulary by first-piece projection with a tail bucket,
loss only on the exact-mapped slice (97.7% of tokens), replay-hash contract between cache and trainer. L = (1-lam) CE +
lam KL, T = 1, lam 0.5 constant or WSD-shaped (one pre-registered). Decisive pair CDB3+KD vs CDB3 at 650M; persistence arm
from step 25000 for 1B tokens.

Owner2026-10-22 explicitly asks to start distillation now, including selecting the tokenizer with teacher compatibility
and adapting a pretrained teacher copy to it. Keep the untouched-teacher KD control; add the bounded conversion-quality
trial in `docs/research_notes/2026-10-22_distillation_tokenizer_action_v1.md`. No teacher trained from scratch or long
conversion run is implied. High vocabulary overlap does not establish identical segmentation/conditioning or an exact
KD target. First-piece projection remains an approximation; inspect boundary behavior and important unmatched tokens.

Superseding owner selection: use at least Qwen3.8; investigate an Engram-like teacher. Old Qwen3.5 teacher results are
historical controls, not the selected new run. Qwen3.8-Flash-Next has learned n-gram memory; Qwen3.8-27B is a smaller
control. Replan actual host fit/logit/adaptation costs and audit token-ID/hash/segmentation effects on pretrained memory.
Prior0.8B resource estimates do not transfer. See the action note's superseding header before preparing any run.

Weight-free CPU audit2026-10-22: Flash-Next hash constructors depend on vocab_size; preserve actual checkpoint
layer_multipliers/offsets/head sizes plus raw-ID mapping when adapting. Pinned official24byte multiplier buffer matches
original248320/seed1234 defaults; naive reconstruction at8K/12K changes addresses. Even100% shared emitted tokens
does not preserve canonical ngrams (Qwen12K trigrams62.33% FineWeb40/55.51% wiki8 in the diagnostic). These are
ID/offset-window counts, not teacher quality. Existing ALM CLI loads bf16 original+fp32 converted bodies and calls
.to(device): no demonstrated3.8 one4090fit or quantized/offload path. Private overnightv2 packet includes1920matched
training excerpts verified through actual WindowStream; host-admitted original-teacher feasibility comes first.

Author · tensor64-astra · Codex GPT-6 · thread 01a2a02d-188f-7072-8a40-56d58a46bc11

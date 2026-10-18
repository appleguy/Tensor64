# Handoff: Muon + AdamW split optimizer arm (Luna A, 2026-10-18, owner-prompted)

Owner pointer: Qwen3.8-Next recipe ("Muon and AdamW applied to specific weight categories ... no batch-size warmup, larger LR").
Our trainer `experiments/t64_quality/train_t64cs.py` uses AdamW for all params (line ~394); Engram table group already has
lr_mult 5x and WD 0. WRX80 torch is 2.3.1 (no torch.optim.Muon).

1. Vendor the reference Muon (KellerJordan/Muon, MIT; record the commit and license header) as
   `experiments/t64_quality/muon_ref.py` - no pip dependency.
2. Add `--optimizer {adamw,muon_split}` (default adamw: existing runs byte-identical). muon_split: Muon (Newton-Schulz, momentum
   0.95, nesterov) on 2-D hidden weight matrices of the core (attention/FFN/projections, including shared looped layers);
   AdamW (current settings) on embeddings, output/factorized head, norms, gates, biases and ALL Engram tables/projections.
   Muon LR default 0.02 with the reference shape scaling; keep the existing LR schedule shape (warmup -> cosine) applied as
   a multiplier to both groups. QAT fake-quant stays unchanged (Muon updates latent FP weights).
3. CPU unit tests: param partition is complete and disjoint (print counts per group), default path identical, one Muon step on
   a toy matrix matches the reference.
4. Job spec `experiments/t64_quality/queue_long_v2_append_wave24_muon.json`: L251_muon_split = L240 config exactly (1B, INT4
   Engram 1x 4x64, general=1.0 mix) with `optimizer: muon_split` (add to queue TRAIN_KEYS), plus _factual, _ifeval,
   _eval_sampled companions. Do not append to the queue (coordinator does).
Rules as before (canonical checkout on main, guard, stage only own files, trailer). Append results here, push, stop.

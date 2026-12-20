---
name: t64-training-knowledge
description: Use before advising on, planning or reviewing Tensor64 model training (MoE, Engram tables, distillation, NorMuon, INT4 QAT, data mix, long runs). Gives our measured results, current recipes, the N64 limits a trained shape must meet, and where the plans and surveys live.
---
# Tensor64 training knowledge

Before proposing, starting or extending a run, follow [Decisions before experiments](../../../docs/TENSOR64_APM.md#decisions-before-experiments). Lead and ML name the default action, the missing evidence and the result that would change it. Check prior work first. Reassess immediately at each material result and release capacity once the choice is clear.

For n-gram, ngram or Engram questions, start with [N1 memory, primary papers and measured evidence](../../../docs/research_notes/2026-12-20_ngram_memory.md). On Studio open `/Volumes/sNVM/workspaces/Tensor64/research/t64-ml-research/library/notes/2026-ngram-memory.md` for the local papers. Verify source and run pins before extending a result.

Tensor64 co-designs small LMs and an N64 inference engine (target 1.0-1.5 tok/s). Hardware limits, current engine contracts,
model choices and operating budgets are distinct; the engine and model may change together. Start here, then
open only the drill-down you need. Labels: MEASURED-PHYS (console), MEASURED-HOST-GPU (WRX80 training), SIM, ANALYTIC,
REPORTED (literature), HYPOTHESIS. Numbers below are as of 2026-10-22 13:3x PDT; newer verdicts are appended to
`docs/research_notes/ULTRA_DECISION_LEDGER.md` (search the arm id).

## Key facts
- Base pick CDB3: d_model 512, 5 groups x 2 unique layers x 2 tied loops, GQA 8Q/2KV, SwiGLU FFN 1344, ctx 128, 8K tokenizer,
  INT4 64-wide tiles, Engram v2 on SD. Fast PI: 835.50 ms/token hold (MEASURED-PHYS n=3; ledger 15:2x 10-22).
- Unique layers win, extra loops do not (650M tokens): 4th group -0.026, 5th -0.052 (2 seeds), 3rd loop +0.002.
- Matched CDB3-MoE vs dense at 3B (A2, seed1996): fixed-set general NLL 2.8607 vs 2.8857, delta -0.0250,
  **WIN** under frozen -0.0079 rule (rescore17:17 10-22). Seed1997 and hardware gates still required for adoption.
  Check-train-val PASS reproduces logged final rows using reconstructed receipts; original run receipts were absent.
- Engram table size helps: 12x rows vs 1.5x rows -0.033 at 650M (one seed). Some measured schedules hide Engram work;
  this is candidate/schedule-specific, not a general guarantee.
- NorMuon (hybrid) beats AdamW on CDB3: -0.022 at 0.96x throughput (650M tokens only; every long run so far uses AdamW).
- The time envelope constrains active work; it does not fix a universal FLOP budget. Kernels, overlap and memory layout
  change attainable work. Separate unique/active parameters, repeated compute, bytes/token and memory occupancy.
- Data: G2 train view 38.0B tokens; the 10B run sees general text 0.25 epochs, facts ~3.2, simplewiki ~2.9 epochs.
- Simulators (owner 2026-10-22): **Tick** = event-based (`codesign.event_sim`, predicts schedule and shape effects, held-out validated;
  labels SIM-TICK + its HELD-OUT-VALIDATED/EXTRAPOLATED tag); **Sum** = older analytical stage-sum model (`codesign/tools`, "SIM v2.3";
  label SIM-SUM). A bare "SIM" in a note written before 2026-10-22 means Sum. Quote Tick for predictions.
- Instrument: fixed G2-val (seed 1996, n1024) general NLL via `experiments/t64_quality/val_rescore_g2_v1.py`; decision
  margin f = 0.0079 NLL; MC600 is too noisy for these deltas.

## Drill-down
- `results.md`: every training verdict with NLL, delta, throughput and ledger pointer.
- `recipes.md`: current settings, trainer flags, MoE/Engram/KD/upcycle code paths.
- `n64_limits.md`: what a trained shape must satisfy to run on the console (widths, routing, memory, vocab).
- `sources.md`: plans, pre-registrations, literature surveys, the private ML library.

## Rules
Compare arms at equal base and equal tokens, each with its own WSD schedule; pre-register the rule in the ledger before the
run. Never cite a 650M result as a long-horizon result. Do not copy the private ML library or Tensor64-Private files here.

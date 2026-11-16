Incomplete: two consecutive source-stable passes, three final search rounds, M1/M2 Web rounds, and integration remain (pass 30).
Next-difficulty: 4.0 — seek direct Engram row-frequency optimizer evidence and complete saturation coverage.

Deliverable: `experiments/g2b_sft_design/retro_run/d640/RECIPE_ENGRAM.md`.
Current source corpus: 118 opened web pages + local implementation note, indexed in `docs/research_notes/t64_engram_training_recipe/SOURCES.tsv` with local passages in `sources/`.
Provisional verdicts: fresh step-0 joint training; AdamW table LR×5/WD0 as the local/DeepSeek baseline with Qwen's no-special-multiplier approach as a paired alternative; do not freeze at initialization; frozen-core table-only training is a tested but low-confidence optional D640 control, not the default; an early post-warmup freeze-table probe is a low-confidence optional test only (the registry is toy-scale and reports gap, not held-out BPB); retain current 4-bit fake-QAT and one post-first-physical-block injection; require complete held-out BPB plus task/domain metrics and distinguish row lookups, nonzero gradients, and actual parameter changes.
Unresolved: verify live EngramV2 activation from resolved WRX80 state (legacy `use_engram=false` may not disable V2); controlled D640 ablations; two stable topic passes; three final 5+ query rounds; M1 draft and M2 final ChatGPT Web rounds; permitted integration path to `t64-train-recipe` / `b-913l.9`.
Read first: recipe section, then `CURSOR.md`, `SOURCES.tsv`, and source notes S6, S22, S25-S27, S34-S37, S44-S46, S60-S119.

Incomplete: two-consecutive-pass topic saturation, three final search rounds, M1/M2 Web rounds, and integration remain (pass 18).
Next-difficulty: 4.0 — finish cross-source saturation and required Web review; recipe section is drafted provisionally.

Deliverable: `experiments/g2b_sft_design/retro_run/d640/RECIPE_ENGRAM.md`.
Current source corpus: 55 opened pages, indexed in `docs/research_notes/t64_engram_training_recipe/SOURCES.tsv` with local passages in `sources/`.
Provisional verdicts: fresh step-0 joint training; current AdamW table LR×5/WD0 baseline, with Qwen3.8 Adam/no-decay as a paired alternative; no frozen-core or alternating stage by default; retain current 4-bit fake-QAT and one post-first-physical-block injection; require complete held-out BPB plus domain/task metrics and distinguish row lookups, nonzero gradients, and actual parameter changes.
Unresolved: controlled D640 ablations; two stable topic passes; three final 5+ query rounds; M1 draft and M2 final ChatGPT Web rounds; permitted integration path to `t64-train-recipe` / `b-913l.9`.
Read first: recipe section, then `CURSOR.md`, `SOURCES.tsv`, and source notes S6, S22, S25-S27, S34-S37, S44-S46.

Incomplete: pass 43 added Engram runtime profiling evidence; saturation, final search/Web rounds, and integration remain incomplete.

Deliverable: `experiments/g2b_sft_design/retro_run/d640/RECIPE_ENGRAM.md`; pass 42 `5ad87109`, pass 43 `73c4200d` (recipe, corpus, cursor).
Source corpus: 153 external pages plus one local implementation note; Pass 43 added He & Cong's Engram hardware preprint (S152-S153), which supports target-specific component profiling only—not D640 training or placement changes.
Provisional baseline: step-0 joint training; zero-output V path; AdamW table LR×5/WD0; no gate warmup, freeze or alternation; existing 4-bit fake-QAT and one post-first-physical-block injection. Keep Sinkhorn as a matched state-saving probe only; measure row gradients/deltas, gates and held-out BPB.
Remaining: stability streak 0; continue searches, final three 5+ query rounds and M1/M2 Web rounds; read-only WRX80 config check and integration remain. No GPU work; AO limits writes to Tensor64, so no external Paperclip RESULT/INBOX writes. `git diff --check` passed; latest research commit `73c4200d`.
Read first: `RECIPE_ENGRAM.md`, `CURSOR.md`, `sources/S152.md`, `sources/S22.md`; next: search independent D640-like table QAT, finish rounds/integration (difficulty 4.0: cross-topic research and handoff).

Incomplete: pass 42 clarified low-bit n-gram QAT method; saturation, final search/Web rounds, and integration remain incomplete.

Deliverable: `experiments/g2b_sft_design/retro_run/d640/RECIPE_ENGRAM.md`; pass 42 update committed in `5ad87109` (recipe, S22, CURSOR, SEARCHES).
Source corpus: 151 external URLs/pages plus one local implementation note; Pass 42 reopened S22 (no new URL) and verified BF16-master/identity-STE/codebook-refit QAT with jointly trainable backbone/table; this is not D640's quantizer.
Provisional baseline: step-0 joint training; zero-output V path; AdamW table LR×5/WD0; no gate warmup, freeze or alternation; existing 4-bit fake-QAT and one post-first-physical-block injection. Keep Sinkhorn as a matched state-saving probe only; measure row gradients/deltas, gates and held-out BPB.
Remaining: stability streak 0; continue searches, final three 5+ query rounds and M1/M2 Web rounds; read-only WRX80 config check and integration remain. No GPU work; AO limits writes to Tensor64, so no external Paperclip RESULT/INBOX writes. `git diff --check` passed; recipe commit `5ad87109`.
Read first: `RECIPE_ENGRAM.md`, `CURSOR.md`, `sources/S22.md`; next: search independent D640-like table QAT, finish rounds/integration (difficulty 4.0: cross-topic research and handoff).

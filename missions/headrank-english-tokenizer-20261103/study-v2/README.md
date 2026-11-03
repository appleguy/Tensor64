# SCO-513 — head-rank and English-tokenizer study v2

This is an additive research package for the decision space at Tensor64 commit `40dbdaf4`. Keep the provisional 16,384-token, rank-128 untied factorized output head and separate cartridge input embeddings. The study identifies candidates to qualify; it does not freeze a new model or certify an unmeasured N64 layout.

## Start here

| File | Purpose |
|---|---|
| `DECISION.md` | Formal recommendation, numerical frontier, uncertainty and next qualification order |
| `MEMORY_AUDIT.md` | RDRAM allocation/lifetime inventory, strict/stretch/physical budgets, head/input layouts, SC64 and PI constraints |
| `RECEIPTS.json` | SHA-256 inventory of final outputs, sources, validation records and durable issue links |
| `ORIGINAL_METADATA_DRIFT.json` | Observed change to shared temporary metadata between guarded runs; exact CSV unchanged |
| `tokenizer/index-v2/REPORT.md` | Corrected optional merge lookup, compiled-C validation and probe distributions |
| `tick/VALIDATION.json` | Eleven passing deterministic sweep/accounting regression checks and tested source digests |
| `memory/validation.json` | Ten passing source-derived allocation/layout checks |
| `tokenizer/REPORT.md` | Original HOST tokenizer study, identical-byte comparison, sequence lengths, tails, costs and negative findings |
| `tokenizer/QUALITY_PLAN.md` | Balanced English corpus, native ABI, trained BPB/answer and target runtime plan |
| `tokenizer/aggregate_results.json` | Complete v1 aggregates and private source/artifact pins |
| `tokenizer/candidate_abi_v1.json` | Proposed ASCII English input/output and native-control contract; active ABI unchanged |
| `QUALIFICATION_GATES.md` | Matched-budget training, numerical correctness, measured-memory and physical adoption gates |
| `qualification/READINESS_RESULTS.md` | Actual four-update-per-arm CUDA readiness result and limits, plus v2 lifecycle hardening |

The separately versioned tokenizer lookup-index follow-up is complete and listed in `RECEIPTS.json`. It preserves all fitted v1 tokenizers and original binary assets. The v2 training launcher likewise preserves the v1 executed source and canary result.

## Completed work and unresolved decisions

- Original 24-arm Tick CSV reproduced byte-for-byte.
- Thirty core arms cover V8K/12K/16K/24K/32K and ranks 64/96/128/192/256/full dense 512.
- A 120-row screen adds resident/streamed head and untied/genuinely tied input-output variants. Unknown peak, trained quality and streamed wall time stay unmeasured.
- Source accounting charges actual tile/scales, rank-96 padding or CPU tail, vocabulary-dependent logits/Q6/output buffers, aligned DMA windows and input-embedding architecture.
- Two existing teacher-derived 16K tokenizers and six fitted native English candidates were evaluated on identical original development bytes. The compression improvement is accompanied by worse unseen-word and category diagnostics; it is not a trained-quality win.
- The exact champion-shaped untied rank-128/rank-192 readiness pair completed four updates per arm under an issue-scoped canonical GPU1 lease. This validates execution readiness, not rank superiority. That lease was released and the worker exited.

Unresolved acceptance evidence is explicit: actual champion linked/loaded allocation lifetimes; physical non-128 head, streaming and tied-input execution; a representative, admitted source-disjoint corpus; matched multi-seed trained BPB and answer quality; and final generated English bytes/second on the N64. SCO-303 and the existing hardware owner remain the route for console work. No additional SC64 session was opened.

## Reproduce the Tick results

Use the canonical checkout and existing cached environment. Every output directory must be new; scripts refuse to overwrite a completed output.

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
uv run --offline --no-project --with simpy --with numpy python -B \
  missions/headrank-english-tokenizer-20261103/study-v2/tick/sweep.py \
  --out /ABSOLUTE/NEW/PRIVATE/TICK_DIRECTORY
uv run --offline --no-project --with simpy --with numpy python -B \
  missions/headrank-english-tokenizer-20261103/study-v2/tick/assemble_matrix.py \
  --tick /ABSOLUTE/NEW/PRIVATE/TICK_DIRECTORY \
  --out /ABSOLUTE/NEW/PRIVATE/PARETO_DIRECTORY
```

The exact original 24-arm CSV hash is `81e7c83fe821611cae7551b1eccac00d65e43d43ac6f3ea7f1fd255a6a890576`. Reproduction redirects the original program's output path in memory; it does not edit frozen source or original evidence. Manifests record the exact source/calibration hashes and before/after guards. A future source or calibration change is a new experiment and must not be called an exact reproduction of this run without comparing those pins.

The shared temporary legacy manifest changed between the two guarded runs; see `ORIGINAL_METADATA_DRIFT.json`. The producer is unknown and the earlier bytes were not located. Both observed hashes are retained; CSV and completion bytes stayed identical.

The final 30-arm CSV is `f416e87113cbc710f536e8434c367e0c6a0d6ef8c9e93a84ccdf812d0589942e`; the final 120-scenario CSV is `b8400a2c2a1564ef0f31e1ea480fc3ed5500b564b147890a39c30a6a25826cf4`.

## Evidence locations and classes

Final Tick and matrix outputs are under `/Volumes/NVM/Tensor64-Private/working/headrank-english-tokenizer-20261103-v2/{tick-final,pareto-final}`. Earlier `tick`, `pareto` and `pareto-aligned` directories are retained diagnostic versions, not the final screen.

Tokenizer private artifacts are under `/Volumes/NVM/Tensor64-Private/working/training_panel/headrank_english_tokenizer_20261103_study_v2/`. The run includes candidate source text, tokenizers, binary assets, full validation records and raw logs; these remain outside Git.

The completed CUDA readiness output is `F:\Tensor64\teacher_candidates\sco513-rankpair-20261103-execute-v1` on WRX80. Source snapshots, failed preflights and the completed run are retained. Checkpoints are private and deliberately omit optimizer states. `qualification/` records the exact Mac and Windows paths and hashes.

Use these evidence labels consistently:

| Label | Meaning here |
|---|---|
| PHYS | Previously recorded N64 head/PI/high-water measurements, with original source pins |
| SIM | Tick estimates for the specified historical dense execution shape; extrapolated axes flagged |
| HOST | Source audits, tokenizer CPU measurements and CUDA readiness, including correctness checks |
| ANALYTIC | Tile/storage/buffer/bandwidth arithmetic and proposed acceptance thresholds |

The matrix is a candidate screen with unmeasured quality and deployment dimensions. It is not a measured quality Pareto frontier, and a budget boolean is not a hardware fit certificate.

## Ownership, retention and rollback

The existing issue is [SCO-513](https://Scotts-Mac-Pro.local/SCO/issues/SCO-513), child of [SCO-303](https://Scotts-Mac-Pro.local/SCO/issues/SCO-303). Lead coordination is preserved in SCO-396 comment `cbf0d352-5391-4c01-a74e-a61450940a8e`. This study did not change issue assignments, goals, original Mission, active tokenizer/runtime defaults, other agents' work or SC64 ownership. Paperclip's concurrent administrative recovery condition is recorded in `DECISION.md`; no replacement execution was created.

Retain private originals, failed attempts, superseded derived runs, checkpoints and final manifests through architecture review and at least 2026-11-30. Retire them only after accepted artifacts and pins are archived. Roll back only this study's scoped commits after checking for concurrent edits. Never reset, clean or stash the shared checkout to undo this package.

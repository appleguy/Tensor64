# Resume cursor — t-train.26

- Native goal verified active; stop only after every checklist item passes and RESULT.md starts `Done:`.
- W `/Volumes/NVM/AI_Coding_Projects/.lane-worktrees/Tensor64/t64-corpus-refresh`; branch `lane/t64-corpus-refresh-20261116-2110`; canonical repo read-only.
- 2026-11-17 07:41Z; App-server flip at 07:45Z. WIP checkpoint `16462ee4` is pre-flip; exact completed and near PID 22265 runs under runner PID 73291/session 43701.
- Schema frozen with tok-sonnet: D640 SHA `27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611`; fit requires license != null and nonempty rights_note; no heldout text in manifests.
- Common Corpus 320/320 tokenized/enriched; 3,465,761 fit rows / 29,313,199,053 D640 tokens. Summary `manifests/schema5/enrichment.summary.json`; log `logs/enrich_cc_schema5_resume_071020.log`.
- Acquired sets: 7,867,892 docs / 10,584,669,601 tokens (nonfit); strict retro Arc+Pan 4,395 / 6,489,861 fit tokens. Current-mix FineWeb 4,007,337 / 4,933,293,170; DCLM 3,698,843 / 6,005,970,790; P2 789,952 / 960,502,224; old retro 34,947 / 139,121,594; Cosmopedia complete. All candidates are tokenized.
- Global runner `experiments/g2b_sft_design/corpus_build/run_global_dedup.py` PID 73291/session 43701; exact stage completed 21,711,380 rows (13,398,284 kept; 8,313,096 removed), near PID 22265 active. It emits stable path list `/Volumes/NVM/Tensor64-Private/working/corpus-build-20261117/dedup/global_manifest_paths.txt`, then exact/near/quality/merge with resumable receipts. Exact log `logs/global_exact_20261117.log`; near/quality/merge logs use `logs/global_{near,quality,merge}_20261117.log`.
- Near config 16x8 LSH, J>=.8; quality samples go to Vault; exact per-source-pair counts go to Private. Smoke: Arc+Pan 4,395 docs, 0 exact drops, 514 near drops (retro-specific, not global).
- New helper `materialize_fit_decontam.py` joins ordered status rows to fit manifests, resolves Parquet row pointers, and writes text-only fit shards on Vault; smoke materialization/decontam run completed (391 docs, 0 eval hits). Apply after runner merge.
- After runner: read quality samples; compute near source-pair drop counts from merged cluster/winner rows; materialize only fit + exact/near/quality-kept texts on Vault; run `decontam13.py` against heldout200, fixed95, panel391 including answers. Drop answer-side hits, no heldout text in manifest.
- Final fit JSONL/source summary on NVM Private; calculate final unique tokens, source shares, epochs at 6.5B/13B, retro replay <=4x; build command/wall time and rebuild steps in RESULT.
- Then FYI `t64-corpus-sonnet`, `BEADS_ACTOR=t64-corpus-refresh bd comments add b-b1lv7 ...`, run narrow tests, mark RESULT Done only when all checks pass, then goal complete.
- Latest tests: 8 passed (`test_run_global_dedup.py`, `test_enrich_manifest.py`); Ruff passes on new runner.

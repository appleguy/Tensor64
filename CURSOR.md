# Resume cursor — t-train.26

- Native goal verified active; stop only after all checklist items pass and RESULT.md starts `Done:`.
- W `/Volumes/NVM/AI_Coding_Projects/.lane-worktrees/Tensor64/t64-corpus-refresh`; branch `lane/t64-corpus-refresh-20261116-2110`; canonical repo read-only.
- 2026-11-17 07:36Z; App-server flip scheduled 07:45Z. WIP checkpoint commit `1471cd5d`; commit an updated checkpoint before cutoff if there is material progress.
- Schema frozen with tok-sonnet: D640 SHA `27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611`; fit requires license != null and nonempty rights_note; no heldout text in manifests.
- Common Corpus: 320/320 tokenized/enriched; 3,465,761 fit rows / 29,313,199,053 tokens. Summary `manifests/schema5/enrichment.summary.json`; log `logs/enrich_cc_schema5_resume_071020.log`.
- Acquired sets: 7,867,892 docs / 10,584,669,601 tokens in nonfit; strict retro Arc+Pan 4,395 / 6,489,861 fit tokens. Current-mix P2 789,952 / 960,502,224 and unverified retro 34,947 / 139,121,594 are nonfit; Cosmopedia candidate complete.
- Current-mix FineWeb PID 8459/session 99882 and DCLM PID 8460/session 3414 continue from admitted JSONL; outputs to Vault `current_mix/candidate.{fineweb,dclm}.parquet` and Private `manifests/schema5/nonfit/current_mix/candidate.{fineweb,dclm}.jsonl`; logs `logs/tokenize_current_{fineweb,dclm}_20261117.log`.
- Dedup binary `/Volumes/Vault/Tensor64/corpus-build-20261117/dedup/dedup`; exact/near smoke passed on Arc+Pan (4,395 docs; 0 exact, 514 near drops). Full Go near uses 16x8 LSH and J>=.8. Final global exact pairs, near source-pairs, quality samples/rates still required.
- Build global manifest list after current candidate tokenization ends; include all nonempty schema5 fit/nonfit JSONLs, exclude legacy `nonfit/current_p2`. Keep all bulk data on Vault; manifests/audits on NVM Private.
- Run exact + near + quality + merge; materialize only fit rows on Vault; run `decontam13.py` vs heldout200, fixed95, panel391 including answers. Answer-side hit rows must drop; no heldout text in outputs.
- Emit final fit JSONL and source summary; calculate unique tokens, shares, epochs at 6.5B/13B, retro replay <=4x; record honest limitations (quality English stopword proxy is not standalone LID).
- Then FYI `t64-corpus-sonnet`, `BEADS_ACTOR=t64-corpus-refresh bd comments add b-b1lv7 ...`, run narrow tests, finalize RESULT (Done only after all checks), mark goal complete.
- Latest code tests: 8 passed (`test_enrich_manifest.py`, `test_tokenize_jsonl_candidates.py`).

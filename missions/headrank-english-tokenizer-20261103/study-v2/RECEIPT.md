# RECEIPT — SCO-578 citation audit of SCO-513 study-v2

Citation-only receipt. No new computation: every number below is copied from an existing output file in this directory, with its source path. Spot-check of 3 numbers against machine-readable outputs: all matched.

## What was run (per study-v2's own records)

- Deterministic Tick sweep and matrix assembly, CPU-only, on the canonical Tensor64 checkout at baseline commit `40dbdaf495765412e05da9b1d453c7b9b0a71036` — source: `DECISION.md` (§ header, line 3).
- Original 24-arm Tick CSV reproduced byte-for-byte — source: `DECISION.md` (§2, line 23); `README.md` (line 27).
- Expanded sweep: 30 core arms (V8K/12K/16K/24K/32K × ranks 64/96/128/192/256/dense512) plus a 120-row screening matrix — source: `FINAL_VALIDATION.json` (`tick_rows: 30`, `matrix_scenarios: 120`); `DECISION.md` (§2, line 31).
- HOST tokenizer panel: 8 candidates (2 teacher-derived 16K baselines + 6 fitted native English) on identical original bytes — source: `DECISION.md` (§5, line 132); `README.md` (line 31).
- Bounded GPU readiness pair (untied r128 vs r192, 4 finite updates per arm) under an issue-scoped canonical GPU1 lease, since released — source: `README.md` (line 32); `DECISION.md` (§6, line 169).
- Separate versioned v2 tokenizer hash-index follow-up with compiled-C validation — source: `README.md` (line 23); `DECISION.md` (§5, line 157).

## Input hashes

| Item | Hash | Source |
|---|---|---|
| Original 24-arm CSV | `81e7c83fe821611cae7551b1eccac00d65e43d43ac6f3ea7f1fd255a6a890576` | `README.md` (line 51); `DECISION.md` (line 25) |
| Final 30-arm CSV | `f416e87113cbc710f536e8434c367e0c6a0d6ef8c9e93a84ccdf812d0589942e` | `README.md` (line 55); `RECEIPTS.json` |
| Final 120-scenario CSV | `b8400a2c2a1564ef0f31e1ea480fc3ed5500b564b147890a39c30a6a25826cf4` | `README.md` (line 55); `RECEIPTS.json` |
| Committed decision doc at `40dbdaf4` | `2031a5320cf968ca8db26ebc8e041c6d832a543d096c4295b22b2d2b8a03ef99` | `FINAL_VALIDATION.json` (`original_committed_documents[0]`) |
| Committed HANDOFF.md at `40dbdaf4` | `0432d120f9a308a0ac2faa73cc568259472e523bbe07854fe0acb6ff1acc97f2` | `FINAL_VALIDATION.json` (`original_committed_documents[1]`) |

Caveat recorded by the study itself: the shared temporary `headrank_manifest_v1.json` changed between the two guarded runs (first run `4df1c3c39e27560ee6f2a82ceb666d42eeffb419ddd55ca25feec9bc6967a9de`, final run `13d4d59eb83adc67981f1055b44be8c045a4152ad64bec1c804f933cfd60ae35`); producer unknown — source: `DECISION.md` (§2, line 29); `ORIGINAL_METADATA_DRIFT.json`. The CSV reproduction claim is unaffected.

## Headline metrics (with source paths)

- Baseline anchor: 16K/r128 Tick 827.127 ms/token; packed head 1,089,792 B — source: `DECISION.md` (§2 table, line 44).
- First challenger V16K/r192: about +1.00% token time (table value +0.998%, 835.381 ms/token) and 544,896 B… packed head 1,634,688 B — source: `DECISION.md` (§1, line 11; §2 table, line 45). The r192 SIM differs from the legacy 835.311 ms because v2 explicitly scales the requantization term with rank; neither rule physically validated — source: `DECISION.md` (§2, line 53).
- Vocabularies on the frontier: V24K/r128 needs only 1.695% greater bytes/token to break even on resident-head SIM token time; V32K/r128 output-buffer growth invalidates the earlier optimistic resident fit screen — source: `DECISION.md` (§1, line 13).
- Corrected 32K/r128 old-dense sensitivity: 8,421,872 B, which is 33,264 B above physical capacity — source: `DECISION.md` (§4, line 86).
- Budget tiers: strict high-water 7,597,480 B; owner-approved stretch 8,357,228 B; physical Expansion Pak 8,388,608 B — source: `DECISION.md` (§4, lines 76–78).
- Tokenizer panel: all 8 candidates encoded the same 444 assistant messages / 153,850 original bytes and 439 eligible user messages / 101,662 original bytes — source: `DECISION.md` (§5, line 132).
- Native English16K: 32,915 assistant tokens, 4.674161 assistant bytes/token, 4.448713 user bytes/token, 418,691 B new native binary assets — source: `DECISION.md` (§5 table, line 140); cross-checked in `tokenizer/REPORT.md` (line 23) and `tokenizer/aggregate_results.json` (line 1449).
- Native 16K gives 11.74% more pooled assistant bytes/token than Lightning and 13.77% more than Mellum, but unseen-word fertility is worse at 3.464 tokens/word (vs 3.319/3.243) — source: `DECISION.md` (§5, line 145).
- v2 hash index: at native 16K, mean/p95/max successful probes fell from 24.879/111/340 to 1.496/4/20 — source: `DECISION.md` (§5, line 155).
- GPU readiness: padded-r192 graph 933,219,840 parameters; two arms completed 4 finite updates each in a 95.313-second run; peak reserved CUDA memory 17,809,014,784 B (r128) and 17,788,043,264 B (r192) — source: `DECISION.md` (§6, line 169); cross-checked in `qualification/READINESS_RESULTS.md` (line 13) and `qualification/EXECUTE_v1_AGGREGATE.json` (`training_graph_parameters`).
- Validation state: 6 Tick-tested source hashes matched, 27 qualification artifact hashes matched, 6 tokenizer index candidates, `actual_fit_qualified: false`, no SC64 session started, no git push — source: `FINAL_VALIDATION.json` (lines 24–57).

## What remains unproven (per the study's own OPEN list)

- Actual champion linked/loaded allocation lifetimes — source: `README.md` (line 34); `DECISION.md` (§7 OPEN, line 194).
- Physical non-128 head, streaming and tied-input execution on the N64 — source: `README.md` (line 34).
- A representative, admitted source-disjoint corpus; matched multi-seed trained BPB and answer quality — source: `README.md` (line 34); `DECISION.md` (§5, line 147: the 14,808,685-byte candidate file is CANDIDATE_ONLY, source-skewed, ASCII-filtered).
- Final generated English bytes/second on the N64 — source: `README.md` (line 34); `DECISION.md` (§6, line 175: no actual generated-text throughput or independent answer quality measured).
- Unknown peak, trained quality and streamed wall time in the 120-row matrix stay unmeasured; the matrix is a candidate screen, not a measured quality Pareto frontier — source: `README.md` (lines 29, 74); `DECISION.md` (§2, line 33).
- v2 training launcher is source/CPU readiness only: not GPU-executed or fault-injected against a real lease — source: `DECISION.md` (§6, line 173).

## Spot-checks performed (this receipt, SCO-578)

1. Original 24-arm CSV hash `81e7c83f…90576` — matches `RECEIPTS.json`.
2. Native English16K 32,915 tokens / 4.674161 assistant bytes/token — matches `tokenizer/REPORT.md` line 23 and `tokenizer/aggregate_results.json` line 1449.
3. GPU readiness 933,219,840 parameters — matches `qualification/READINESS_RESULTS.md` line 13 and `qualification/EXECUTE_v1_AGGREGATE.json` `training_graph_parameters`.

Boundaries honored: no file under `experiments/teacher_transfer_v1/tokenizer_lab_v1/` was read or touched; no new computation; active model selection, ABIs and tokenizer artifacts unchanged.

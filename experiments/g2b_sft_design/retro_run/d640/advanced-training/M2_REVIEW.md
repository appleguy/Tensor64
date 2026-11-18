# M2 final independent review

Reviewer: /root/d640_final_m2.
Method: read-only Desktop Commander inspection of the final synthesis, source/saturation records, implementation, tests and validation receipts. The reviewer ran no duplicate tests, models, GPU jobs or console actions and made no edits, commits, fleet messages or ledger mutations.

## Verdict

ACCEPT for the scoped research and implementation deliverable.

Sequence-512 is complete. Plain CE is the selected post-training default. The tested LFM3 top-32 KD configuration stays parked. Later architecture/optimizer/QAT changes remain subject to model-coherence acceptance. This review does not certify generated coherence, general KD inferiority, training-seed robustness or packed-N64 numerical equivalence.

The reviewer requested one wording correction: distinguish the selected explicit --kd-weight 0 flag from the historical CE command, which omitted the cache and did not pass that flag. The parent applied this correction before finalization.

## M1 closure

| Item | Verified closure |
|---|---|
| C1 | Actual accumulation 32 / 262144 tokens per update is separated from the unexecuted accumulation-16 profile. No second resume is proposed. Both exact profiles are checked. |
| C2 | Teacher-forced CE, generated stopping, fake-QAT, prefix recompute, packed parity, VRAM allocation and timing scopes remain distinct. Sequence/data/batch/schedule confounds are explicit. |
| C3 | R95/R96/R97 each cover T1–T8 with eight queries. R98 has five focused queries. KD stability is reset after the local default change and closed by R97/R98. Reused URLs are not independent replications. |
| C4 | Existing M1 and closed b-75xmk integration are preserved. Current M1 audit/M2 are attributed honestly, not invented queued returns. The parent records the final delta integration. |
| C5 | Independently counted 533 source rows, 470 unique URLs, 204 searches and 529 numbered notes. All final 25 source IDs resolve to notes with the indexed URL. |
| C6 | Full-vocabulary student log-softmax is distinguished from full teacher KL. Missing teacher support/mass is not claimed recovered. Generic Nemotron and LFM3 cache pipelines are not conflated. |
| C7 | Research completion is separate from generated-answer and packed-runtime acceptance. No new training arm is proposed. |
| C8 | All three stages have ranked concepts with effect, risk, cheapest check and evidence tier. External results remain qualified proxies. |
| C9 | Pairing, metric definitions, denominator differences, one-seed/SFT-base scope and source-provenance limits are preserved. Plain CE follows the local evidence. |

## Statistical review

The audit matches IDs, verifies mismatch partners and condition-specific token counts, rejects malformed/nonfinite/duplicate data and stale means, then resamples paired KD-minus-CE differences. Equal-item and token-weighted metrics are separately labeled. It uses 2000 paired draws, seed 0 and the original KD row order, matching the scorer's percentile convention.

Panel391 answer delta is +0.012376946 with interval [0.005475557, 0.019463269], favoring CE on these saved items. Heldout200 answer delta is +0.015930929 with interval [-0.002115902, 0.033380412], leaving that difference uncertain. EOS-NLL deltas are positive on both panels. Separate-arm CI overlap is not equivalence; item bootstrap is not training-seed variability.

EOS is reference-terminal NLL, not a stop rate. Projection coverage is an entry-count ratio, with probability mass unknown. Alignment's denominator is teacher positions, not student labels. The inspected scorer imports SEQ=256; historical-source-byte uncertainty is retained. The comparison is one extra epoch from an SFT checkpoint.

## Implementation review

- verify_launch_config.sh requires unique exact fields, rejecting prefixes, duplicates, missing fields and multiline ambiguity. Its scope is the explicit wrapper interface.
- test_inline_sft_objective.py reaches real sft_open.main using a tiny CPU model and analytical gradient oracle, including unequal masks, cache-free microbatches, KD weight zero and microbatch equivalence.
- audit_kd_ce.py uses only the standard library and reads saved files; it neither loads weights nor writes remote files.
- test_audit_kd_ce.py covers pairing, invalid data, stale summaries and interpretation/provenance risks.
- verify_all.sh runs only the guard and focused CPU suites. It invokes no training job, server, remote scoring or console command.

The independent review found matching source hashes for the tested guard, inline test, sft_open.py and run_d640.sh. The saved initial receipts showed 18 tests plus eight audit tests passing.

Parent verification after review: the convenience entrypoint passed all 26 tests, rc=0, with 6721.676 ms wall, 5331.765 ms CPU and 79.32% of one CPU core-equivalent. See validation/verify_all.json and verify_all.log. The reviewer explicitly allowed this one-time entrypoint verification without a new review cycle.

## Remaining scope

No reviewed source establishes a target gain for router replacement, Engram optimizer changes, averaging or QAT redesign. The weaker hashed-table report is labeled and does not change the selected intervention. The next model-quality step is generated-answer/stopping and exact packed evaluation of the selected CE checkpoint. No additional broad research, KD sweep or review dispatch is required.

The parent completes the own-path commit and delta integration to tensor64-lead/t-train.27; these operational receipts are recorded separately in INTEGRATION.md.

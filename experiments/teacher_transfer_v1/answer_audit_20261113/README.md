# Answer audit: evidence gate

`inventory.json` is a reproducible local-file inventory, not an answer-quality result. Regenerate with `python3 audit.py inventory /Volumes/NVM/AI_Agent_Runtime/tmp/t64-seeds > inventory.json`. Paths in the inventory are relative to that root. Hashes bind every discovered generation and summary file; sampler is recorded as reported, not inferred from folder names. Full checkpoint identities, generation hyperparameters, scorer revision and sampling RNG are not present in these summaries and remain unverified. Model weight files were not hashed or loaded. Private teacher_transfer_v1 contains historical model/evaluation files, but the bounded local search found no corresponding panel reference bundle there.

`panel-sqce11g` contains 40 rows labelled heldout with stored non-null F1, but neither reference text nor stable dataset IDs are present in the output files. Slice2 recovered their model-authored references and IDs from the admitted review bundles; see LINEAGE.md. Exact prompt-string joins against the loop-sqce11 95/305 partition show 0/40 matching evalq and 10/40 matching trainq; 20 general rows lack F1 and the summary's zero is not a measured answer score. Eight history prompts duplicate heldout prompts across categories; do not treat the categories as independent. This matching is case-sensitive exact identity, not semantic exposure or evidence of dataset independence. It does not establish that the remaining 30 are unexposed, or that references are independently human authored. No independently human-referenced score for a supposedly held-out subset is justified from these files. Panel sqce/sqmix/sqmixall greedy and t75 outputs exist for seeds 11–14, not seed 15; inventory records every discovered run. Existing loop seed 11–15 results remain unresolved: mix−ce loop difference −1.263 pp, CI [−5.684,+2.526] pp; do not select a teacher default.

## Missing-data manifest / collection gate

- Fixed-95 source IDs and both reference variants are now recovered with an exact ordered G2-B source join; see LINEAGE.md, `evalq_lineage.py`, and `fixed95_lineage_receipt.json`. Independent human reference verification, authoring/license lineage and exposure are still unresolved. Verify any stored per-row F1 against exact original scorer and references. Stored rounded F1 is not independent provenance.
- The next bounded prompt/reference audit (rows 16–30) records source checks, formatting correction, and runtime-dependent unknowns in [REFERENCE_AUDIT_16_30.md](REFERENCE_AUDIT_16_30.md). It is model-performed and does not validate gold or holdout status.
- The following bounded audit (rows 31–45) records source-backed fact checks and runtime/format caveats in [REFERENCE_AUDIT_31_45.md](REFERENCE_AUDIT_31_45.md), with the same limits.
- The next bounded audit (rows 46–60) records source-backed factual checks, explicit format compliance and remaining ambiguities in [REFERENCE_AUDIT_46_60.md](REFERENCE_AUDIT_46_60.md). It is model-performed preliminary review, not gold or holdout validation.
- The next bounded audit (rows 61–75) records source-backed factual checks, explicit format compliance and runtime-dependent caveats in [REFERENCE_AUDIT_61_75.md](REFERENCE_AUDIT_61_75.md). It is model-performed preliminary review, not gold or holdout validation.
- Recover full train and teacher exposure manifests, including semantic/near-duplicate and upstream pretraining exposure limitations; exact non-overlap is necessary, not sufficient. Authenticate the 95/305 partition against the training manifests, not only its labels.
- Recover checkpoint digests, actual training seed, generation code and full settings, sample seed and output hashes per run. Establish consistent question IDs and exact one-to-one joins for all runs. Scope matched arms and seeds before examining quality, with no configuration selection from observed scores.
- Ask the existing GPU coordinator, under its own admission/queue policy, to collect any missing paired outputs on a frozen independently human-referenced held-out panel for all predeclared arms and seeds 11–15 at the same pinned generation settings; retain failures and raw private outputs. This lane launches no inference. Supply private structured inputs below only after provenance and exposure review. The 95 loop outputs can be scored without new inference if authentic independent references and exposure evidence are recovered.

## Offline scoring contract

`python3 audit.py score PRIVATE_INPUT.json` expects a JSON object: `reference_provenance` = `independent_human`, `reference_source_sha256`, `exposure_source_sha256` (64 lowercase hex characters), `references` list of `{id,reference}`, `exposed_ids` list, `arms` list of exactly two distinct arm names, `seeds` list, and `runs` containing each arm × seed exactly once. Each run has `arm`, `seed`, `checkpoint_sha256`, `source_sha256`, `base_checkpoint_sha256`, `architecture_sha256`, `tokenizer_sha256` (all 64 lowercase hex characters), `generation_settings` object and `outputs` list of `{id,answer}`. Settings require sampler (`greedy` or `t75`), positive integer `context_tokens` and `max_new_tokens`, and SHA-256 values `prompt_template_sha256` and `decode_impl_sha256`. Duplicate checkpoints across runs and differing base checkpoint, architecture, tokenizer or settings are rejected. Source hashes and human independence are declarations and must be independently verified; the scorer cannot establish either. IDs must refer to exact question identities, not positional rows. Refuse absent references, duplicated IDs or runs, overlap, missing or extra keys, missing runs/provenance, or unequal settings. No raw text is emitted.

Metric is lowercase Unicode word-token multiset F1, not the recovered legacy scorer and not a factuality metric. Calculate fixed-prompt mean per training seed, then paired arm difference, with exact percentile bootstrap over seed clusters (not prompts). Small seed counts have weak uncertainty; intervals condition on the frozen prompts. Never interpret these intervals as prompt-population uncertainty. Diagnostic human inspection is private and qualitative only.

Test: `cd experiments/teacher_transfer_v1/answer_audit_20261113 && PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v`.

### Fixed-95 blind descriptive review

The frozen protocol is `BLIND_REVIEW.md`; the private v2 packet and its
separate key are recorded in the lead plan of record. Each independent reader
returns UTF-8 JSONL: one row per item with `item_id`, `responsiveness`,
`coherence`, and `repetition` (each `yes`, `no`, or `unclear`), optionally a
string `comment`. Do not send the key to readers. Reader independence is an
operational requirement, not something file validation can prove.

When preparing a new packet, `blind_packet.py` accepts only the frozen protocol
bytes (SHA-256 `d47ada5dc38a2941a5ee168c4673d7bbc0048bfb25c9fbeccb20c26efb7b8ec3`)
and copies them to `review/PROTOCOL.md`; the collector verifies that copy against
the private manifest. Packet creation is exclusive: choose a new private output
directory and distribute only its `review/` subdirectory. Existing packets are
not rewritten by this code path.

After both reviews are fully complete, run:

```sh
python3 blind_collect.py --packet /private/path/review --key /private/path/key \
  --reader1 /private/path/reader1.jsonl --reader2 /private/path/reader2.jsonl \
  --out /private/path/summary.json
```

Run the command from this directory. It checks packet, mapping and protocol
hashes and rejects unknown, duplicate, missing or invalid ratings. It reports
reader agreement and separate per-reader, paired-seed counts, including unclear;
it does not adjudicate, calculate factual accuracy, or pick a teacher. Keep the
output and ratings private. Results describe prior-used development questions,
not a clean holdout; execution and checkpoint provenance limitations apply.

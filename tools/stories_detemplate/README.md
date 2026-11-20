# Tensor64 SimpleStories de-templating

Standalone Go JSONL utility. **Never modifies the input corpus or training bins.** Works on the combined `stories.jsonl`, whose first 2,115,696 records are SimpleStories and final 556 are human public-domain stories. Output is `{"text":"..."}` per line.

## Analyze and build

From the Tensor64 repository root, with all temporary compilation files on NVM:

```sh
export GO111MODULE=off
export GOCACHE=/Volumes/NVM/AI_Agent_Runtime/tmp/go-cache
export GOTMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp
export TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp
IN=/Volumes/NVM/Tensor64-Private/working/fresh-run-20261119/raw/stories.jsonl
OUT=/Volumes/NVM/Tensor64-Private/working/stories-detemplate-20261119

go test ./tools/stories_detemplate
go run ./tools/stories_detemplate -mode analyze -in "$IN" -outdir "$OUT" -sample-mod 106
go run ./tools/stories_detemplate -mode filter -in "$IN" -outdir "$OUT" -near full -protect-after 2115696
```

After building, run the offline tokenizer sample counter from the lane directory with the **frozen** `d640-8k-frozen/tokenizer.json`, then run `-mode analyze -in "$OUT/sample_after.jsonl" -sample-mod 1 -analysis "$OUT/after_analysis.json"` and `-mode report -outdir "$OUT"`. The report step refuses to run without tokenizer sample metadata.

### What is measured

- Exact raw-text duplicate count over **all input records**, using a 128-bit per-record digest, not whole-file hashes.
- Approximate candidate discovery on a deterministic uniform 1-in-106 sample (~20,000 documents). Each 6-10-word phrase counts at most once per document. Stopword-only phrases are ineligible; frequent openings and closings use normalized sentences. The top 200 phrases are exported with sample and scaled document frequencies.
- A lexical **heuristic** for overt moral endings in the last 450 characters. This is not a semantic label or a human-validated estimate.
- Full-pass candidate near-duplicate rejection with **exact** 5-word-shingle Jaccard >=0.8, using stable one-permutation LSH of eight disjoint buckets, four minima per bucket and up to two bucket representatives. This favors bounded-memory runtime over all-pairs coverage. Every near-duplicate **drop** satisfies exact Jaccard; some true near duplicates can be missed. Seeded synthetic threshold-recall test: 196/200.
- Greedy motif/opening/closing cap with configurable `-max-df-share` (default 0.005). A conservative absolute count is based on 70% of full input size. `-cap-count` overrides this, and protected human originals are exempt from motif rejection. The report shows the *actual* monitored kept-document share, which must be checked: fixed counts are not a mathematical guarantee when final kept count differs greatly.
- Separate 20-story reservoirs of full kept/dropped examples, plus independent input/kept samples for frozen tokenizer exposure. Token totals are scaled estimates, never full tokenizer passes.

### Limitations

Phrase discovery is sampled and limited to the 5,000 highest-frequency hash candidates; the 0.5% cap only applies to **monitored** phrases/openings/closings. LSH near-duplicate recall is approximate, not exhaustive all-pairs. This is an input-corpus preparation filter, not an on-topic model-quality result. Do not replace bins or change training solely because this file exists.

# Host speculative-acceptance replay

This harness measures whether a draft proposal matches a target model's greedy
continuation. It does not measure a batched verifier or predict Nintendo 64
latency.

## Inputs and target

`experiments/t64_quality/specdec_acceptance_v1.py` reads a `docs.jsonl` panel
and its manifest. By default it uses the Stage A clean documents named in the
task handoff, selects up to 64 documents with deterministic domain
stratification proportional to manifest bytes, and takes one initial
UTF-8-safe 1,024-byte window from each selected document. The selection is
ordered by `SHA256(doc_id)` within each domain. It writes no prompt text, target
text, or document IDs to the result JSON; provenance is represented by input
file hashes and a selected-ID-set hash.

The reference target is Dory 1.0 4B through
`experiments/dory_ref/dory_ref.py`, on PyTorch CPU, with exact MXFP8-to-BF16
weight dequantization and the requested loop count. The task run uses no more
than four CPU threads and `nice 10`.

## Replay and metrics

For each window the target generates one fixed greedy continuation. The replay
then tests prompt-lookup drafts with n-gram sizes 1, 2, and 3, for proposal
widths k=2, 4, and 8. Lookup searches the prompt plus already accepted target
tokens for the most recent earlier occurrence of its current suffix and copies
the following tokens.

At each verify step, replay compares draft and target tokens left to right. A
mismatch ends that step's accepted prefix; the target correction token advances
the reference sequence. A fully accepted proposal advances through its accepted
tokens and the next target token. `acceptance_given_reached` is the accepted
count divided by positions reached after all earlier proposal positions in
that step matched. `accepted_prefix_histogram` records the number of accepted
tokens per verify step. Proposal timing is measured as host CPU time around the
lookup call; the lookup has no neural MACs. The target is generated serially,
so these figures do not measure multi-position target verification, KV rollback
cost, N64 RDRAM use, or N64 time.

## Running

Run from the repository root with the configured local Python. Supply an output
path under `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/multi-position-study/`.
The default sample is 64 windows and 64 target tokens per window; set
`--max-windows` only when a different, explicitly reported sample size is
needed. CPU threads are clamped to the four-thread task limit.

The unit tests cover UTF-8 window boundaries, lookup, accepted-prefix accounting,
target-token conservation, and deterministic stratification. The run artifact
contains aggregate HOST metrics and hashes only, never raw document text.

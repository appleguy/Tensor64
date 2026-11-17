# t-train.18 leakage audit (2026-11-14): ids and counts only, no dataset text

## Protected sets (sealed read-only copy + SHA-256 manifest under Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1)
evalq95 (95), fixed95 (95 questions + model-written references), panel391 (391), blind screen128 (128).
These are development sets used for selection, so none is a clean final holdout; they are protected against known training overlap only.

## SFT sources (eval_overlap_inventory.py, exact normalised match + longest shared 8-word window)
Sources: admitted, sqce, sqqwen, sqnemo, s4replay. Result: 0 suspect rows in every protected set.
(Items under 8 words are caught by the exact check only.)

## Pretrain families (scan_protected.py: protected 8-word hash index, streamed over the train shards)
| family | documents | docs with 8-word hit | protected items touched |
|---|---|---|---|
| instruct | 128,000 | 3 | evalq95 2, fixed95 19, screen128 8 |
| tinystories | 371,000 | 0 | none |
| fineweb | 113,000 | 0 | none |
Short (<8 word) items matched inside tens of thousands of documents in every family; this is a phrase-level match, not a leak signal, and is reported but not used to exclude.
Suspect (excluded from clean scoring): evalq95 indices 82, 87; fixed95 reference indices 11, 51, 70, 72, 73, 80-88, 90, 93, 94 (20 items); screen128 qa items (8; both teachers tied at 2.0 on qa, so the exclusion does not change the Qwen-Nemotron gap).

## Effect on the Qwen-vs-Nemotron KD pair (5 seeds 19,13,14,11,12; pair95_clean.py)
loop rate nemo-qwen: full +0.0168 CI[-0.0274,+0.0632], clean +0.0215 CI[-0.0237,+0.0667] (inside the +-0.05 band both ways).
fixed95 pooled BPB nemo-qwen: full -0.0089 CI[-0.0174,-0.0001], clean -0.0040 CI[-0.0124,+0.0045]: the small Nemotron edge is not robust to excluding suspect items.

## Limits
- Overlap is lexical (normalised text, 8-word windows); paraphrase leakage is not detected.
- Pretrain streams were read from the original uint16 shards through the source tokenizer (round-trip checked by stream_documents).
- fixed95 references are model-written, not human gold.
- E3 v2 resume jobs are not covered by a separate scan: they train on the same data_nr shards scanned above.

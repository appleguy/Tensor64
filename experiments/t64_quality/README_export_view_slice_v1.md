# Token-only view slice export

`export_view_slice_v1.py` creates a bounded train/validation export from a
`t64-document-superset-root-v1` root and a sorted train/general view. It reads
the root's token file sequentially, writes whole documents in ordinal order,
rebases the start/length span arrays, and checks the root, view, tokenizer, and
output hashes. Train output uses consecutive `train_0000.bin`, `train_0001.bin`,
... shards of exactly 25,000,000 `uint16` tokens each; the train budget must be
an exact multiple of that size. Train span starts are global token offsets, so
a document may cross a shard boundary. `export_manifest.json` records each
shard's hash and cumulative token count. Its `prefix_650M` entry contains the
SHA-256 of the concatenated first 26 shards when the export has at least 650M
train tokens, and explicitly marks that prefix unavailable for smaller slices.
Train and validation source shares follow the view receipt's
`target_tokens_by_source` weights. Validation uses holdout bit 0; locked-eval
(bit 1) and persona (bit 2) documents are excluded from both outputs.

Example:

```sh
python3 experiments/t64_quality/export_view_slice_v1.py \
  --root /Volumes/NVM/Tensor64-Private/working/t64-corpus/g1_root_20261018 \
  --view-receipt /Volumes/NVM/Tensor64-Private/working/t64-corpus/g1_view_capped_20261018/train/train_general.view_receipt.json \
  --tokenizer /Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/frozen8k_tokenizer_with_metadata_v1 \
  --output /Volumes/NVM/Tensor64-Private/working/t64-corpus/pod_slice_test_20261020 \
  --train-tokens 650000000 --val-tokens 5000000
```

The output contains only `uint16` token IDs, global-offset document spans, aggregate
provenance, `LICENSES_AND_PROVENANCE.md`, and `export_manifest.json`. It includes
no raw text, URLs, or per-document metadata. Output directories are create-only;
the root and view remain unchanged. The manifest hashes every payload and
license file; its own hash is returned by the command because a file cannot
contain its own SHA-256.

Focused CPU tests:

```sh
python3 -m pytest -q experiments/t64_quality/test_export_view_slice_v1.py
```

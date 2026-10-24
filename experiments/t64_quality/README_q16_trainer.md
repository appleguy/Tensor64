# Q16 trainer support

`train_t64cs.py --data-dir <export> --data-format raw` accepts the token-only
directory from `export_view_slice_v1.py`: `train_0000.bin`, `train_0001.bin`,
... are concatenated logically in shard order, and `val.bin` supplies every
validation source. The raw loader maps the shards as `uint16`; it reads
contiguous windows across shard boundaries and does not load or require the
document-span arrays. EOS ID 0 is ordinary token data for this sampler, so
exported EOS-terminated documents remain represented in the stream.

When `export_manifest.json` is present, the trainer requires
`tokenizer.dtype == "uint16"` and requires its declared `tokenizer.vocab_size`
to equal the loaded tokenizer length. Every sampled training and validation
window is also checked to ensure its largest token ID is below that tokenizer
length; because the data is `uint16`, token IDs cannot be negative. The loader
does not scan the entire export, validate shard lengths against
`TRAIN_SHARD_TOKENS`, or verify manifest hashes. The exporter records those
properties in its manifest. Legacy raw datasets retain their existing file
names and checks.

Use `--arch '{"head_rank":128}'` for A9 (separate dense input embedding plus
rank-128 output factors), and add `"head_tied_input":true` for A3 (the same
rank-128 factors also provide input embeddings). A2 uses the default tied
dense head. A0' uses the default tied dense head with a tokenizer/export whose
vocabulary length is 8192.

`--ckpt-at-tokens 6000000,24000000,...` writes model-only
`ckpt_tok_<threshold>.pt` files the first time cumulative `tokens_seen` reaches
or passes each threshold. This is independent of step checkpoint intervals;
progress rows already record realized `tokens_seen`, including the actual
overshoot when a step crosses a threshold.

`q16_batch_plan_v1.py <16k-bytes-per-token> <8k-bytes-per-token>` reports
nearest integer batch sizes for A2/A3/A9 and A0' at the default 131,072-byte
per-update target. Pass `--bytes-per-update` or `--seq-len` to override the
defaults.

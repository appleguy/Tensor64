# Q16 G1 ROOT/SELECT/EXPORT builder

`build_q16_root_select_export_v1.py` creates a deterministic, token-only Q16
training export from the frozen G1 `train/general` view. It verifies the frozen
root, view, tokenizer, and heldout-candidate hashes, selects documents by the
`q16-train-select-v1` SHA-256 key, and writes EOS-0 terminated `uint16` train
shards in the same `train_0000.bin` plus global `train.doc_spans.*.npy` layout
used by `export_view_slice_v1.py`. Its added byte/token arrays and receipts let
the training runner batch by bytes and find the 20/80/200/800 MB checkpoints.

This is a separate module so the existing 8K exporter and its output stay
unchanged. It reuses that exporter’s safe-child, JSON, manifest-SHA, and file-SHA
helpers. Python is appropriate because the conversion uses Hugging Face
`tokenizers` and NumPy memory-mapped corpus arrays.

The adjacent leakage audit and regression helpers also stay in Python: they reuse
the existing JSONL/document-normalization path and emit the same manifest and
hash receipts. They are CPU-only data checks, not a new training runtime.

Output directories are create-only and assembled in a sibling temporary
directory before publication. The export contains token IDs, span/index arrays,
hashes, and aggregate receipts; it does not contain decoded source text.
`selected_training_source_receipt.json` binds the exact selected document hash
list to `export_manifest.json`; run the copied disjointness gate with the export
directory as the working directory because that gate resolves the listed
sidecar filename relative to the current directory.

The builder is intentionally pinned to the frozen G1 root, train-view index,
heldout candidate, 8K tokenizer, and Q16 tokenizer listed in its constants. Its
synthetic tests patch those pins to temporary fixtures; they never read the
private G1 corpus.

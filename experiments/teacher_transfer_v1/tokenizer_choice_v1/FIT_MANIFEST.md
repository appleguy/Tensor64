# Tokenizer fit v3 manifest

Run `python3 build_fit_manifest.py` to snapshot the fit inputs under the private `tokenizer_choice_v3/sources/` directory, verify their SHA-256 pins, and reproduce `fit_v3.jsonl` plus `manifest.tsv`. The manifest maps each row ID and text hash to a pinned source file, family, category, and UTF-8 byte count. Composite `source_family` values use `|`-separated membership labels; containment checks must test each label independently. The corpus and source snapshot are intentionally not committed.

# english_probes_v1 — authored English probe fixture (eval-only)

- Provenance: AUTHORED_SYNTHETIC, eval-only, never train. Do not admit these texts into any training corpus or tune on them.
- Author: local GLM agent (CEO run), SCO-642 continuation, 2026-11-04.
- Total items: 288 across 9 categories.
- dialogue: 32
- factual_explanations: 32
- markdown: 32
- numbers: 32
- proper_names: 32
- prose: 32
- punctuation_heavy: 32
- short_instructions: 32
- whitespace: 32
- Each item is 20-600 bytes of ordinary ASCII (allowed bytes: 9, 10, 13, 32-126 from `candidate_abi_v1.json`); no reserved `<|t64_NAME|>` spellings.
- No exact duplicate texts; none equal to an existing `PROBES` entry in `study-v2/tokenizer/study.py`.
- Phone-like numbers are fictional (555 range); names are public, historical, or invented; no real private individuals' contact data.
- SHA-256 of `english_probes_v1.jsonl`: `8b520be92ce1d52d3410b9100e37c4a403963f8a5934e95ea6e6936cf710fb36`

# Frozen pretokenizer stress plan: LFM2.5-24B Base vs LFM2.5 post-trained

2026-11-02 synthetic ASCII only; no private training text, GPU, source-role or pretrained weights, no new student tokenizer. The original 24B Base (SHA `c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689`) has same ordinary BPE merge/vocab and all source AddedToken IDs as LFM2.5-8B/24B post-trained (SHA `695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41`) but a different Split pretokenizer regex. The older 4,879-document diagnostics observed equal *aggregate* C_s, not proof of token sequence identity.

Predeclare synthetic deterministic panels:
- 1,024 whitespace/newline fragments with `'\r'`, `'\n'`, `'\r\n'`, `'\t'`, repeated spaces and nonempty flanks;
- 1,024 English contractions and apostrophe cases with old and new pretokenizer alternative boundaries;
- 1,024 code/log/JSON/URL fragments, distinct punctuation and adjacent digits;
- 1,024 fixed-seed mixed grammar compositions from the above. All strings ASCII and exclude source special spellings; no hallucinated model generated content.

On every string, compute original source tokenizer encode/decode losslessness for each model, exact emitted ID-sequence equality, exact decoded byte-boundary equality and token-count difference. All fixtures must be ASCII; original native 24B Base and post tokenizer files SHA pinned, neither source changed. Record aggregate per stratum and 2-byte hash of deterministic generator no raw text. If any differences, identify a few *synthetic* sample structures only, no private corpus. Never conclude improved teacher likelihood, quality, KD or student vocabulary from these measures.

Output create-only aggregate and source SHA receipts. Retain through at least Nov 30 2026. Existing SCO-396 issue owns application.

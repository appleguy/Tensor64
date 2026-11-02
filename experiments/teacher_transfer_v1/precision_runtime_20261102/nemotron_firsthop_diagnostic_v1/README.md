# Nemotron v2 optimized ASCII16K student: first-hop reachability audit

2026-11-02. Existing Tensor64 SCO-396 / SCO-413 lane, CPU and source-tokenizer-only, no teacher inference, model weights, student training, GPU or lease changes.

## Why an individually optimized student can have zero one-hop incoming native IDs

The historical first-hop adapter projects each complete original native teacher output token to the **longest student ordinary token whose raw bytes are a prefix** of the teacher output bytes. A student byte string may not prefix a single native teacher token, yet have a valid teacher probability through two or more source token steps. Alternatively, a student string can prefix one or more native tokens but lose all first-hop assignments to a **longer student token** due to the deterministic longest-prefix tie rule. The scalar mapping is an approximate, mass-preserving first-hop partition; it is neither exact canonical student BPE likelihood nor guaranteed probability alignment at arbitrary text prefixes.

The v2 student optimizer trained its BPE merges **inside original teacher-emitted pieces** on a source-group-blocked research design sample, but did not require student token bytes to equal an original native token, or preserve all teacher boundaries during full-document inference. Its objective was teacher boundary coverage plus a compression term. That does not mathematically guarantee zero first-hop gaps and is not posterior-aware. Do not present the current selected v2 prototype as globally optimized for actual teacher KD quality.

## Executed aggregate result

Original Nemotron student SHA-256: e9557e6aec7aa11b2d845a3a89d03ddc3663318e7cba1426d2120a13289a503f.
Original source tokenizer SHA-256: 623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7 (Nemotron **Base** tokenizer).
Original static full native-head private map SHA-256: c1b838bfba9ef3d15540af60a7f70f765eb495f9c704f95d612071cc6b2f1dbb.
The script checks these original pins and independently reads the original native token raw-byte vocabulary and per-source-ID mapping.

| Diagnostic metric | Observed |
| --- | ---: |
| Ordinary student token IDs | 16,382 |
| No first-hop incoming source ID | 313 |
| No full-piece prefix in any single native ordinary output token | 245 |
| Has one or more native output tokens beginning with student piece but shadowed by longest-prefix route | 68 |
| Zero-first-hop IDs exactly byte-identical to a native piece | 0 |
| Zero-first-hop IDs actually emitted on old 713-document research panel | 129 |
| Zero-first-hop emitted occurrences / all ordinary student-token occurrences | 326 / 161,874 (0.201391%) |

Write-once safe aggregate: RESULTS.json, SHA-256 8f04bfc91b96fdc44784cf158fd31b02d409494d11e9c8d0ae40cbae2b98d3d1. No private tokenizer JSONs, source texts, raw token strings, per-ID map arrays or individual example IDs are committed.

The occurrence fraction is an observed **student token count on a reused research-only sample**, not the teacher's posterior mass or a fresh semantic/publisher-disjoint acceptance set. Zero incoming first-hop count is also not a measure of exact source continuation probability, because teacher distributions are conditional and can generate multiple native tokens.

## Next discriminating experiment

1. Verify the actual **post-trained** Nemotron checkpoint native tokenizer and source-output-ID parity against the Base tokenizer used for this map. Historical success loading single-card Nemotron Base IQ4_XS and Q4_1 does not establish post-trained full-head fidelity.
2. On an independently qualified, source-clean scored panel, measure source-native full-head probabilities, explicit residual/EOS and source/student canonical byte-prefix identity.
3. Implement/check exact or bounded conditional multi-native-token scoring on the 245 non-prefix class; compare to the approximate route and a compact 257-way byte/EOT auxiliary interface. Include the 68 shadowed tokens as a separate error class.
4. Use **posterior-weighted** candidate vocab reallocation only after actual mass/gradient/sequence-cost evidence and a fresh objective/validation split; compare each modified student to the existing v2 and a CE-only control at equal source bytes and compute. Preserve original prototype and hash permanently as prior research.

Scope and retention: never overwrite historical tokenizer/map files. Preserve original private research outputs through >= 2026-11-30. To reproduce on the Mac, run with the existing Tensor64 corpus acquisition venv:

    /Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/.venv/bin/python audit.py

Tests:

    /Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/.venv/bin/python -m unittest discover -s . -p test_audit.py

The script refuses to overwrite a mismatched result. It does not load model weights, run a GPU teacher, alter any active session or create a new mission.

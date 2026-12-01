# J4 primary scoring handoff — HOST / UNCLEAN

The running KD1997 arm must finish successfully and release its own GPU1 lease before a new scoring admission. This document is preparation, not launch authorization, an executable supervisor, or evidence of completion. Do not rerun completed training or use GPU2 for the preregistered primary comparison.

The previous GPU1 Stage A supervisor is `E:\Tensor64\sco339_eval_20261101\SCO339_GPU1_STAGEA_SUPERVISOR_V1.py`. Its historical paths and sequencing are useful references, but it is bound to original checkpoints, a past deadline, and an old admission implementation; it must not be run unchanged. The J4 scoring supervisor still needs construction and control-flow verification against the current canonical admission and lease procedures.

Use the frozen scorer `student_bpb_v1.py` SHA-256 `b36a1ee0e50748b73def3606d885b12cf0ffab2d8913712d885c49b196881f7f` and generator `student_generate_v1.py` SHA-256 `163e62d9aa090dbc26c86597a1e81bd157288db83ddd27d3a01e2d5cfa01c5c5` from `E:\Tensor64\sco339_eval_20261101`, with their pinned source closure. The selection root is `E:\Tensor64\sco266\eval_stagea_20261030T0500Z\data\selection` and its manifest is the adjacent `selection_manifest.json`, SHA-256 `fd57fbbaea35d61a927b71a006fa70e1cf302e16fab23455d1f461f6f24d0881`; 499 documents and 2,588,362 bytes. The scorer validates the manifest and actual document bytes. Tokenizer `E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json` SHA-256 `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`; prompt panel `E:\Tensor64\sco339_eval_20261101\UNCLEAN_prompt_rubric_v1.json` SHA-256 `807795bdbbc6542f246095fd231d55bb1cbde98a045b1029e4bbee6879ae9412`.

Checkpoints under `E:\Tensor64\sco339_j4_20261102`:

- `1996_CE\final.pt`: `36aabb2aa8d33c44d09aa94605c1de3c1ebbe70ed804ebfee22159e2d6de84e7` (lead's twice-computed hash).
- `1996_KD\final.pt`: `00077c09df1c1f698dc3236eb5e40af239a7ddf4d8b1c4e78f0ea917490e4301`.
- `1997_CE\final.pt`: `1fae4879c4a629312af1da32a950c4206527bbb1bc397df28937c986e533bcfd`.
- `1997_KD\final.pt`: pending completion and verified hash; do not infer one from `latest.pt`.

Before launch bind all four current checkpoint hashes, completed training and lease-release evidence, scorer and model source closure, frozen analyzer and prompts into an isolated one-shot supervisor. Verify the paired document receipts with `sco339/j4_selection_preflight_v1.py` and use the preregistered 10,000-resample seed 20261101 analysis and mean of the two within-seed KD-minus-CE deltas; a single-seed pass field is not the two-seed gate. Generate both conditions for each checkpoint and apply the registered repetition and manual rubric checks. Record independent hashes, fresh current GPU1 admission, canonical lease, bounded stop and release. No Stage B or lockbox scoring.

Residuals: 178 train / 4 validation legacy hits unresolved; 297 train / 2 selection lexical exclusions without independent disposition; semantic, near-duplicate, source-family and all-turn audits incomplete. Dense CE versus chunked KD head remains an implementation comparison limit.

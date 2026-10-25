# Public item sets against the Q16 training mix: containment (t64-codesign, 2026-10-25) - INTERIM

Status 2026-10-25 11:13 PDT: SCAN RUN, results in section 5. Tools were built and tested and the flag rule was DECLARED (section 3, commit 2dc4950f) BEFORE any scan result existed; the rule was not changed afterwards. mac-lead lifted its hold at 11:05 (peer mail, owner direction relayed; direct conflicts only) and was told before the start at 11:11.

Label: INTERIM until the final training mix of the distillation trial is frozen (the shard list of the student arms is still UNKNOWN; this note scans the Q16 head-screen mix, which is the only complete, hashed training mix on the Mac). All counts are LOWER bounds: exact matching misses re-spelled, re-OCRed and paraphrased copies.

## 1. Reference text (the training windows)

- Source: `/Volumes/NVM/Tensor64-Data/q16_root_20261024/export` (schema t64-public-token-slice-export-v1, export manifest sha256 `8ad1a062a00622dab959b33a62c0a8ba6c6e3af4292184f1baf976d8afca0d4f`): the complete selected Q16 head-screen training mix, 219,260 documents, 218,600,281 tokens including EOS, 900,002,942 UTF-8 bytes, token ids only (privacy: no text in the export). Every window the trainer draws lies inside it.
- Tokenizer: the 16,384-token Q16 file (copy used: `AI_Agent_Runtime/tmp/t64-training/q16_smoke_pod/upload-card1/tokenizer.json`), sha256 `69582074375f349f9233cac95cd5f8e554cb6f8c2f5d32c45a26c0efaf17ed8a` (matches the manifest).
- Decoded to text by `experiments/t64_quality/eval_instrument_v1/decode_training_text_v1.py` into 12 JSONL shards under `AI_Agent_Runtime/tmp/t64-codesign/containment/q16_train_text/` (private training text, never staged). The script checks every train shard's sha256 against the manifest, the document spans against the token count, and re-encodes every 100th document: 2,193 checked, 0 mismatched; 0 empty documents; decoded bytes equal the manifest's selected bytes (900,002,942). Receipt `decode_receipt.json` sha256 `e34ae0e4f7d90ae42d5a72243e92feae99bfbc0b32f10f01c4f8705e851f6f20` (it lists the sha256 of each of the 12 shards).
- Not covered: the broader `g4a_final` corpus (326 shards, 51 GB) that other student arms may use; Stage A/B were already scanned against it (e3c087f7, 64915a00). The student arms' final shard list is UNKNOWN.

## 2. Item side

`public_sets.py contain-export`: per item two rows, the stem and the stem with its gold answer (`#stem`, `#gold`); BLiMP as `#good` and `#bad` sentences. Seven pinned sets (ARC-Easy 2,376, ARC-Challenge 1,172, SciQ closed-book 1,000, PIQA 1,838, HellaSwag 10,042, CSQA 1,221, LAMBADA 5,153 items; manifest `public_sets_manifest_v1.json`, `verify` passes for all seven) plus BLiMP (67,000 pairs) as an extra.

## 3. Rule (declared before the scan; not tuned afterwards)

An item is FLAGGED when any of:
1. EXACT-GOLD: the whole normalised stem+gold string occurs contiguously in the training text (`contain -mode exact`, lower-case, split on every non-letter-non-digit character, 4 words or more);
2. EXACT-STEM: the whole normalised stem occurs contiguously (same conditions);
3. SHINGLE-GOLD: at least 50% of the distinct 8-word windows of the stem+gold row occur in the training text (`contain -mode shingle -n 8`, lower-case whitespace words).

BLiMP: a pair is flagged when either sentence meets EXACT or SHINGLE. Also reported, never used to flag: items with at least one shared 8-word window, at 25% or more, and at 100%. Items too short for a mode (exact: under 4 words; 8-word windows: under 8 words) are counted UNSCANNED for that mode, not clean. Flagged items leave the headline of any guard that uses the set; the removed count is reported beside it (eval note section 6 rule 3). Counting code: `contain_items_summary_v1.py`, 4 branch tests (`test_contain_items_summary_v1.py`).

## 4. Commands (to be run; output pasted in section 5)

```
contain -mode exact -w 4 -in <items> -out exact.json <12 decoded shards>
contain -mode shingle -n 8 -w 4 -in <items> -out sh8.json <12 decoded shards>
contain_items_summary_v1.py --exact exact.json --shingle sh8.json --out summary.json
```

## 5. Results (INTERIM; run 2026-10-25 11:11:16 to 11:11:29 PDT)

Training windows: the 12 decoded shards of section 1 (private text, never staged), shard sha256 list in `2026-10-25_public_set_containment_q16_mix_v1_files/train_shards.sha256` (file sha256 `40c6b8f4b64de458bea963c012be62eaac04ba119e717807ce9d04b6523e0833`; all 12 equal the shard hashes of the decode receipt `e34ae0e4...`). Items: the 8 jsonl files of `public_sets.py contain-export` (22,802 public items in 7 sets plus 67,000 BLiMP pairs; 179,604 rows). Tool: Go `contain` binary sha256 `480e7ca5405691c644ac2aa95f204cc517b4996a59193618bd2ff4f1893112e7` (built at `ac19674c` and later; 20 Go tests pass). One bounded job, 4 workers, nice 10, no GPU, no model, no console (exact 6.1 s wall, 8-word 4.7 s wall; host load 5 to 6 during an unrelated Qwen A/A run, no objection from mac-lead).

Commands as run (`run_scan.sh`, copy in the files folder; paths relative to `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/containment`):

```
nice -n 10 ./contain -mode exact -w 4 -in items -out scan_out/exact.json q16_train_text/q16_train_text_00.jsonl ... q16_train_text_11.jsonl
nice -n 10 ./contain -mode shingle -n 8 -w 4 -in items -out scan_out/sh8.json q16_train_text/q16_train_text_00.jsonl ... q16_train_text_11.jsonl
python3 experiments/t64_quality/eval_instrument_v1/contain_items_summary_v1.py --exact scan_out/exact.json --shingle scan_out/sh8.json --out scan_out/summary.json
```

Report hashes: `exact.json` `517f3b7a46721ded7f2f5a2bb800dd87abe1e47ae37bf9ff0705710d82863f06`, `sh8.json` `7d93c3c07cd6123588e21e1c93feeb9207e6d6014c31b67e768ef0628a9a6837`, `summary.json` `07550c81cc06506a45230acf40c7cd759a00d674b5893bcc9af14a08cf4ccb55` (the two reports stay under AI_Agent_Runtime/tmp, 26 MB each; `summary.json`, the run log and the tables are in the files folder, counts only).

Tool control (before reading the table, same binary, one shard): a verbatim 12-word snippet from a training document was flagged by both modes; a half-snippet row and an unrelated made-up row were flagged by neither (exact 1 of 3 rows, 8-word 1 of 3 rows at 50% or more).

### Items flagged versus kept, per set and per mode

Flag = exact-gold or exact-stem or 8-word windows of stem+gold at 50% or more (section 3). Counts are items, not rows.

| set | items | flagged by exact | flagged by 8-word | flagged by both | flagged total | kept | flagged % | not scannable by exact | not scannable by 8-word |
|---|---|---|---|---|---|---|---|---|---|
| ARC-Easy | 2,376 | 12 | 4 | 3 | 13 | 2,363 | 0.55 | 0 | 32 |
| ARC-Challenge | 1,172 | 10 | 2 | 1 | 11 | 1,161 | 0.94 | 0 | 11 |
| SciQ (closed book) | 1,000 | 0 | 5 | 0 | 5 | 995 | 0.50 | 0 | 20 |
| PIQA | 1,838 | 23 | 1 | 0 | 24 | 1,814 | 1.31 | 10 | 151 |
| HellaSwag | 10,042 | 0 | 4 | 0 | 4 | 10,038 | 0.04 | 0 | 0 |
| CSQA | 1,221 | 2 | 0 | 0 | 2 | 1,219 | 0.16 | 0 | 41 |
| LAMBADA | 5,153 | 0 | 0 | 0 | 0 | 5,153 | 0.00 | 0 | 0 |
| BLiMP (extra, pairs) | 67,000 | 10 | 0 | 0 | 10 | 66,990 | 0.01 | 2,599 | 39,654 |

Not scannable means the item (BLiMP: both sentences) was too short for the mode (under 4 words for exact, under 8 for 8-word windows); those items were checked only by the other mode, never counted clean for the mode they could not be scanned in. Looser tiers (never used to flag), from `summary.json` / `summary.txt`: items sharing at least one 8-word window with the stem+gold row: ARC-Challenge 40, ARC-Easy 66, SciQ 15, PIQA 16, HellaSwag 351 (3.5%), CSQA 2, LAMBADA 41; at 25% or more: 8, 9, 8, 1, 4, 1, 0; no stem+gold row had all of its 8-word windows in the training text.

### How to read the exact column (stated plainly)

Most exact flags are SHORT stems: median stem length among exact-stem hits is 5 words for ARC-Challenge and ARC-Easy, 8 for CSQA and 4 for PIQA (median of all stems: 19, 16, 12, 7). A four- or five-word question stem that occurs somewhere in 900 MB of web text is as likely a common phrase as a copy. The declared rule keeps these items flagged (conservative; not tuned). Sensitivity, descriptive only: exact stem hits whose stem has at least 8 words: ARC-Challenge 2 of 9, ARC-Easy 4 of 12, CSQA 1 of 2, PIQA 0 of 23; at least 13 words: 1, 3, 0, 0. So the strongest evidence of actual overlap is small: the 8-word column (ARC-Easy 4, ARC-Challenge 2, SciQ 5, PIQA 1, HellaSwag 4) plus a handful of long exact stems. PIQA's 24 flags are almost all short exact stems and none has a stem of 8 words or more.

### Consequences for the eval note

1. Every pinned set now has a measured count against this training mix; the INTERIM gap of the eval note is closed for the Q16 head-screen mix only. Largest flagged share is PIQA at 1.31% (short stems), then ARC-Challenge at 0.94%; LAMBADA is clean at this resolution.
2. Guard rule: report each guard on the full set and on the kept items (flagged items removed), side by side; the removed counts are the table above. At these rates the removal moves an accuracy by at most the flagged share (0.0 to 1.3 points) even if every flagged item were answered perfectly, which is below the smallest item-sampling floor (the 10% disagreement column, eval note section 5) of every set: PIQA 1.31 against 2.07 points, ARC-Easy 0.55 against 1.82, ARC-Challenge 0.94 against 2.59, SciQ 0.50 against 2.80.
3. All counts are LOWER bounds (exact and 8-word matching miss paraphrases, re-spelling and OCR variants) and cover only the Q16 head-screen mix. The broader `g4a_final` corpus and the student arms' final shard list are UNKNOWN and not scanned here; the label stays INTERIM until the final training mix is frozen, then this scan is re-run on that mix with the same binary and rule.
4. MMLU, WinoGrande and BoolQ are pinned (e9292427) but have no item export yet, so no containment count exists for them (not scanned, not clean).

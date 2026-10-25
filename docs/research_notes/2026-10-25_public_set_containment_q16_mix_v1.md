# Public item sets against the Q16 training mix: containment (t64-codesign, 2026-10-25) - INTERIM

Status at first commit (2026-10-25 10:3x PDT): tools built and tested, rule DECLARED BELOW BEFORE ANY SCAN RESULT EXISTED. The scan itself waits for mac-lead's explicit release (peer mail 10:31 and 10:32: do not start the Go scan, also not at 10:50, until a release message; the Mac is not yet qualified for its Qwen A/A run). Results are added in a later commit of this note; if this paragraph still reads "waiting", no result exists.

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

## 5. Results

NOT RUN YET (waiting on the Mac interval).

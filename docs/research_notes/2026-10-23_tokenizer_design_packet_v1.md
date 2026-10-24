# Tensor64 tokenizer design packet v1: Qwen-derived 8K / 12K / 16K candidates (2026-10-23 8:4x PM PDT; MEASURED-CPU)

Owner 10-23 ~3:2x PM: "We are not committed to our current tokenizer, design a new one with up to 16K vocabulary with consideration of what will be best for the teacher." The teacher-parametric builder is the repo's `experiments/teacher_transfer_v1/pruned_qwen_tokenizer.py`; this packet is its output for the standing family choice (plan note s16(c): Qwen-derived, FineWeb-Edu + clean English SFT selection mix). Private artifacts (tokenizers, P1 maps, SHA256SUMS, results.json, README): `/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_landscape_20261023/tokenizer_design_v1/`; script `scripts/build_tokenizer_design_v1.py` there (48 s, CPU, no weights, no model call).

Nothing is trained or adopted. The frozen row B2-50-Q9B keeps the current 8K tokenizer (ledger f98d820f); any new tokenizer needs a new pre-registration and a new teacher cache.

## Design (inherited from the builder)
Specials `<|endoftext|>`=0, `<|pad|>`=1; no chat/role tokens (chat template undecided); ids 2..257 the 256 byte tokens, then selected Qwen tokens in Qwen-id order; every token is a Qwen token (a Qwen teacher scores it exactly). Normalizer NFC, Split-regex pre-tokenizer with single-digit numerals, ByteLevel decoder, all copied from Qwen and DIFFERENT from the frozen tokenizer (none, GPT-2 regex): data prep, Engram addressing and any on-device tokenisation must follow these rules. Decode round trip is exact up to NFC; all 11,511 selection and held-out documents are already NFC.

## Results (held-out only: 1,000 FineWeb-Edu docs, 555 SFT conversations, 1,920 train excerpts; coverage = student token ends that are teacher token ends)
| | frozen 8K | Qwen-mix 8K | Qwen-mix 12K | Qwen-mix 16K |
|---|---|---|---|---|
| coverage web / chat / common | .8106 / .7918 / .8159 | .8133 / .8251 / .8188 | .8661 / .8794 / .8735 | .9000 / .9145 / .9077 |
| bytes per token web / chat / common | 3.927 / 3.868 / 3.975 | 3.796 / 3.946 / 3.861 | 4.043 / 4.206 / 4.119 | 4.201 / 4.373 / 4.280 |
| tokens on common excerpts | 484,460 | 498,717 | 467,453 | 449,879 |
| teacher boundaries kept | .9672 | .9992 | .9992 | .9992 |
| P1 map: exact / expanded student ids | 7,804 / 387 | 8,191 / 0 | 12,287 / 0 | 16,383 / 0 |
| P1 map: student ids with no teacher mass | 305 | 1 (pad) | 1 | 1 |

Round trip: 0 byte and 0 decode mismatches on all sets for all four tokenizers. Method check: the P1 map rebuilt by this script for the frozen tokenizer is array-equal to the frozen map (sha256 `3e895319596c64cf...`). Every candidate maps 248,045 teacher rows and leaves 275 unmapped (32 unshared added tokens + 243 padded rows), the same as the frozen map.

## Reading
- 12K and 16K reproduce E8 (plan note s10). 16K needs 7.1% fewer tokens than the frozen 8K on common text and lifts boundary coverage by about .09.
- 8K Qwen-mix is a small change on web text (+.003 coverage, 2.9% more tokens) but +.033 coverage on chat and an exact KD projection (0 expanded ids, 1 massless id instead of 305). It corrects plan note s16(d), which quoted .826: that was the web-only selection; the mix selection is .8188 on common.
- Size is still not decided here: 12K/16K add +17.5/+35.1 ms/token and +1.06/+2.11 MB RDRAM with a dense head (plan note s13), so they need a non-dense head; 8K Qwen-mix is the size that fits today.

NOT claimed: model-quality, KD or Engram-hashing effect; code, math or non-English behaviour (the SFT set is the no-code English filter); that the 57/43 selection mix is optimal.

## Paired bootstrap (documents resampled, same draws for every tokenizer, 10,000 draws; gap vs the frozen 8K, 95% CI)
| | coverage web | coverage chat | coverage common | bytes/token web | bytes/token chat | bytes/token common |
|---|---|---|---|---|---|---|
| Qwen-mix 8K | +.0027 [+.0013, +.0040] | +.0334 [+.0300, +.0369] | +.0029 [+.0018, +.0039] | -.131 [-.144, -.119] | +.078 [+.056, +.099] | -.114 [-.121, -.107] |
| Qwen-mix 12K | +.0555 [+.0541, +.0570] | +.0877 [+.0835, +.0919] | +.0576 [+.0564, +.0588] | +.116 [+.099, +.131] | +.337 [+.312, +.363] | +.145 [+.137, +.153] |
| Qwen-mix 16K | +.0894 [+.0877, +.0911] | +.1227 [+.1180, +.1276] | +.0918 [+.0905, +.0931] | +.274 [+.256, +.291] | +.505 [+.475, +.535] | +.305 [+.297, +.315] |
Every interval excludes 0: the 8K web coverage gain is real but tiny (+.003) and its 3% bytes/token loss on web text is resolved; the chat gain (+.033) and the 12K/16K gains are large relative to their intervals. The intervals cover document sampling only (script `tokenizer_design_bootstrap_v1.py`, 15 s), not a shift to code, math or other languages.

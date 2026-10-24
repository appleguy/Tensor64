# Q16 compact-trunk manifest v1 (stage 0 item 4; t64-training, 2026-10-24 ~14:0x PDT)
Status: DRAFT-COMPLETE for the 16K arms; the A0' (frozen 8K) rows wait for the 8K twin export (zd 20261024-132134-9dc9). Not a freeze: the freeze hash is computed by t64-codesign over this file plus the pre-registration once A0' fills in.

## Trunk (counted, ledger 12:2x)
Dense, d_model 512, 8 query heads, 2 KV heads, head_dim 64, ctx 256, n_physical_layers 5, loops 1, shared_ffn_hidden 1536, no MoE, no Engram: 15,081,472 non-embedding, non-head parameters. 16K tied embedding/head (A2) adds 16384 x 512 = 8,388,608 (total about 23.47 M). CLI guard: `validate_frozen_compact_config` in q16_score_checkpoint_v1.py.

## Arms (head packet): A2 dense tied 16K | A3 tied rank-128 (`head_tied_input`) | A9 separate-input rank-128 | A0' frozen 8K compact anchor. Same bytes, order, masks, optimizer, seed pairs.

## Data (all hashes verified by the tools that wrote them)
| Item | Value |
|---|---|
| Source root | G1 `g1_root_20261018`, root_manifest_sha256 60ba2d8707c81f03...bf35e2; train view index 796d1fe80cad3d0b...; view receipt 7c08ba02a75e04ab... |
| Q16 tokenizer | sha256 69582074375f349f9233cac95cd5f8e554cb6f8c2f5d32c45a26c0efaf17ed8a (EOS id 0, 16,384) |
| Frozen 8K tokenizer | sha256 1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66 |
| Heldout candidate (1,024 docs) | sha256 a151d87af9cdc0ca5004bb6a285b8b0daa15f1b8f550f05e961aded7af4d538b |
| Train export | `/Volumes/NVM/Tensor64-Data/q16_root_20261024/export`, export_manifest_sha256 8ad1a062a00622dab959b33a62c0a8ba6c6e3af4292184f1baf976d8afca0d4f; 219,260 docs, 218,381,021 Q16 tokens excl EOS, 900,002,942 UTF-8 bytes, 4.121250729 bytes/token; 9 shards (uint16) |
| Disjointness | gate `q16_disjointness_gate.py`: exact_content_hits 0, mode Q16_EXACT_HASH_EXPORT_BOUND; dedup_family_proof NOT_ESTABLISHED (exact-hash only) |
| Prefix offsets (bytes -> docs) | 20 M -> 4,906; 80 M -> 19,543; 200 M -> 49,174 (200,000,158 B); 800 M -> 194,928 |
| Tuning split | `.../tuning`: 968 docs, 977,776 Q16 tokens, 4,004,778 B, 4.0958 B/token, val.bin sha256 3813541121b094c9...c724c2; disjoint from train (219,260 train hits skipped) and heldout by doc hash |
| Trainer data dir | `.../trainer_dir_16k` (symlinks + val.bin + STAGING.json, schema t64-q16-trainer-data-staging-v1); WRX copy needs `--copy` |
| Scorer | `q16_exact_once_scorer.py` sha256 eb23c076e62f2cef..., adapter commit 96db7379; scalar/batched parity max_abs 0, frozen tolerance 1e-5 |

## Code commits: builder f72bbaf2, trainer support 00c48aa4 (A3 head_tied_input, --ckpt-at-tokens, sharded loader), tuning split + staging f7cc5699, scorer 96db7379.

## Bytes per update (fixed in BYTES across arms, default 131,072)
`q16_batch_plan_v1.py` with 16K 4.121250729 B/token: batch 124 x 256 = 31,744 tokens = 130,825 bytes/update for A2, A3, A9 (rounded to the nearest whole sequence). 200 M bytes = about 1,529 updates (a 20 M-byte run would be 153: too few, as the freeze packet noted). A0': batch from the 8K bytes/token of the twin export (PENDING).

## Open
- A0' rows and the final batch size for the 8K twin: wait for zd 20261024-132134-9dc9 and its real run.
- First real 16K checkpoint through `validate_frozen_compact_config` and the scorer CLI is untested (only the tiny fixture ran).

# D640 tokenizer test: LFM3-matched 4K vs 8K (t-train.33)

Question: with everything else equal, does the LFM3-matched 4K or 8K tokenizer give a more coherent D640, and does projected KD (t-train.32) help? Trigger: when D640 is coherent, t-train.10 starts within an hour. Nothing here touches the live frozen-8K D640 run.

## 1. Artifacts

| item | 4K | 8K (LFM3) |
|---|---|---|
| tokenizer | `/Volumes/NVM/Tensor64-Private/working/tok-match/best/LFM3-1.7B/4096/tokenizer.json` sha8 5d42c7c3 | `.../8192/tokenizer.json` sha8 4918b865 |
| data dir | `/Volumes/Vault/Tensor64/t-train33/mix4k` | `/Volumes/Vault/Tensor64/t-train33/mix8k_lfm3` |
| train_fineweb.bin | 159,747,091 tok, b91eddca6c1a90206a57af65d7352b392b8f9816151ff69f32885c08b2f26a04 | 143,069,918 tok, e38da51d38ce00e3b5a7c27846e908aa3b88da70442c8db1e3faf4a2548afc19 |
| train_tinystories.bin | 514,059,299 tok, b9bae656267a0863bb28579649e6954ec0d81986c4768fc72aba8cce28550893 | 446,103,585 tok, 4b5018a067a41afd69589111089433a7eedf3193780a5165f0e5838f9412f90b |
| train_instruct.bin | 290,797,392 tok, 5422c56cdc244ec11305eb996e462fc602d0c3225adabe589db0fdd9a3aaa211 | 254,500,887 tok, 539e736a25cc84bcb33efb0539bd6353f2e6170b2431f35955181df3078db5f2 |
| val_*.bin (same text in all three) | 1,390,320 tok, 11b697b4a4a9e4092d9c37e3a99bd2731fc18807252f3d07eaf06d58fe904900 | 1,219,647 tok, 56b6794d8e9512579f5ed0d4b74cccfa89a168476388951004e73ce4f779e070 |
| arch file (this dir) | `arch_4k.json` sha256 dec1b975...67351a8 | `arch_8k.json` sha256 9bfb251d...232371eb5 |

Data: the frozen-8K mix (`/Volumes/Vault/Tensor64/b-913l8-d640/mix8k`, 800M tokens, shares 0.17/0.53/0.30) was decoded and re-encoded per tokenizer by `retok_mix.py` (identical text, cut at doc boundaries, 0 bad docs; manifests `retok_manifest.json` in each dir, logs `retok4k.log`, `retok8k.log`). Rebuild:
`python -B retok_mix.py --tokenizer TOK --out DIR --total-tokens 800000000 --workers 20` (PYTHONPATH = repo root, venv `/Volumes/NVM/AI_Agent_Runtime/venvs/bigcodebench/bin/python`).

Load check: both 20-step CPU smokes below load every bin through the real trainer with finite loss (nonfinite_total 0).

## 2. Matched configs

`arch_4k.json` and `arch_8k.json` are the frozen `architecture.json` with only `vocab_size` changed (4096 / 8192). Engram v2 tables (805.3M) are vocab-independent. Differences are embedding (V x 640) and the untied rank-128 head (128 x (640 + V)) only.

| | params | token/byte vs frozen 8K |
|---|---|---|
| 4K | 926.8M | 1.206x tokens for the same text |
| 8K LFM3 | 930.0M | 1.055x |

Per-step FLOPs differ only by the head/embedding terms (about 0.35% of params); the transformer body, MoE and Engram are identical. Compute match is by bytes, not tokens: same tokens/update (131,072 = 16 x 256 x 32), steps scaled by tokens-per-byte so every arm sees the same text bytes (frozen recipe is 50,000 steps = 6.55B tokens):

| arm | steps |
|---|---|
| 4K | 60,288 (50,000 x 1.2058) |
| 8K LFM3 | 52,730 (50,000 x 1.0546) |

Epoch coverage: 4K 964.6M tokens (6.8 passes), 8K 843.7M (7.8 passes); the same text passes. If compute, not bytes, must be equal, run both at 50,000 steps and report BPB at equal tokens as a secondary column.

## 3. Pretrain commands (GPU, one arm at a time; each arm is a separate SAVE)

run_d640.sh hardcodes the frozen tokenizer; a later `--tokenizer` in the pass-through args wins (argparse). Seed 1996, other flags unchanged from the frozen run.

```
SAVE=/srv/wNVM/AI_Agent_Runtime/t64-d640-4k  DATA=/Volumes/Vault/Tensor64/t-train33/mix4k \
ARCH=<repo>/experiments/g2b_sft_design/retro_run/d640/tok4k8k/arch_4k.json STEPS=60288 \
  bash experiments/g2b_sft_design/retro_run/d640/run_d640.sh -- --tokenizer /Volumes/NVM/Tensor64-Private/working/tok-match/best/LFM3-1.7B/4096/tokenizer.json

SAVE=/srv/wNVM/AI_Agent_Runtime/t64-d640-8k-lfm3  DATA=/Volumes/Vault/Tensor64/t-train33/mix8k_lfm3 \
ARCH=<repo>/experiments/g2b_sft_design/retro_run/d640/tok4k8k/arch_8k.json STEPS=52730 \
  bash experiments/g2b_sft_design/retro_run/d640/run_d640.sh -- --tokenizer /Volumes/NVM/Tensor64-Private/working/tok-match/best/LFM3-1.7B/8192/tokenizer.json
```

(Use whatever GPU/INIT the D640 coherence run uses at launch time; INIT unset = from scratch.) If starting from a coherent frozen-8K checkpoint instead, a vocab change cannot warm-start the embedding or head, so both arms train from scratch.

## 4. Post-training: KD on/off with projected targets

KD is a post-training step (`sft_open.py`, loss = (1-w) CE + w KD at aligned positions). Projected KD records (t-train.32, febef938, byte-prefix projection of LFM3-1.7B top-32 onto student tokens; shards are UNCLEAN/approximate):

| | records | kd cache | build coverage |
|---|---|---|---|
| 4K | `/Volumes/Vault/Tensor64/teacher_cache_lfm3_200_20261116/out/proj_4096/records.jsonl` (sha8 3f06830e) | `.../proj_4096/kd.jsonl.gz` (sha8 96f154c9) | 31,599 projected positions of 34,409 tried (kd_pos 53,329) |
| 8K | `.../proj_8192/records.jsonl` (sha8 3f06830e) | `.../proj_8192/kd.jsonl.gz` (sha8 69a1177f) | 26,150 of 28,710 (kd_pos 47,094) |

`sft_open.py --d640` now accepts vocab 4096 or 8192 (this commit); everything else in the D640 contract is unchanged. `CK` = the arm's `final.pt` from section 3, `SHA` its sha256.

```
P=/Volumes/NVM/AI_Agent_Runtime/venvs/bigcodebench/bin/python ; O=/Volumes/NVM/Tensor64-Private/working/t-train33-sft
# KD on  (w=0.5)
$P -B experiments/g2b_sft_design/sft_open.py --d640 --seq-len 512 --sequence-pack --base $CK --base-sha $SHA \
  --tokenizer $TOK --records $REC --kd-cache $KD --kd-weight 0.5 \
  --epochs 2 --lr 1e-4 --batch 32 --micro 16 --warmup 8 --holdout-frac 0.05 --seed 1996 --device cuda --compile --out $O/<arm>_kd
# KD off: same command without --kd-cache/--kd-weight, --out $O/<arm>_nokd
```
Arms: {4K, 8K} x {KD on, KD off} = 4 SFT runs per tokenizer pair, all from the matching pretrain `final.pt`; `$TOK/$REC/$KD` are the table values above. (`posttrain.sh` D640_MODE is frozen-8K-only; use the commands above.)

## 5. Evaluation

```
$P -B experiments/g2b_sft_design/retro_run/d640/tok4k8k/eval_bpb.py --ckpt <final.pt> --tokenizer <tok> --out <arm>.json --device cuda
```
Evaluates fixed95 and panel391 (`/Volumes/NVM/Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1/`). Reports `answer_bpb` (sum answer-token NLL, EOS excluded, / answer UTF-8 bytes / ln 2; comparable across tokenizers), `tokens_per_byte`, `eos_nll`, `eos_top1`, and `clean_end_rate` (greedy decode ends in EOS with no 8-gram repeated 3+ times). Also record pretrain val BPB on the retokenized val bins (bytes from `retok_manifest.json`) at matched bytes seen.

## 6. Decision rule

Compare on pooled fixed95+panel391 after SFT (KD-off arms for the tokenizer decision, so KD cannot confound it).
1. Primary: answer BPB. A tokenizer wins if its BPB is lower by at least 2% relative AND its clean-ending rate is not more than 2 points lower.
2. If BPB is within 2%: the higher clean-ending rate wins if the gap is 3+ points; otherwise tie.
3. Tie goes to 8K LFM3 (smaller engineering change: same head geometry class, higher bytes/token, 12% fewer steps).
4. Pretrain val BPB must agree in sign with the SFT BPB; if it disagrees, report both and let the lead decide.
5. KD (per tokenizer): keep KD if KD-on lowers answer BPB or raises clean-ending by 2+ points versus KD-off with no regression in the other; otherwise drop it. KD results never change the tokenizer choice.

## 7. CPU smokes (20 steps, batch 2, seq 128, QAT int4 q15, finite guard abort)

| | params | step-20 loss | val_nll | nonfinite |
|---|---|---|---|---|
| 4K | 926.8M | 7.18 | 6.96 | 0 |
| 8K LFM3 | 930.0M | 7.71 | 7.55 | 0 |

Command (variant V = 4k or 8k, D = data dir, TK = tokenizer, A = this dir):
`PYTHONPATH=. python -B experiments/t64_quality/train_t64cs_d640.py --data-dir $D --save-dir $O --tokenizer $TK --arch-file $A/arch_$V.json --seed 1996 --steps 20 --batch-size 2 --seq-len 128 --grad-accum 1 --mix fineweb=0.17,tinystories=0.53,instruct=0.30 --no-persona-eval --device cpu --lr 0.0004 --lr-schedule wsd --wsd-cooldown-frac 0.15 --min-lr-frac 0.1 --warmup 5 --weight-decay 0.1 --engram-lr-mult 5.0 --aux-coef 0.01 --qat-start-frac 0 --qat-bits 4 --qat-scale q15 --log-every 5 --val-every 20 --val-seqs 8 --ckpt-every 20 --finite-guard abort --moe-dispatch static`

`eval_bpb.py --smoke` on the 4K smoke checkpoint: 5.33 BPB over 6 items (untrained, pipeline check only).

## 8. SC64 tokenizer cart asset and byte cost (t-train.34)

Tool: `codesign/rdram_placer/tokenizer_cart_asset.py` (tests: `test_tokenizer_cart_asset.py`). Builds `T64TOKC1` (`visitor_cart_layout.build`) for the LFM3 2K/4K/8K tokenizers, requires two builds to be byte-identical, derives a visitor-v2 ledger (cart_sdram, `tokenizer_cart_asset` = rom_offset 5343264, bytes) and runs `check_ledger` (PASS_LEDGER_V2_LIMITED on all three), then decodes 1000 heldout lines (fixed95 + panel391 text; every 8th wrapped in bos/user/eos) through the compiled C reader and compares to `tokenizers.decode` byte for byte: 0 mismatches on every size.
`PYTHONPATH=<repo> python -B codesign/rdram_placer/tokenizer_cart_asset.py --out DIR --heldout-dir /Volumes/NVM/Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1`

| | 2K | 4K | 8K |
|---|---|---|---|
| tokenizer sha8 | b6dca7ac | 5d42c7c3 | 4918b865 |
| asset sha256 (first 16) | 5ba1aa45ededd042 | 115b863de26bb3d2 | b9f78b5e4d2b42b4 |
| SC64 bytes | 157,736 | 317,992 | 639,528 |
| merges / hash slots | 2,548 / 8,192 | 5,865 / 16,384 | 13,253 / 32,768 |
| of which hash table / index / pool | 131,072 / 16,384 / 9,180 | 262,144 / 32,768 / 21,980 | 524,288 / 65,536 / 48,604 |
| RDRAM bytes, cart-resident | 564 (reader state) | 564 | 564 |
| RDRAM bytes if tables were resident | 157,660 | 317,916 | 639,452 |
| 657 KB slack left if resident (657 KiB = 672,768 B) | 515,108 | 354,852 | 33,316 |
| embedding V x 640 INT4 / INT8 | 640 KiB / 1,280 KiB | 1,280 KiB / 2,560 KiB | 2,560 KiB / 5,120 KiB |
| untied head 128 x (640+V) INT4 / INT8 | 168 KiB / 336 KiB | 296 KiB / 592 KiB | 552 KiB / 1,104 KiB |
| emb + head INT4 / INT8 | 808 KiB / 1,616 KiB | 1,576 KiB / 3,152 KiB | 3,112 KiB / 6,224 KiB |

Reading: with the tokenizer on the cart (cart_sdram) the RDRAM slack changes only by the 564 B reader state, for any of the three sizes; the asset costs SC64 space (0.15 to 0.61 MB, versus the 16K prior's 756,776). Resident tables would not fit the 8K student's slack. Embedding and head bytes are raw weights (no scales/codebook) and are the only vocab-dependent model cost; INT4 8K to 4K saves 1,536 KiB, 4K to 2K 768 KiB. Not run: the real ROM link and placement (the ledger is the v2 fixture with only the tokenizer asset and sha swapped; rom_offset is the fixture's, to be set by the solver at ROM build).

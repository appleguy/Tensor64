# D640 tokenizer test: LFM3-matched 2K vs 4K vs 8K (t-train.33, 2K added by b-856u0)

Question: with everything else equal, does the LFM3-matched 2K, 4K or 8K tokenizer give a more coherent D640, and does projected KD (t-train.32) help? Trigger: when D640 is coherent, t-train.10 starts within an hour. Nothing here touches the live frozen-8K D640 run.

## 1. Artifacts

| item | 2K | 4K | 8K (LFM3) |
|---|---|---|---|
| tokenizer | `.../2048/tokenizer.json` sha8 b6dca7ac | `/Volumes/NVM/Tensor64-Private/working/tok-match/best/LFM3-1.7B/4096/tokenizer.json` sha8 5d42c7c3 | `.../8192/tokenizer.json` sha8 4918b865 |
| data dir | `/Volumes/Vault/Tensor64/t-train33/mix2k` | `/Volumes/Vault/Tensor64/t-train33/mix4k` | `/Volumes/Vault/Tensor64/t-train33/mix8k_lfm3` |
| train_fineweb.bin | 181,200,713 tok, 17d027509b90d947cc485dc8317a5f311c3be6a0d6cda1edc3e34527a5e99e18 | 159,747,091 tok, b91eddca6c1a90206a57af65d7352b392b8f9816151ff69f32885c08b2f26a04 | 143,069,918 tok, e38da51d38ce00e3b5a7c27846e908aa3b88da70442c8db1e3faf4a2548afc19 |
| train_tinystories.bin | 612,142,998 tok, 42a1bcab (sha256 in `retok_manifest.json`) | 514,059,299 tok, b9bae656267a0863bb28579649e6954ec0d81986c4768fc72aba8cce28550893 | 446,103,585 tok, 4b5018a067a41afd69589111089433a7eedf3193780a5165f0e5838f9412f90b |
| train_instruct.bin | 343,493,387 tok, ee2b6852 (sha256 in `retok_manifest.json`) | 290,797,392 tok, 5422c56cdc244ec11305eb996e462fc602d0c3225adabe589db0fdd9a3aaa211 | 254,500,887 tok, 539e736a25cc84bcb33efb0539bd6353f2e6170b2431f35955181df3078db5f2 |
| val_*.bin (same text in all three) | 1,639,723 tok, b79c67e6824566e10de039219232d46a872f3ecc938b381a06e2be0f615fadcc | 1,390,320 tok, 11b697b4a4a9e4092d9c37e3a99bd2731fc18807252f3d07eaf06d58fe904900 | 1,219,647 tok, 56b6794d8e9512579f5ed0d4b74cccfa89a168476388951004e73ce4f779e070 |
| arch file (this dir) | `arch_2k.json` sha256 169c4256...bfefb | `arch_4k.json` sha256 dec1b975...67351a8 | `arch_8k.json` sha256 9bfb251d...232371eb5 |

Data: the frozen-8K mix (`/Volumes/Vault/Tensor64/b-913l8-d640/mix8k`, 800M tokens, shares 0.17/0.53/0.30) was decoded and re-encoded per tokenizer by `retok_mix.py` (identical text, cut at doc boundaries, 0 bad docs; manifests `retok_manifest.json` in each dir, logs `retok2k.log`, `retok4k.log`, `retok8k.log`; all three mixes carry the same 2,965,839,464 text bytes). Rebuild:
`python -B retok_mix.py --tokenizer TOK --out DIR --total-tokens 800000000 --workers 20` (PYTHONPATH = repo root, venv `/Volumes/NVM/AI_Agent_Runtime/venvs/bigcodebench/bin/python`).

Load check: all three 20-step CPU smokes below load every bin through the real trainer with finite loss (nonfinite_total 0).

## 2. Matched configs

`arch_2k.json`, `arch_4k.json` and `arch_8k.json` are the frozen `architecture.json` with only `vocab_size` changed (2048 / 4096 / 8192). Engram v2 tables (805.3M) are vocab-independent. Differences are embedding (V x 640) and the untied rank-128 head (128 x (640 + V)) only.

| | params | token/byte vs frozen 8K |
|---|---|---|
| 2K | 925.3M | 1.421x tokens for the same text |
| 4K | 926.8M | 1.206x tokens for the same text |
| 8K LFM3 | 930.0M | 1.055x |

The transformer body, MoE and Engram geometry is the same; the head/embedding cost differs. The primary schedule below matches approximate **text exposure, not FLOPs**: same tokens/update (131,072 = 16 x 256 x 32), steps scaled by tokens-per-byte (frozen recipe is 50,000 steps = 6.55B tokens). Keep actual tokens, bytes and runtime separate; parameter share is not a FLOPs measurement:

| arm | steps |
|---|---|
| 2K | 71,053 (50,000 x 1.4211) |
| 4K | 60,288 (50,000 x 1.2058) |
| 8K LFM3 | 52,730 (50,000 x 1.0546) |

The source pools have about 1,136.8M / 964.6M / 843.7M tokens; cumulative scheduled tokens are about 9.31B / 7.90B / 6.91B, respectively. These ratios are aggregate exposure estimates, not exactly 8.19 chronological passes under the weighted sampler. A 50,000-step checkpoint is an equal-token sensitivity, not exact equal compute.

## 3. Pretrain commands (GPU, one arm at a time; each arm is a separate SAVE)

run_d640.sh hardcodes the frozen tokenizer; a later `--tokenizer` in the pass-through args wins (argparse). Seed 1996, other flags unchanged from the frozen run.

```
SAVE=/srv/wNVM/AI_Agent_Runtime/t64-d640-2k  DATA=/Volumes/Vault/Tensor64/t-train33/mix2k \
ARCH=<repo>/experiments/g2b_sft_design/retro_run/d640/tok4k8k/arch_2k.json STEPS=71053 \
  bash experiments/g2b_sft_design/retro_run/d640/run_d640.sh -- --tokenizer /Volumes/NVM/Tensor64-Private/working/tok-match/best/LFM3-1.7B/2048/tokenizer.json

SAVE=/srv/wNVM/AI_Agent_Runtime/t64-d640-4k  DATA=/Volumes/Vault/Tensor64/t-train33/mix4k \
ARCH=<repo>/experiments/g2b_sft_design/retro_run/d640/tok4k8k/arch_4k.json STEPS=60288 \
  bash experiments/g2b_sft_design/retro_run/d640/run_d640.sh -- --tokenizer /Volumes/NVM/Tensor64-Private/working/tok-match/best/LFM3-1.7B/4096/tokenizer.json

SAVE=/srv/wNVM/AI_Agent_Runtime/t64-d640-8k-lfm3  DATA=/Volumes/Vault/Tensor64/t-train33/mix8k_lfm3 \
ARCH=<repo>/experiments/g2b_sft_design/retro_run/d640/tok4k8k/arch_8k.json STEPS=52730 \
  bash experiments/g2b_sft_design/retro_run/d640/run_d640.sh -- --tokenizer /Volumes/NVM/Tensor64-Private/working/tok-match/best/LFM3-1.7B/8192/tokenizer.json
```

(Use whatever GPU/INIT the D640 coherence run uses at launch time; INIT unset = from scratch.) If starting from a coherent frozen-8K checkpoint instead, a vocab change cannot warm-start the embedding or head, so all arms train from scratch.

## 4. Post-training: KD on/off with projected targets

KD is a post-training step (`sft_open.py`, loss = (1-w) CE + w KD at aligned positions). Projected KD records (t-train.32, febef938, byte-prefix projection of LFM3-1.7B top-32 onto student tokens; shards are UNCLEAN/approximate):

| | records | kd cache | build coverage |
|---|---|---|---|
| 4K | `/Volumes/Vault/Tensor64/teacher_cache_lfm3_200_20261116/out/proj_4096/records.jsonl` (sha8 3f06830e) | `.../proj_4096/kd.jsonl.gz` (sha8 96f154c9) | 31,599 projected positions of 34,409 tried (kd_pos 53,329) |
| 8K | `.../proj_8192/records.jsonl` (sha8 3f06830e) | `.../proj_8192/kd.jsonl.gz` (sha8 69a1177f) | 26,150 of 28,710 (kd_pos 47,094) |
| 2K | NOT BUILT: `proj_2048` does not exist; `out/match_lfm3_2048` gives kd_pos 23,077, kd_aligned_frac 0.5881. Build with the t-train.32 projector against the 2048 tokenizer before the 2K KD arm. | | |

`sft_open.py --d640` accepts vocab 4096 or 8192 (the 2048 path needs the same one-line vocab allowance and the 2K records above); everything else in the D640 contract is unchanged. `CK` = the arm's `final.pt` from section 3, `SHA` its sha256.

```
P=/Volumes/NVM/AI_Agent_Runtime/venvs/bigcodebench/bin/python ; O=/Volumes/NVM/Tensor64-Private/working/t-train33-sft
# KD on  (w=0.5)
$P -B experiments/g2b_sft_design/sft_open.py --d640 --seq-len 512 --sequence-pack --base $CK --base-sha $SHA \
  --tokenizer $TOK --records $REC --kd-cache $KD --kd-weight 0.5 \
  --epochs 2 --lr 1e-4 --batch 32 --micro 16 --warmup 8 --holdout-frac 0.05 --seed 1996 --device cuda --compile --out $O/<arm>_kd
# KD off: same command without --kd-cache/--kd-weight, --out $O/<arm>_nokd
```
These are design arms, not approved jobs. Keep CE as the default; the legacy projected caches are not event-exact targets. Arms: {2K, 4K, 8K} x {KD on, KD off} = 6 SFT runs (KD arms for 2K wait on the 2K projection build), all from the matching pretrain `final.pt`; `$TOK/$REC/$KD` are the table values above. (`posttrain.sh` D640_MODE is frozen-8K-only; use the commands above.)

### 4b. LFM3 same-byte token support (b-856u0)

**Correction, 2026-11-18:** The historical flat JSONL reader applied a +1 shift
to IDs that the [scorer](../../../posttrain/llama_prefill_topk.py) had already
shifted. With the writer at `e1610344`, logits for input `ids[:-1]` are stored
beside target `ids[1:]`: row *j* scores stored ID *j*. All 226 archived docs
bind by ID and exact full teacher re-encode to the original scoring input.
This gives 804,469 positions, not 804,243; the old loop dropped the last row
of each document. Correct-reference top-32 hits: 689,877/804,469 vs
233,996/804,243 under the old shift. Similar aggregate percentages do not
validate the shifted rows.

The [new receipt](flat_projection_audit_20261118.json) walks real token bytes
on both sides (including partial UTF-8 tokens) and reports the probability
of scored ordinary teacher tokens whose **byte string exists as an ordinary
student vocab entry** at a common boundary. Absent teacher boundaries and
unscored candidates contribute zero. All mass columns below average over
teacher positions, not student positions. Top-32 contains a mean 87.14% of
the teacher softmax mass.

| Student | Student text positions | Common / student positions | Mean same-byte mass (full softmax) | Mean same-byte share (relative to top-32) |
|---|---:|---:|---:|---:|
| 2K matched | 1,269,689 | 802,913 / 63.24% | 60.64% | 68.50% |
| 4K matched | 1,120,420 | 802,808 / 71.65% | 67.24% | 76.44% |
| 8K matched | 1,002,885 | 802,720 / 80.04% | 73.63% | 84.10% |

These are FineWeb continuation diagnostics, not chat or EOS, and same-byte
support does not establish identical token events on counterfactual
continuations. No learned KD effect, tokenizer decision change or launch
authorization follows. Reproduce from repo root with
`python -m experiments.g2b_sft_design.retro_run.d640.tok4k8k.flat_projection_audit`
using `--cache` and `--docs` for the archived `lfm3_top32_1m.jsonl` and
`mix8k_fineweb_1m.input.jsonl` in private `working/b-856u0`, and
`--teacher`/`--students` matching the receipt hashes.

#### Existing prefix arms are prefixes of matched 8K, not of the LFM3 teacher

On the same 226 documents, checked strictly by reconstructed byte positions:

| Parent tokenizer | Child | Missing parent starts | Docs with at least one crossing | Parent text token occurrences with both ends aligned |
|---|---|---:|---:|---:|
| Actual LFM3 teacher | 2K rank prefix | 74 / 804,469 | 38 | 804,328 / 804,469 |
| Actual LFM3 teacher | 4K rank prefix | 482 / 804,469 | 138 | 803,514 / 804,469 |
| Matched 8K | 2K rank prefix | 0 / 1,002,885 | 0 | 1,002,885 / 1,002,885 |
| Matched 8K | 4K rank prefix | 0 / 1,002,885 | 0 | 1,002,885 / 1,002,885 |

The 8K-parent rows support in-sample nesting, not a universal guarantee.
The actual LFM3 teacher rows refute nesting: on the constructed string
apostrophe + two periods + newline (`"'..\n"`), LFM3 token starts are
`[0,2]`, while both prefixes start at `[0,1,3]`. The student token
spanning bytes [1,3) crosses the teacher boundary. The scorer's LFM3
probabilities cannot be relabeled as probabilities of an 8K-tokenized model.
The [refinement receipt](prefix_refinement_audit_20261118.json) also verifies
that both prefix configs rebuild exactly from matched 8K (effective merges
2,787 and 6,283; ranks before filtering 3,149 and 6,732).

On this source, the prefix variants have higher **same-byte support**, not
exact event probabilities:

| Child | Common / student text positions | Mean same-byte mass (full softmax) | Relative to top-32 |
|---|---:|---:|---:|
| 2K rank prefix | 804,395 / 1,195,427 (67.29%) | 60.96% | 68.71% |
| 4K rank prefix | 803,987 / 1,070,688 (75.09%) | 68.74% | 78.11% |

Absolute mass lifts vs their matched-size counterparts are only +0.32 and
+1.50 points. [Mass receipt](prefix_mass_audit_20261118.json) uses the same
scorer and estimator as the matched table above. These measurements do not
score off-trajectory continuations, unscored tail mass, or EOS. Keep the
existing CE default and treat prefix as a separate control, not a drop-in
event-exact KD arm. A future exact-event claim needs the actual probability
source and segmentation contract to agree, with evidence for unmatched
events/tail and a held-out paired CE comparison before promotion.

#### Historical estimates (superseded; not evidence of exact KD)

`exact_projection.py` (this dir): a teacher position is *aligned* if the teacher token's start byte is a student token start; at aligned positions a top-32 candidate is *exact* if its bytes encode to exactly one student token, *multi* if 2+ (only its first token is a valid target), *unmapped* if a control token or invalid UTF-8. `exact_share` = mean over all positions of exact mass / top-32 mass, misaligned positions counting 0. Historical shifted sample: 804,243 teacher positions (226 FineWeb docs, 1.0M mix8k source tokens, `/Volumes/NVM/Tensor64-Private/working/b-856u0/lfm3_top32_1m.jsonl` from t64-teacher-score; result `proj_1m.json` beside it). Earlier 35k-position Nemotron-style sample gave 0.777/0.687/0.589, so web text projects better than think text.

| tokenizer | aligned_frac | exact_share | exact_share_aligned | multi_share_aligned | unmapped_share_aligned |
|---|---|---|---|---|---|
| 8K | 0.9973 | 0.8402 | 0.8425 | 0.1567 | 0.0008 |
| 4K | 0.9974 | 0.7634 | 0.7654 | 0.2338 | 0.0008 |
| 2K | 0.9975 | 0.6844 | 0.6861 | 0.3131 | 0.0008 |

Historical prefix control (also shifted; t-train.10.6; `prefix_tok.py`: first K merges of the 8K LFM3 tokenizer giving exactly 2048/4096 distinct ids, K=3149/6732; tokenizers in `/Volumes/NVM/Tensor64-Private/working/b-856u0/prefix/{2048,4096}/`). First 200k source tokens (201,387 positions), teacher = LFM3 base tokenizer; matched rows re-run on the same sample (not comparable with the 804k-position rows above). bytes/token = first 1 MB of FineWeb (`bpt_fineweb.py`).

| tokenizer | aligned_frac | exact_share | exact_share_aligned | multi_share_aligned | bytes/token |
|---|---|---|---|---|---|
| 4K prefix | 0.9995 | 0.7744 | 0.7748 | 0.2252 | 2.923 |
| 4K matched | 0.9979 | 0.7582 | 0.7598 | 0.2401 | 2.791 |
| 2K prefix | 1.0000 | 0.6818 | 0.6819 | 0.3181 | 2.618 |
| 2K matched | 0.9980 | 0.6770 | 0.6784 | 0.3216 | 2.458 |

Smaller vocab loses top-32 mass to multi-token candidates (2K: 31% of aligned mass has no single-token target), so exact-token KD gets weaker as vocab shrinks.

Do not use the historical rows to infer a usable KD signal or superiority of a matched/prefix arm.

## 5. Evaluation

```
$P -B experiments/g2b_sft_design/retro_run/d640/tok4k8k/eval_bpb.py --ckpt "$CK" --ckpt-sha "$SHA" --tokenizer "$TOK" --out <arm>.json --device cuda
```
Evaluates fixed95 and panel391 (`/Volumes/NVM/Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1/`). Reports `answer_bpb` (sum answer-token NLL, EOS excluded, / answer UTF-8 bytes / ln 2), `tokens_per_byte`, `eos_nll`, `eos_top1`, and `clean_end_rate` (greedy decode ends in EOS with no 8-gram repeated 3+ times). Clean-ending is measured at the same deployed **token** cap, not the same number of output bytes. Also record pretrain val BPB on the retokenized val bins (bytes from `retok_manifest.json`) at matched bytes seen.

Use only scorer ABI `t64-next-label-v2`: the old evaluator shifted already-aligned template labels a second time, scoring the wrong conditional answer and EOS probabilities. It also silently truncated examples while keeping their original byte denominator. V2 refuses incomplete, non-round-trip, or over-window rows before scoring. Match the two panel hashes, row keys, per-row byte lengths, context and generation cap across arms. With `--audit-only`, all three pinned tokenizers accept all 486 sealed rows over the same 76,355 answer bytes; see [the preflight receipt](eval_bpb_panel_abi_v2.json). This is not a trained quality result.

For head-to-head results, supply independently recorded checkpoint SHA-256
pins when scoring (same open file is hashed before loading) and again when
comparing. Score the complete panels, without `--limit` or `--smoke`.
The CPU-only paired comparator rejects missing/wrong ABI, unpinned
checkpoints or tokenizers, and altered exact sealed row/byte identities.
It recomputes the statistics from matched rows, not from a supplied
aggregate:

```sh
python experiments/g2b_sft_design/retro_run/d640/tok4k8k/compare_bpb_pair.py \
  --baseline 8k_ce.json --baseline-checkpoint-sha "$CE8_SHA" \
  --candidate 4k_ce.json --candidate-checkpoint-sha "$CE4_SHA"
```

Check fixed95 and panel391 separately as well as the pooled result. Paired,
panel-stratified intervals show sensitivity to item mix, not training-seed
or corpus uncertainty. They do not select a checkpoint or change the rules
below. Match run manifests, seed, SFT source, checkpoint stage and intended
exposure/schedule independently; the pair tool validates scoring, not
how either checkpoint was trained. No trained comparison has run here.

## 6. Decision rule

Compare on pooled fixed95+panel391 after SFT (KD-off arms for the tokenizer decision, so KD cannot confound it).
1. Primary: answer BPB. A tokenizer wins if its BPB is lower by at least 2% relative AND its clean-ending rate is not more than 2 points lower. With three sizes, compare 2K vs 8K and 4K vs 8K against the incumbent 8K LFM3; 2K or 4K replaces it only if it clears the rule, and 2K must also beat 4K by the same margin to be chosen over 4K.
2. If BPB is within 2%: the higher clean-ending rate wins if the gap is 3+ points; otherwise tie.
3. Tie goes to 8K LFM3 (smaller engineering change: same head geometry class, higher bytes/token, 26% fewer steps than 2K, 12% fewer than 4K). The 2K cost row (section 8) lowers N64 head time, so a 2K tie on quality can be revisited by the lead, but is not the default.
4. Pretrain val BPB must agree in sign with the SFT BPB; if it disagrees, report both and let the lead decide.
5. KD (per tokenizer): keep KD if KD-on lowers answer BPB or raises clean-ending by 2+ points versus KD-off with no regression in the other; otherwise drop it. KD results never change the tokenizer choice.

## 7. CPU smokes (20 steps, batch 2, seq 128, QAT int4 q15, finite guard abort)

| | params | step-20 loss | val_nll | nonfinite |
|---|---|---|---|---|
| 2K | 925.3M | 6.64 | 6.48 | 0 |
| 4K | 926.8M | 7.18 | 6.96 | 0 |
| 8K LFM3 | 930.0M | 7.71 | 7.55 | 0 |

Command (variant V = 2k, 4k or 8k, D = data dir, TK = tokenizer, A = this dir):
`PYTHONPATH=. python -B experiments/t64_quality/train_t64cs_d640.py --data-dir $D --save-dir $O --tokenizer $TK --arch-file $A/arch_$V.json --seed 1996 --steps 20 --batch-size 2 --seq-len 128 --grad-accum 1 --mix fineweb=0.17,tinystories=0.53,instruct=0.30 --no-persona-eval --device cpu --lr 0.0004 --lr-schedule wsd --wsd-cooldown-frac 0.15 --min-lr-frac 0.1 --warmup 5 --weight-decay 0.1 --engram-lr-mult 5.0 --aux-coef 0.01 --qat-start-frac 0 --qat-bits 4 --qat-scale q15 --log-every 5 --val-every 20 --val-seqs 8 --ckpt-every 20 --finite-guard abort --moe-dispatch static`

Historical 5.33 BPB pilot used the superseded shifted evaluator; do not reuse that number. The v2 pipeline has a six-row CPU random-model smoke, not a trained quality comparison.

## 8. SC64 tokenizer cart asset and byte cost (t-train.34)

Tool: `codesign/rdram_placer/tokenizer_cart_asset.py` (tests: `test_tokenizer_cart_asset.py`). Builds `T64TOKC1` (`visitor_cart_layout.build`) for the LFM3 2K/4K/8K tokenizers, requires two builds to be byte-identical, derives a visitor-v2 ledger (cart_sdram, `tokenizer_cart_asset` = rom_offset 5343264, bytes) and runs `check_ledger` (PASS_LEDGER_V2_LIMITED on all three), then decodes 1000 heldout lines (fixed95 + panel391 text; every 8th wrapped in bos/user/eos) through the compiled C reader and compares to `tokenizers.decode` byte for byte: 0 mismatches on every size.
`PYTHONPATH=<repo> python -B codesign/rdram_placer/tokenizer_cart_asset.py --out DIR --heldout-dir /Volumes/NVM/Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1`

| | 2K | 4K | 8K |
|---|---|---|---|
| tokenizer sha8 | b6dca7ac | 5d42c7c3 | 4918b865 |
| asset sha256 (first 16) | 5ba1aa45ededd042 | 115b863de26bb3d2 | b9f78b5e4d2b42b4 |
| SC64 bytes | 157,736 | 317,992 | 639,528 |
| headroom in the visitor fixture slot only | 599,040 B | 438,784 B | 117,248 B |
| C reader replay: token IDs decoded (1,000 lines per size) | 42,906 | 35,440 | 30,384 |
| C reader replay: decoded bytes / mismatches | 120,543 / 0 | 120,543 / 0 | 120,543 / 0 |
| merges / hash slots | 2,548 / 8,192 | 5,865 / 16,384 | 13,253 / 32,768 |
| of which hash table / index / pool | 131,072 / 16,384 / 9,180 | 262,144 / 32,768 / 21,980 | 524,288 / 65,536 / 48,604 |
| RDRAM bytes, cart-resident | 564 (reader state) | 564 | 564 |
| RDRAM bytes if tables were resident | 157,660 | 317,916 | 639,452 |
| 657 KB slack left if resident (657 KiB = 672,768 B) | 515,108 | 354,852 | 33,316 |
| embedding V x 640 INT4 / INT8 | 640 KiB / 1,280 KiB | 1,280 KiB / 2,560 KiB | 2,560 KiB / 5,120 KiB |
| untied head 128 x (640+V) INT4 / INT8 | 168 KiB / 336 KiB | 296 KiB / 592 KiB | 552 KiB / 1,104 KiB |
| emb + head INT4 / INT8 | 808 KiB / 1,616 KiB | 1,576 KiB / 3,152 KiB | 3,112 KiB / 6,224 KiB |

Reading: with the tokenizer on the cart (cart_sdram) the RDRAM slack changes only by the 564 B reader state, for any of the three sizes; the asset costs SC64 space (0.15 to 0.61 MB, versus the 16K prior's 756,776). Under the inherited visitor slack estimate, resident 8K tables would leave just 33,316 B before other candidate allocations. This is not a D640 fit or overflow measurement. Embedding and head bytes are raw weights (no scales/codebook) and are the only vocab-dependent model cost; INT4 8K to 4K saves 1,536 KiB, 4K to 2K 768 KiB.

The candidate ledger is **HOST_FIXTURE_ONLY**: it rejects offsets outside the 756,776 B visitor fixture slot starting at ROM byte 5,343,264, and requires 16-byte alignment. The linked identities and physical samples are the visitor's, not the candidate's; `PASS_LEDGER_V2_LIMITED` is not a D640 ROM or SC64 admission result. The host replay checks ID-to-bytes decode only. The D640 release evidence still needs the candidate ELF/ROM, final tokenizer offset and non-overlap/byte-bound proof, and parity and memory measurements tied to that same image.

### 2K cost row: bytes/token and N64 head/softmax time (b-856u0)

| | 2K | 4K | 8K |
|---|---|---|---|
| text bytes per token (mix, train files) | 2.609 | 3.075 | 3.515 |
| tokens per byte vs 8K | 1.347x | 1.119x | 1.000x |
| head+softmax ms/token, scaled estimate | 4.5 | 8.0 | 14.8 |
| head ms per 1,000 text bytes | 1731 | 2587 | 4220 |

Head ms scales the old SIM/analytic 16K rank-128 head subtotal (28.595 ms: RSP + CPU + invalidate + epilogue, dense G5/R2/F1344 schedule) by (V+640) x 128 weight bytes; the Tick slope (about 1.709 ms per 1K vocab) gives the same order. These are scaled estimates, not Ares measurements; the only Ares-measured point is decode-only `g3_rank_head` 23.238 ms at 16K on the D640 E10 ROM. Reading: per generated byte the 2K head is cheaper than 8K (about 1.73 vs 4.22 ms/byte) even though 2K needs 1.35x more tokens per byte, but the body (transformer, MoE, Engram) cost per token is unchanged, so end-to-end 2K generates fewer bytes per second unless the body is cheaper than about 25 ms per token. Check this break-even against the Tick/FLOOR body time before choosing 2K on cost.

### LFM3 prompt ingestion: C diagnostic, not an admissible encoder

The cart lookup is not just the LFM3 Split pretokenizer: all three retained
LFM3 tokenizers set `ignore_merges=true`. After matching the ASCII Split
boundaries, the bounded C merge path agrees with the same tokenizer with only
that flag switched off, but it sends different IDs from the actual tokenizer.
The aggregate SHA-bound replay is in `lfm3_cart_merge_diagnostic.json`.

| LFM3 vocabulary | In-contract cases | C vs merge-only differences | C vs real differences | Whole-piece exception IDs |
|---|---:|---:|---:|---:|
| 2K | 1,553 | 0 | 35 | 27 |
| 4K | 1,553 | 0 | 55 | 68 |
| 8K | 1,553 | 0 | 96 | 133 |

The test uses 1,000 sealed strings plus public edge/random/control cases;
144 strings fall outside the ASCII/non-NUL/512-byte interface and are not
scored. Exception counts enumerate all non-control vocabulary pieces before
pretokenization, so some may be unreachable from this ASCII controller. The
C diagnostic is opt-in, is not the guest runtime encoder, and is not a release
path. The next step is a SHA-bound whole-piece exception index with full byte
confirmation against the cart piece (not hash-only matching). Re-run the
actual flag-on reference after integrating it. Only then attempt candidate
ROM linkage and verify the exact linked extent, target IDs, and RDRAM.
A decode-only pass does not qualify prompt ingestion.

### ASCII host ID parity with the LFM3 whole-piece appendix

The optional `VISITOR_LFM3` cart adapter uses the same C1 piece and merge
tables plus a versioned big-endian appendix: 8-byte magic `T64LFM31`, 4-byte
record count, then sorted (FNV-1a-32, piece ID) records. It uses the fingerprint
only to find candidates; a full byte comparison with the named C1 piece is
required. Legacy C1 encoding rejects extended assets; the LFM3 adapter rejects
missing/malformed appendices. An immutable tokenizer SHA is required by the
builder and the emitted asset SHA must be bound to the candidate manifest.
The cart reader struct is unchanged; the hot path does add temporary stack
and cart callbacks, not a measured target RDRAM or cycle result.

| LFM3 vocabulary | Appended bytes | Asset bytes | Exact ID cases / differences | Standalone bypass IDs tested |
|---|---:|---:|---:|---:|
| 2K | 228 | 157,964 | 3,043 / 0 | 27 |
| 4K | 556 | 318,548 | 3,084 / 0 | 68 |
| 8K | 1,076 | 640,604 | 3,149 / 0 | 133 |

The replay adds all reachable whole-piece witnesses and exhaustive short
strings over an ASCII boundary alphabet. Collision, truncation, mode mismatch
and injected callback failure are checked in the host tests. Callback count
rose about 50–64% relative to the incorrect merge-only path on this replay;
raw callback payload changed by less than 1%. These are **host logical
callbacks**, not aligned PI transactions or timing. See the full asset hashes
and counts in `lfm3_cart_ascii_parity.json`. The builder and the adapter are
available, but the retained 16K visitor build is unchanged and no candidate
ELF/ROM has been linked. The release gate remains exact candidate image,
DFS offset/extent, physical prompt parity, peak RDRAM, and PI timing.

### Linked VR4300 fixtures (offline; not model ROMs)

`link_lfm3_cart_fixture.py` links the real libdragon PI adapter and embeds
the host-verified LFM3 asset in separate, tokenizer-only ROMs. It checks
that the ROM boot TOC points to the exact DragonFS image and that the named
directory and fast-lookup entries agree on the asset's bytes and extent.

| Vocabulary | ROM size | Linked tokenizer interval [start, end), bytes | Built-in ID probes |
|---|---:|---:|---:|
| 2K | 294,912 | [135,216, 293,180) | 28 |
| 4K | 458,752 | [136,000, 454,548) | 69 |
| 8K | 786,432 | [137,232, 777,836) | 134 |

The linked symbol table shows 564 B for the reader and 512 B for the PI
bounce buffer; GCC reports individual stack frames (including 2,216 B
for the span encoder and 648 B for the exact-match lookup), not measured
peak stack or a whole-model RDRAM budget. The ROMs contain the probe
expectations but have not been booted. The fixtures do not provide a
candidate model link, on-target ID/PI telemetry, or deployment approval.
See `lfm3_cart_link_fixtures.json` for the artifact identities.

### Opt-in bounded UTF-8 prompt parity

`VISITOR_LFM3_UTF8=1` with `VISITOR_LFM3=1` enables the existing cart adapter's
length-delimited prompt entry point (still named `visitor_encode_ascii`) to
accept canonical UTF-8, excluding NUL, up to 512 bytes. Other cart tokenizer
modes retain their ASCII guard. Tokenizer JSONs are unchanged; their BPE
assets are byte-identical to the ASCII fixtures. The builder can also index
valid UTF-8 whole-piece exceptions for other supported LFM3 bundles. The
classifier was generated from the Unicode regex properties in the pinned
`tokenizers==0.23.2` engine, and the generator verifies the contraction fold
set. BPE reads the exact original UTF-8 bytes; no Unicode normalization.

On the exact SHA-pinned 2K/4K/8K assets, the host C adapter matched **all
12,102** ID sequences on the [bounded UTF-8 panel](lfm3_cart_utf8_parity.json).
This panel includes mixed-script/whitespace boundaries, supplementary
characters, control markers and exactly 512-byte inputs. All ten malformed,
NUL, or overlong-byte test inputs were rejected per size. This is a bounded
parity check, not proof for every input. A synthetic non-ASCII whole-piece
exception also matched, although the three pinned assets need no such record.

`link_lfm3_cart_fixture --utf8` produced VR4300 links with 35/76/141
embedded oracle probes and unchanged TOC/DragonFS exact extent checks, at
`Tensor64-Private/results/lfm3-utf8-cart-link-fixtures-20261118/`. The linked
class table is **6,436 B of read-only data** in each fixture; include it in
the RDRAM budget, not the cart asset. The fixtures were **not booted**. Host
callback totals are not PI timing. Do not promote these links until admitted
target replay and measured peak RDRAM; the controller/trained-model link
remains separate.

### Count the linked cart adapter's transactions before target admission

The offline [request receipt](lfm3_cart_pi_requests.json) runs the real C
PI adapter and LFM3 UTF-8 reader against exact bytes from the three linked,
unbooted fixtures. The stub rejects unaligned transfers, bank crossings and
reserved-window access. All 35/76/141 built-in oracle cases pass for every
reader variant. Each prompt starts with an empty hash cache; init is reported
separately (3 transactions, 52 B). No ROM, ABI, or production reader changed.

| Vocab | 512 B stock calls / bytes | 256 B trial calls / bytes | 128 B trial calls / bytes |
|---:|---:|---:|---:|
| 2K | 821 / 102,874 | 826 / 55,002 | 831 / 30,426 |
| 4K | 874 / 105,306 | 879 / 56,666 | 881 / 31,066 |
| 8K | 912 / 110,154 | 915 / 58,442 | 917 / 32,074 |

Totals above are for eight public synthetic ASCII/UTF-8 prompts (184 input
bytes), not a workload latency estimate. The 128 B trial cuts requested
transfer bytes about 70–71%, with 5–10 extra DMA requests, and would remove
384 source-level bytes from the one-page hash cache. The 256 B trial is a
middle point. Prioritize **128 B versus stock** for an eventual paired
target test. Compare total encode wall and PI wait at matched fetch
addresses, cache state and timing, report actual linked and peak RDRAM,
and retain exact ID checks; smaller bursts may pay a per-command penalty.
Do not combine with a new byte-map cache in the same comparison. Both
trials patched the copied reader only in a host temporary directory;
no candidate was linked or booted.

Reproduce from the repository with
`.venv/bin/python -m benchmarks.n64.g3_champ16k_runtime_v1.audit_lfm3_fixture_pi /Volumes/NVM/Tensor64-Private/results/lfm3-utf8-cart-link-fixtures-20261118`.

### Unbooted matched-address 128 B / 512 B instrumented links

The next A/B now has six linked VR4300 fixtures (two per vocabulary), retained
in `Tensor64-Private/results/lfm3-utf8-cart-page-ab-trace-20261118`.
The original fixture ROMs are unchanged. Each pair places identical asset
bytes at ROM offset `0x40210`; this controls PI bank/address differences.
The ordinary 512-byte reader remains the build default; the 128-byte
selection is opt-in and does not change the T64TOKC1 on-cart format.

The [paired receipt](lfm3_linked_page_pair.json) binds both ELF and ROM hashes
for all three vocabularies, asset bytes and range, and probe counts. Linked
`cart` is 180 B versus 564 B, with the 512 B DMA bounce unchanged.
The stub replays the exact PI adapter against each linked image, with
exact IDs across all 252 probe cases per variant. Separately, the native C oracle passes 12,102 UTF-8 cases
per page size with zero ID mismatches and rejects 30 invalid cases per size
(10 per vocabulary). These are host results, not measured N64 performance.

The trace-enabled links reset cart-reader state before each probe and log
an index, ID sequence, PI ticks, request count, transferred bytes and
encode wall ticks. Do not run either on a target without separately
admitted access. Once admitted compare the same index at the same PI clock
and reset policy; report paired total wall/PI ticks and reject any ID
mismatch. A trained-model link, its integrated residency, and on-target
peak RDRAM remain independent gates.

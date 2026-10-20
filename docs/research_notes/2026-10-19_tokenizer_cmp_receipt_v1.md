# Tokenizer comparison receipt — 8K / 12K / 16K

Updated: 2026-10-20 09:30 PDT
Status: **completed with one recorded T: I/O ceiling excursion**. The corpora, manifest, static queue JSON, trainer path fix, and regression coverage are committed on `main` and pushed. The queue was not appended or deployed.

## Fresh tokenizer and sample provenance

All three production tokenizers used the same deterministic training sample SHA-256 `effccc779246d2c8e38425130ffbc12874393c5eb5f8e98f2c91f5289ac3357b` and the same ByteLevel BPE procedure (tokenizers 0.20.3). The per-arm `build_manifest.json` files record these tokenizer SHA-256 values; the Mac-side review copies were independently checked with `zhash` against the manifest values.

| Production tokenizer | Vocabulary | `tokenizer.json` SHA-256 | `build_manifest.json` SHA-256 |
|---|---:|---|---|
| tok08k | 8,192 | `b9689aa3f060512d0d07c982e23035d77bcd8030e0e176a8aa680991952b0009` | `6a04a972fb1274ff4c20f45ae04a9462cee4e88712d815f5da8d4ed087ff7775` |
| tok12k | 12,288 | `9791c9ba01ec3b0fa8c0196e63e9ccc0f3598c422af36d70ed74884eabaea1f1` | `8a11f049ce5a75e8bf958235e345d3b022ba8affd1e58281fce15cb074bdd8e4` |
| tok16k | 16,384 | `075be7566c531cb9ac9caf6372208577d397e221087dac2868ad156172167599` | `4e6349a74892ffb33f6b6209c682a92649d45e2f3cbde88fb42e00299b073aa9` |

## Production compile

The first full compile (started 07:39:40 PDT) stopped at 08:12:45 PDT because val document spans were read from the train token memmap. The compile loop passed a val span into `_load_raw_text` while supplying `train_{family}.bin`, causing the frozen-tokenizer SHA round-trip to fail. The fix opens read-only train and val token shards with the same path/size checks, then selects the matching map by split. The existing `_load_raw_text` limiter accounting remains in the call path. The failed roots were retained as `failed_20261020_0812_corpora_{08k,12k,16k}.tmp`; old-code parity roots were left intact.

Added `test_compile_uses_distinct_train_and_val_shards_and_finalizes_all_arms`. Its toy fixture gives every family and split distinct shard contents and offsets, then runs the production compile through selection, shared training order, per-arm manifests, `.tmp` to final directory renames, and the top-level `corpora_manifest.json`.

The corrected full compile started 08:30:15 and finished 09:10:31 PDT (40m16s), reusing selection plan SHA-256 `a1b95995076f56fa0cf909ef4285681f5516772c2480ef2837811abdf530e610`. It ran CPU-only at BelowNormal priority with four threads / affinity mask 15. All three final roots and their general/knowledge manifests exist; no `.tmp` roots remain. The top manifest SHA-256 is `0b6ebf97f1c119e27d680c161438d981d3bcb12cb6f7d8318a76078dfa0a5d2d`.

Selection contained 632,086 training-order rows: general 424,731, simplewiki 79,725, facts 127,630. The selected UTF-8 document budget is 2,434,253,857 bytes, identical for all arms. All three order files have SHA-256 `d33aa771cc2f98791563cf42028b37acfb22b2a68b7aa7aa99a4cd5291e1e026`. Lead independently verified old-partial byte parity over 6,131 / 6,140 / 6,147 documents for the 08K / 12K / 16K arms.

| Arm | Train tokens incl. EOS (general / simplewiki / facts) | Total | 131,072-position steps | Matched warmup |
|---|---:|---:|---:|---:|
| 08K | 507,008,580 / 39,001,535 / 104,000,295 | 650,010,410 | 5,556 | 260 |
| 12K | 476,148,342 / 36,631,741 / 98,638,048 | 611,418,131 | 5,260 | 246 |
| 16K | 457,944,803 / 35,270,320 / 95,611,821 | 588,826,944 | 5,088 | 238 |

The output-head compute scales with vocabulary. For the queue's 131,072 positions/step and `d_model=512`, a dense output projection costs `2 × positions × d_model × vocab_size` FLOPs in the forward pass. Counting forward, hidden-gradient, and weight-gradient matrix multiplies gives this approximate training head cost (it excludes attention, MLP, optimizer, and other model work):

| Arm | Forward head FLOPs/step | Approx. forward + backward head FLOPs/step | Relative head cost |
|---|---:|---:|---:|
| T08 | 1.100 TFLOPs | 3.299 TFLOPs | 1.00× |
| T12 | 1.649 TFLOPs | 4.948 TFLOPs | 1.50× |
| T16 | 2.199 TFLOPs | 6.597 TFLOPs | 2.00× |

Across the queued step counts, the corresponding head-only training work is approximately 18.327 / 26.025 / 33.566 PFLOPs for T08 / T12 / T16. These figures isolate the vocabulary projection and are not total-training FLOP estimates.

The compile selected 665,296 documents across train and val in 40m16s (about 275 docs/s overall); the isolated 200-document production-loop benchmark was 219.873 docs/s. The persisted plan prevented repeating selection.

Resource monitor evidence for the final run: 421 samples; minimum free RAM 219,648,417,792 bytes; thread limit stayed at four; no W5P `tok_s` drop was recorded. One T: drive sample exceeded the 200 MiB/s ceiling at 09:08:46 PDT (567,803,569 bytes/s); the monitor logged the excursion and enabled its I/O wait. The corpus compile still completed. The earlier stopped run also recorded two T: ceiling samples (681,364,130 and 512,072,691 bytes/s). These are reported as measured; the drive counter is aggregate T: activity.

## Queue and tokenizer path

Created `experiments/t64_quality/queue_long_v2_append_tokcmp_v1.json` (SHA-256 `36ce50fb7977569e2a37d6fdc86fe9a27d92cb7cd1d62e4586e644f48da9c227`) with rows ordered T08 + BPB + byte-normalized MC600, T12 + BPB + byte-normalized MC600, T16 + BPB + byte-normalized MC600, then T08b + its two evals. Training uses L255, QAT 4, WSD 10% cooldown, matched mix/policy/order, and the exact steps above. T08, T12, and T16 use seed 1996; T08b is a T08 clone with seed 1997 only. The pinned order file fixes the training document stream across seeds. The seed controls initialization/training randomness (including dropout; L255 dropout is zero); the final BPB and MC600 rows use the shared fixed samples. Intermediate validation sampling remains seed-derived.

The queue passes `tokenizer.json` file paths. Added `normalize_tokenizer_dir` in `train_t64cs.py`, used by both training startup and `val_rescore_v1.py`, so a directory still behaves as before and an existing `tokenizer.json` path resolves to its parent for corpus validation. The factual evaluator and BPB scorer load the file path directly. Regression coverage checks the helper against a toy compiled corpus, verifies `queue.command` emits the file path for all T08/T12/T16/T08b eval rows, and loads the file path through both evaluation tokenizer loaders. No JSON ID or order changes were needed.

## Evaluation evidence

The corrected fixed-sample eval manifest SHA-256 is `ed241bc01935b321da83bf34071f97f480b1a396de66d59d674ccf023fcfbae4`; val JSONL SHA-256 `2c02e41eca3698b0c459b6b78cd6d4ea47a89ec20a5c0e3302738401d6025451`; G1 JSONL SHA-256 `9225f1b1cf2c539cc831e0531ab40c7be83e5b32f17ae9c4b00846ffebb81aae`. General-val bytes/token: frozen 3.83257, 08K 3.86213, 12K 4.11250, 16K 4.27776. G1 bytes/token: frozen 3.85239, 08K 3.85679, 12K 4.10384, 16K 4.26577. Lead's frozen-8K L255 gate passed: general +4.7e-5, simplewiki -1.1e-5, facts +1.5e-5 nats/token versus the val-rescore reference.

## CPU smoke evidence

The earlier Mac trainer smoke artifacts are under `/Volumes/NVM/AI Agent Runtime/tmp/tokenizer_cmp_20261019_smoke/`. They used tiny synthetic data and 20 optimizer steps for each vocabulary size, with `--device cpu`, batch size 1, sequence length 8, and a 64-wide two-layer/two-loop model without MoE or Engram. `gpu_peak_gb` is null in both run records. It verifies that the trainer can complete a tiny 12K/16K run; it is not production-tokenizer quality evidence. The scratch tokenizers used for these smokes have SHA-256 `3ffc7a02fc9d70f32d6e9ceb4d35bab2970ed0322f69e418482b37310bcd822d` (T12) and `725b6c8d906d49ecaf49a00d47a1709cdc7f1fb3015c281acdd9b63a793a9878` (T16); their BPE vocabularies and merges differ from the production tokenizers above. The tiny training data SHA-256 values are `2dc7eb45588da66817031eb10ac7e72777442100d1fee55d441d08e92599a0a8` (`train_fineweb.bin`) and `27f335e0faa10207b8bea688658d2066d600e334b3b2bb2e9dccf74b67aaa00f` (each validation file).

| Smoke | Step 5 loss → step 20 loss | Step 20 validation NLL | Final checkpoint SHA-256 | Progress log SHA-256 |
|---|---:|---:|---|---|
| T12 | 9.5040 → 9.1025 | 9.1845 | `6c1ebe0cc552272d63fe376b60c1b1913011659b9f6600738d42d04ac67e14bc` | `914523bb184d1554f42dcc701c3ea63999152a395109b24e25bd9d29425c6af0` |
| T16 | 9.7115 → 9.4750 | 9.5124 | `cd4b988bbad1df9a83a276fee7f4920fe36a41e7f39d534863544f51304bee94` | `b2e1a62a793766be52a042d3c99d4005c15fd7555974fb5aa732915c98839567` |

The BPB CLI was also run in a visible CPU-only job on the tiny T12 checkpoint (`step=20`, two CPU threads, no GPU) against three synthetic val rows and one G1-style row. Inputs and output are under `/Volumes/NVM/AI Agent Runtime/tmp/tokenizer_cmp_20261019_smoke/bpb/`. The input rows passed `validate_sample_rows`, including the G1 EOS count. Output SHA-256 is `12f0cca426e1065348c82cda596196fbcfa6878612b32b4d428560f5fce4ef1f`; the visible run finished successfully in 0.02 s (`20261020T162721Z-16698`). It reported val BPB of 13.32115 / 13.31908 / 13.36707 for general / simplewiki / facts and G1 BPB 13.85196. This tiny synthetic result checks scorer execution and schema only; it is not a tokenizer-quality result.

## Verification and handling

From the repository root, the completed implementation previously passed the tokenizer, queue, trainer, extra-corpus, locked-eval, and factual-eval suites (66 passed). Current-main revalidation across `test_tokenizer_cmp_v1.py`, both existing queue suites, `test_train_t64cs_long_v1.py`, extra-corpus, locked-eval, and factual-eval suites passed: **63 passed in 1.51 s**; a separate `test_grade_tokenizer_cmp_v1.py` run passed **4 tests in 0.04 s**. `py_compile` and `git diff --check` passed. The end-to-end compile fixture and tokenizer-file command/path regressions are included.

Relevant review files: `experiments/t64_quality/build_tokenizer_cmp_v1.py`, `train_t64cs.py`, `val_rescore_v1.py`, `test_tokenizer_cmp_v1.py`, `test_extra_corpus_root_v1.py`, `test_eval_factual_likelihood_v1.py`, and `queue_long_v2_append_tokcmp_v1.json`. Production outputs and the resource log are under `T:\z-scratch\t64q1\tok_cmp_20261019\`. The package and receipt are committed on `main` and pushed; no queue append or deployment was performed.

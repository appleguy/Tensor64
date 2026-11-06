# SCO-179 / N7 report — certified block skipping

**Disposition: retain the existing full scan; retire the traffic-saving claim for the trained-head observations.** Both conservative schemes are sound for the declared Q6 integer ABI in the proof and HOST tests. Their metadata is too costly for the pruning observed on the compatible trained 8K head. Favorable synthetic 16K clusters establish conditional feasibility only. No Lead physical microbenchmark packet is justified by the trained-head evidence.

**Evidence: HOST and ANALYTIC only; UNCLEAN.** No EMU, SIM or PHYS execution, GPU, training, teacher scoring, console/SC64/device access, lock, upload, firmware or storage-device writes, or spend occurred. No private corpus or lockbox was read or scored. This is not a model quality, whole-model fit, deployed Arch-A exactness, or N64 throughput result.

## Delivered and pinned

All writes are under `/Volumes/NVM/Paperclip/workspaces/tensor64/novel_n7_streaming_head/`. Canonical Tensor64 was read only. The implementation/proof/results commit in the separate Paperclip workspace is **`768b7babc2a54b1a5b2d9cff07e2dc6a818b5f74`**. Canonical source snapshot: **`e06dc0dbdccdfb2c32d368357a7179e915cb976c`**; individual file hashes in `source_manifest.json` are authoritative in the concurrent checkout. No legacy sessions or source changes were reset, cleaned, stashed, or adopted as instructions. Only this task's paths were committed; nothing was pushed. The report commit is `ed2cf8c` plus the subsequent provenance correction recorded in the issue delivery footer; unrelated writers advanced shared HEAD between our commits.

- `harness.py`, `skip.c`, `build.py`: runnable full-scan, certified-skip and validation paths. The baseline is the unchanged vendored canonical `head_argmax.c`; original code/scales readers and quantization helpers are linked into the native build.
- `ABI_AND_BOUNDS.md`: exact representation, two bound derivations, integer overflow limits, tie proof, metadata binding, and float-ABI counterexample.
- `validate.py`, `asan_smoke.c`: deterministic adversarial, exhaustive-subspace, randomized and sanitizer fixtures.
- `evaluate.py`, `results/evaluation.json`: every query's decisions, checks, hashes, bytes, operations and scratch; summary tables and whole-head HOST timing.
- `LEDGER.md`: factor and metadata bytes, alignment/call counts, operation formulas, live scratch, resident-versus-streamed assumptions and full-scan fallback.
- `README.md`: build and reproduction commands. Compiled native products are rebuildable, not committed. The bundle contains no trained weights or private corpus material.

## Numerical contract and source findings

Arch A is untied input embedding plus A[512,128] and B[128,16384]. Packed orientation is A transpose [128,512], B transpose [16384,128]. Codes are [-8,7] in the original group-major 8×64 planar tiles; Q0.15 integer scales are 0..32767, with zero only for all-zero tiles. The newer tile exporter admits those zero tiles; the older e2e exporter rejects zero scales.

The declared B input is the actual clipped/rounded INT16 rank vector in [-8191,8191]. Score is the sum of **two separate group floors** `floor(dot*Q15/512)`, followed by maximum signed Q6 integer, then lowest token ID. Bounds consume the serialized effective integer weights `code*scale`, so every runtime group floor is included and no floating-point bound error is hidden. Rank quantization is identical for baseline and skip. Complete-head HOST timing includes quantizing hidden[512], A, rank requantization, all bounds, block selection, fetched B rows and final argmax.

The training factorized QAT branch has two floating linears without this intermediate requantization. The old 8K e2e simulator and synthetic factorized ROM also differ from each other at that boundary. No equivalence to those broader graphs is claimed. N1 ([SCO-173](/SCO/issues/SCO-173)) had no saved ABI document at the checks made during this task; N7 therefore declares its own restricted contract instead of silently assuming one.

A material source finding was reproduced: Q6 scores **234845184 and 234845185** become float logits **3669456.0 and 3669456.0** at scale 1. The original fused integer path selects token **1**; the original float-output path selects token **0**. Positive common scale alone does not preserve argmax ties through IEEE rounding. N1 received this counterexample in comment `25d0c481-93f5-4564-ae46-798763ef3c0d`. It is a baseline ABI distinction, not an unsound skip or token mismatch against the specified integer baseline.

## Two schemes and validation

1. Component intervals: per block/coordinate minima and maxima of `code*scale`, sign-selected by the rank code, with separate per-group floor. Metadata is 1,024 bytes/block.
2. Integer centroid plus per-group L1 radius: exact rounded integer center, radius recomputed around that center, and query group infinity norm. Metadata is 528 bytes/block after padding.

Each has a 96-byte bound/weight/version header. The highest-bound block is evaluated first, then natural token order; there is no vocabulary permutation or stored shortlist. A block is skipped only if its bound is below the incumbent, or equal with all IDs greater than the incumbent ID. All bounds are checked against full block maxima during validation; every skipped row is checked for score/tie safety. Forged metadata is rejected even after its payload hash is recomputed.

- **1,862 correctness cases:** 1,749,184 row scores checked; 1,107,953 skipped rows in 17,490 skipped blocks checked. Zero bound failures or integer score/token/tie disagreements.
- The same **1,862 cases passed UBSan** with abort-on-error.
- Standalone **ASan+UBSan passed 148 native calls**, including exact-sized buffers, partial vocabulary tiles, later-block-first all-equal ties, fallback and complete-head calls.
- **1,156 evaluation cases:** 17,367,040 row scores and 6,951,648 skipped rows checked; zero disagreements.
- Covered 16K fixtures, vocab ends 1/7/8/9/31/32/33/127/128/129/255/257/16383, block sizes 8..512, 625 exhaustive four-coordinate queries spanning both groups, 200 randomized shape/query fixtures, zero/tiny/extreme scales, clipping limits, negative-floor residues, cross-block ties, all-equal logits and deliberately high-bound/low-value blocks.

An initial result-serialization attempt failed on a NumPy integer type after the numerical assertions completed. The report serializer was corrected; recorded ordinary/sanitized suites and final evaluation are successful. No arithmetic mismatch was discovered or relaxed. The experiment uses identical queries across schemes and block sizes for each family.

## Traffic result: separate synthetic from trained

The 16K factor term is **1,089,792 bytes**: A=33,024 and B=1,056,768. It is a declared scenario, not a candidate fit. The table below uses 128-row blocks and charges cold metadata, a 96-byte header and aligned factor reads. Savings are relative to full B; A is common to both arms.

| Weight/query population | Blocks skipped | Interval net bytes saved/query | Centroid + L1 net bytes saved/query |
|---|---:|---:|---:|
| Synthetic random 16K, 16 queries | 0% | **−131,168** | **−67,680** |
| Synthetic identical rows within 128-row clusters, 16 queries | 99.21875% | **917,344** | **980,832** |
| Synthetic high-bound/low-value adversary, 16 queries (mean) | 0.6836% | **−123,944** | **−60,456** |
| Trained 8K factors, 16 synthetic hidden vectors | 0% | **−65,632** | **−33,888** |

The cluster and all-equal controls deliberately make the certificate tight. They are not trained-head pruning rates. A query-aligned winner cluster saves bytes only for its designed query in this 16-query set; extrapolating its attractive best case would be misleading.

The trained artifact was the only rank-128 match in 274 inspected receipt/config/manifest files under the known t64q1 store: **8,192 vocabulary, step 7,630**, untied input. Checkpoint SHA-256 **`ab2281af34e710c2f19b8a4e36c46f414a1fb3db5389c0a9b7eaf093da371c0d`**; exported blob **`744e364505d758273ff86fa8220367c36cf3d3aa88f48e93391d7f2e6459dede`**. Whole blob and A/B section hashes were verified. Synthetic hidden vectors pass through that real A and the pinned rank quantizer; no corpus-derived hidden vectors are used.

Across block sizes **8,32,64,128,256,512**, both schemes, and 16 hidden vectors, **all 192 trained-head cases lose cold bytes**. Even B=8 intervals skip only 12 of 16,384 total considered blocks; mean loss is 1,076,936 bytes/query. This 8K observation cannot prove what a future trained 16K export will do, but it gives no basis for promoting these schemes now.

## Cost and timing limits

At 16K/B=128, interval/centroid bound work is 16,384/16,640 INT64 product-add terms and 256 floor operations, plus first-block selection and tie checks. Every fetched block adds 16,384 dot MACs and 256 scale products/floors. No-skip fallback costs a full scan **plus** 131,168/67,680 metadata bytes; the first block is not fetched again. Positive cold saving requires at least 16/9 skipped blocks respectively.

Original plane layout needs four reads per fetched 128-row block: 4,096+4,096 code bytes and 32+32 scale bytes, all charged. Small-block scale reads are rounded to 16 bytes and image-end padding is required. A resident B has no baseline PI factor reads to save. Resident metadata saves repeat metadata traffic but consumes its entire RDRAM allocation; it does not rescue the no-pruning result.

Proposed single-buffer B-stage scratch is **10,960/10,464 bytes** including bounds, rank state, metadata record, factor staging, debug flags, a proposed output tile and scalar reserve. Double factor buffers raise this to **19,216/18,720**. Retaining A and full-head inputs adds **36,640** before unmeasured code/stack/allocator integration. These are explicit planning ledgers, not measured N64 allocations or a DMEM-fit claim.

Whole two-factor head HOST timing (median of 7 alternating calls; ms):

| Input | Scheme | Full scan | Bound + scan |
|---|---|---:|---:|
| trained_8K_synthetic_hidden | interval | 1.543 | 1.511 |
| trained_8K_synthetic_hidden | centroid + L1 | 1.549 | 1.538 |
| random | interval | 2.994 | 2.964 |
| random | centroid + L1 | 2.829 | 2.716 |
| aligned_winner_cluster | interval | 3.052 | 0.129 |
| aligned_winner_cluster | centroid + L1 | 3.113 | 0.138 |

All bound work is inside the timed path. Offline metadata creation and load-time verification are outside. Host factors/metadata are resident; no transfer or cache-maintenance schedule is emulated. Small no-pruning differences can reflect native code layout and host noise. These numbers predict neither VR4300 speed nor physical benefit. A future survivor requires whole-head physical timing including bounds, transfers, ordering, cache maintenance and fallback.

## Commands and exact next step

Run from `novel_n7_streaming_head/`:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 build.py
PYTHONDONTWRITEBYTECODE=1 python3 harness.py --mode full --case random
PYTHONDONTWRITEBYTECODE=1 python3 harness.py --mode skip --case clustered --scheme centroid_l1
PYTHONDONTWRITEBYTECODE=1 python3 validate.py
PYTHONDONTWRITEBYTECODE=1 python3 build.py --sanitize
PYTHONDONTWRITEBYTECODE=1 python3 validate.py --sanitize
PYTHONDONTWRITEBYTECODE=1 python3 evaluate.py --queries 16 --trained-export /Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/export_v1
clang -std=c11 -O1 -g -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all asan_smoke.c vendor/head_argmax.c vendor/gemv_i4.c vendor/norm_quant.c -o asan_smoke
./asan_smoke
```

Without the private optional export, omit `--trained-export` to reproduce the synthetic study. Recorded logs and JSON outputs are included. N7 made no source/exporter/kernel changes outside its owned folder.

**Lead review action:** accept the restricted exactness result and negative trained-head traffic decision; retain the existing full scan. N1 should decide the intended integer-versus-float tie ABI before integration. Reopen N7 only when a compatible frozen trained 16K A/B export and declared rank-vector contract exist; rerun these same two schemes on identical authorized hidden fixtures and require positive total bytes after metadata/alignment. Only then prepare a separately authorized Lead physical packet. This task does not request or imply console permission.

**UNCLEAN residual list:** no data-cleanliness claim; no trained 16K observation; synthetic hidden distributions; no proof of QAT/float-model equivalence; unresolved full-student ABI; no implemented target DMA/lifetime schedule; no physical execution/timing, whole-model fit, or quality gain.

## Key artifact hashes

| File | SHA-256 |
|---|---|
| `source_manifest.json` | `a8e59b905949e82bb6ac9770d4ff62373b41b933d9d8834d3edfde17cc32eed5` |
| `skip.c` | `83982ff1ec91a53e3c2bdff3b0fd086e563f205faeb78afab21436b157f02c7e` |
| `harness.py` | `d6eeb1c0e136e4e185ea4c9ca96049a6f1d2bca6458747b0b1d1514790536830` |
| `results/validation.json` | `d23bfbbec3afab9292e1b224096f75cc2b926a27ad7067eea0199d53a278360d` |
| `results/validation_ubsan.json` | `8f89c6111725208f39bc407c44c4fc3b69e389c4b33129f1002f12c22f706886` |
| `results/evaluation.json` | `29871326f3208619a8113b50775587bf17d97df25e6ff17c29ced33a4e58abb0` |

The source manifest lists each input hash. The downloadable bundle also carries `SHA256SUMS` for its exact contents. Report/document and attachment receipts are saved separately in the owned folder's ignored `delivery/` directory.

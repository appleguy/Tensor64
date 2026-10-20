# Data processing workflow profile and Rust pilot

Measured 2026-10-19 through 2026-10-20 PDT on the Mac Pro and WRX80. The Python workflows remain the reference. No admission, dedup, or holdout policy changed.

## Profile results

| Stage | Sample and method | Wall | Throughput | CPU share | Peak RSS | Main hotspot |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| G1 Parquet normalize/screen | First 3,763 rows of one Cosmopedia shard; 4 Parquet row groups, raw compressed input 12,510,032 B; 3 screen workers | 4.641 s | 811 rows/s; 2.57 MiB/s compressed input | 2.114 | 0.62 GiB process tree | See the kernel replay below; raw screen wall includes Parquet decode and JSONL writing. |
| G1 transform kernel replay | 19,817 rows / 130,006,046 B from 21 already-screened pilot JSONL files; one worker, cProfile; excludes Parquet decode and output serialization | 310.438 s | 63.84 rows/s; 0.399 MiB/s | 0.986 | 0.078 GiB | `policy_screen_pretrain_v1.features`: 190.75 s cumulative (61.4% of replay wall); regex `findall`: 112.93 s (36.4%). |
| G2 dedup | 380,817 rows / 2,156,015,015 B (2,056.136 MiB), first 20,000 rows/file, four workers, cProfile | 315.835 s | 1,205.75 rows/s; 6.51 MiB/s | 3.621 | The script-reported 0.00 GiB is a Windows metric fallback and is invalid; see the Rust parity process-tree measurement below. | Pass A: 300 s (~95%); `signature2` 631.13 s summed worker self-time / 972.68 s cumulative worker time. |
| G2 Rust pass A | Same 380,817 docs and 2,156,015,015 B on the matched 21-file Mac pilot; four workers | 531.436 s | 716.9 rows/s; 3.87 MiB/s | Full parity-run process tree: 0.824 | Full parity-run process tree: 0.955 GiB | 112-permutation signatures, exact hash, and offsets; arrays matched the Python reference. Stage speed-up: 3.06×. |
| Root build/tokenization | 379,959 deduplicated docs; 495,271,298 tokens; output 1,145,642,611 B | 288.522 s | 1,316 docs/s; 1.717M tokens/s; 3.79 MB/s output | 2.356 | 2.671 GiB | `Tokenizer.encode_batch`: 214.89 s (74.4% of wall); batch `flush`: 245.94 s cumulative. The tokenizer is already backed by Hugging Face's Rust core. |
| Locked-eval scan | Same 495,271,298-token root; cProfile baseline 52.353 s, unprofiled parity baseline 50.804 s | 50.804 s | 9.749M tokens/s | 0.979 | 0.583 GiB (profiled process tree) | NumPy `isin`/`unique`; `argsort` alone 41.11 s (78.8% of cProfile wall). |
| Fetch SHA-256 | One raw Parquet shard, 1,175,620,980 B; production `g1_fetch_v1.sha` helper | 0.802 s hashing (1.346 s process-tree wall) | 1,465 MB/s hashing | 0.461 | 0.033 GiB | `hashlib` native update calls; no custom Python hashing loop beyond 8 MiB reads. |

G1's kernel replay is a hotspot drilldown, not a substitute for the raw Parquet stage measurement. The G2 pass-A cProfile sums across workers exceed wall time because the workers overlap. The production G2 counter reported 314 exact duplicates, 544 near-duplicate candidates retained only if Jaccard was at least 0.70, 364 candidates unflagged by that threshold, and 379,959 kept docs. The historical 41.8M-doc run took 18,700 s, of which pass A was 7,683 s and the combined LSH/verify step was 10,593 s; that larger run is materially less favorable to LSH/verify than this capped 1% profile.

On the same Mac Pro and four workers, the complete parity harness took 2,202.696 s, with process-tree CPU share 0.824 and peak RSS 0.955 GiB. Python pass A took 1,626.030 s; Rust pass A took 531.436 s (3.06×). Downstream LSH, verification, and writing took 23.136 s in Python and 19.411 s through the Rust adapter (1.19×). Including both pass-A measurements, total sample processing was 1,649.166 s Python vs 550.847 s Rust (2.99×). Python's and Rust's final JSONL, `dropped.tsv`, `pairs_sample.json`, and dedup count fields matched byte-for-byte or numerically as required. The combined LSH/verify timer was rounded to whole seconds (6 s Python, 3 s Rust); treat that 2× result as coarse. The Rust helper processed 958 request/response pairs, but its 18.973 s spawn-to-close duration includes idle time before requests, so it is not an isolated kernel time.

## Rust changes and parity

The pinned workspace is in [`experiments/t64_quality/rust/`](../../experiments/t64_quality/rust/). It keeps Python as the oracle and writes only optional scratch/output paths.

| Kernel | Result |
| --- | --- |
| G1 policy features | The Rust feature worker plus unchanged Python rules produced byte-identical JSONL and matching counts on the 3,763-row Parquet slice. End-to-end wall: 5.456 s Python vs 4.801 s Rust worker (1.137×) at two screen workers. |
| G2 pass A and full pilot | Rust computes 112-permutation, 14-band signatures, normalized-text XXH64, and byte offsets. On the matched 21-file pilot (380,817 docs), arrays and all final output files matched the Python oracle; counts were 314 exact drops, 544 near drops, and 379,959 kept. Four-worker pass A was 1,626.030 s Python vs 531.436 s Rust (3.06×); complete processing including downstream stages was 1,649.166 s vs 550.847 s (2.99×). The downstream-only stage was 23.136 s vs 19.411 s (1.19×). |
| G2 exact-Jaccard | The Rust shingle counter processed 958 request/response pairs; the verified near-dedup count, histogram, and final outputs matched the Python oracle. Combined LSH/verify time was 6 s Python vs 3 s Rust (2×, rounded to whole seconds). The helper's 18.973 s spawn-to-close measurement includes pre-request idle time; an earlier 363-candidate microcheck took 6.87 s and did not establish a speed-up. |
| Root tokenization | No replacement: `encode_batch` already runs in Rust through the supported tokenizers binding. |
| Locked-eval scan | The Rust scan yielded byte-identical `locked_eval_hits.json` and `build_manifest.json` on the 495,271,298-token root. At one thread, Python took 50.804 s and Rust wrapper 6.708 s: 7.573×. Both report 4 hit docs, 5 exact occurrences, and 0 cross-document matches. |
| Fetch/hash | No Rust port: the SHA helper is native and measured at 1.465 GB/s; download/network time was not included. |

The Mac Rust build used rustc 1.99.1 (58cf8f9c3 2026-10-13), pinned `Cargo.lock`, and `cargo-xwin` 0.23.1 for `x86_64-pc-windows-msvc`. The Windows executable was copied to `F:\Tensor64\g2\tools\t64_pipeline_rust_v1.exe`; binaries and Cargo targets are not committed. `cargo-xwin` canonicalizes its cache path and rejected spaces in the required visible runtime path, so the temporary build used a short symlink alias to the same runtime-temp directory. The source tree contains no cargo-xwin patch.

The WRX80 parity attempt could not import the installed Python 3.12 `xxhash` module and exited before creating outputs; no system software was installed. The full parity run therefore used the matching Mac `final` files for the first 11 inputs and `screened` files for the remaining 10. Each selected file's full byte size matched its F: pilot counterpart; the 21-file set totals 27,431,251,306 B. The Mac run used the existing Anaconda Python and native Rust binary under `nice -n 10`, `taskpolicy -a -c utility`, and the 8 GiB process-tree cap.

## 150B-token projections

These are linear, compute-bound extrapolations, not service-level predictions. The token/doc rate uses the root sample's 1,303.486 tokens per retained document. G1 includes its sample keep rate (3,513 / 3,763); G2 includes its keep rate (379,959 / 380,817). Worker projections multiply measured throughput by `target threads / measured CPU share`; they assume no storage, memory, candidate-density, or scheduling bottleneck.

| Stage | Projection at 20 threads | Projection at 26 threads | Basis/limit |
| --- | ---: | ---: | --- |
| G1 normalize/screen | 4.46 h | 3.43 h | One 3,763-row Cosmopedia prefix; source-mix and Parquet row-group effects can move this substantially. |
| G2 dedup | 4.81 h | 3.70 h | The cProfile-instrumented 1% run; likely conservative because cProfile adds overhead. The 41.8M-doc run is a separate full-scale calibration point. |
| Root build/tokenization | 2.86 h | 2.20 h | 495.3M-token root build at 2.356 effective CPU cores. |
| Locked-eval scan | 0.209 h (12.6 min) | 0.161 h (9.7 min) | Python baseline at 0.979 effective cores; the Rust pilot is 7.57× faster at one thread. |
| Fetch/hash | 0.078 h (4.7 min) | 0.078 h (4.7 min) | Assumes 2.732 compressed raw bytes/token from the sampled Cosmopedia row groups (about 410 GB total) and one serial SHA stream at 1.465 GB/s; download time excluded, and the current helper does not parallelize hashing across these thread counts. |

The 150B-token projections are independent stage durations; they do not imply end-to-end elapsed time or include source download, retry, dedup candidate growth beyond the sample, validation, or training.

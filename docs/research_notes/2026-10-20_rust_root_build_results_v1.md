# Rust root-build and data-pipeline results

Run dates: 2026-10-20–21 PDT. The Rust `build-root` implementation passed byte-for-byte comparison against the Python oracle on the 2M-document G1 slice at 4, 8, and 16 threads. The 16-thread sample ran with a live batch cap of 24 (cap minus four = 20). The locked-eval scanner also matched the Python result on that root. G2 dedup parity passed on the bounded 21-file pilot, including through the compiled CLI entrypoint. The CLI dispatches to a hybrid driver: Rust computes signatures and candidate Jaccards while Python still performs exact dedup, LSH grouping, orchestration, and output writing. A complete native Rust dedup implementation and Windows binaries were not produced in this run.

## Parity

| Stage | Input | Threads | Result |
|---|---:|---:|---|
| Root build, synthetic | 9,000 documents | 4 | All 9 output files byte-identical |
| G2 dedup pilot | 323,913 documents; 21 files; 20,000 rows/file cap | 4 | Signature/exact-hash/offset arrays, final JSONL, dropped outputs, and dedup count fields matched |
| G2 dedup pilot | Same pilot | 8 | Same parity result |
| G2 dedup pilot | Same pilot | 16 | Same parity result; 323,913 documents and count fields matched |
| Compiled `dedup` entrypoint | Same pilot; saved Rust pass-A arrays | 4 | 23 non-timing output files matched the prior Rust-assisted run; count fields equal |
| Root build, G1 slice | 2,000,000 documents; 2,592,901,446 tokens; 25 ordered files | 4 | All 9 output files byte-identical; zero SHA differences |
| Root build, G1 slice | Same slice | 8 | All 9 output files byte-identical; zero SHA differences |
| Root build, G1 slice | Same slice | 16 | All 9 output files byte-identical; zero SHA differences |
| Locked eval | Same 2M root; 48 prompts / 288 encoded variants | 8 | Hits file and build manifest byte-identical; 19 documents and 20 occurrences flagged; no cross-document hits |
| Locked eval | Same root and prompts | 4, 16 | Hits file and build manifest byte-identical at both thread counts |

The G2 pilot retained 323,631 documents, dropping 48 exact duplicates and 234 verified MinHash duplicates. The 50-pair sample had no below-threshold pair. This pilot is a bounded prefix of the source files, not a full-corpus dedup run.

Evidence is under `/Volumes/NVM/Tensor64-Private/working/t64-corpus/rust_parity_20261021/`: G2 reports `g2_pilot_{4_retry_unicode_all,8_retry_unicode_all,16_thread}/parity_report.json`, root reports `root_2m_{4,8,16_slice16}/parity_report.json`, and locked-eval reports `locked_2m_{4,8,16}_final/locked_eval_parity_report.json`. The 4-thread root report timing fields are null because the first harness run completed both builds and hashes, then hit a report-path error before writing its timing record. Stage durations below were reconstructed to the nearest second from the Python/Rust root directory birth times and manifest modification times; its independent process monitor recorded combined wall time and peak RSS. The valid 16-thread root run has exact harness timings and a process-tree record. Earlier wrong-input root attempts are preserved and excluded from measurements.

## Timings

### G2 dedup pilot

| Threads | Python pass A | Rust pass A | Pass A speedup | Python downstream | Rust downstream | Total pipeline speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 76.795 s | 42.439 s | 1.81× | 16.740 s | 25.977 s | 1.37× |
| 8 | 41.934 s | 28.642 s | 1.46× | 14.067 s | 26.212 s | 1.02× |
| 16 | 31.790 s | 16.406 s | 1.94× | 14.643 s | 17.925 s | 1.35× |

The downstream stages were slower in the Rust-assisted path because they still run in Python and pay for the Rust verify-batch bridge. At eight threads the pass-A gain almost disappears in the total pipeline: 56.001 s for Python versus 54.855 s for the Rust-assisted path. At 16 threads the bounded pilot finished in 46.433 s for Python and 34.331 s for the Rust-assisted path; the sample still does not represent full-corpus dedup or a native Rust orchestrator. The 16-thread pass-A time is faster here, while root-build scaling regressed at 16 threads on this host.

### Locked-eval scan on the 2M root

| Rust threads | Python baseline | Rust wrapper | Rust scan | Wrapper speedup | Peak process-tree RSS |
|---:|---:|---:|---:|---:|---:|
| 4 | 352.703 s | 45.616 s | 24.266 s | 7.73× | 184.8 MB |
| 8 | 352.703 s | 40.022 s | 21.310 s | 8.81× | 191.0 MB |
| 16 | 352.703 s | 43.107 s | 19.917 s | 8.18× | 184.7 MB |

The Python baseline is one saved single-thread run reused across these comparisons; Rust wrapper timings include prompt encoding, scan setup, manifest updates, and hashing. Scanner thread count changes only the Rust scan. Results were byte-identical at each setting.

### Root build on the 2M-document slice

| Threads | Python build | Rust build | Speedup | Python tokens/s | Rust tokens/s | Peak process-tree RSS |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | ~1,334 s | ~862 s | 1.55× | 1.94M | 3.01M | 4.20 GB |
| 8 | 1,453.547 s | 908.150 s | 1.60× | 1.78M | 2.86M | 4.17 GB |
| 16 | 3,247.258 s | 2,357.013 s | 1.38× | 0.80M | 1.10M | 3.34 GB |

The 8-thread sample was slower than the 4-thread sample for both implementations, despite using more CPU. The valid 16-thread run was slower still: Python took 2.43× the 4-thread time and Rust took 2.73×. This is an observed Mac-host regression at 16 threads, not a thread-scaling guarantee; the next optimization should profile the high-thread path rather than assume more workers help. Sampled process CPU use ranged roughly 6–16 cores; peak process-tree RSS stayed well under the task’s 16 GB limit. The Rust build did not use the GPU. The root’s `general.bin` is 5,185,802,892 bytes; effective output rates were about 3.7 MiB/s for Python and 5.7 MiB/s for Rust at 4 threads, 3.4 / 5.4 MiB/s at 8 threads, and 1.5 / 2.1 MiB/s at 16 threads. These are end-to-end output rates, not a standalone disk benchmark; the build remained CPU-intensive, so the rates alone do not identify a disk bottleneck.

Linear projection from the measured token rates for a 150B-token build:

| Threads | Python projection | Rust projection |
|---:|---:|---:|
| 4 | 21.44 hours | 13.85 hours |
| 8 | 23.36 hours | 14.59 hours |
| 16 | 52.18 hours | 37.88 hours |

These projections extrapolate this 2.59B-token prefix uniformly to 150B tokens. The 16-thread row is particularly sensitive to the poor scaling observed in this Mac-host run. Source mix, token length, host contention, and I/O can change all projections substantially.

### Locked eval

On the 2M root, the Python wrapper took 352.703 s. The Rust wrapper took 40.022 s end to end (8.81×), including Python tokenizer/prompt setup and Python root finalization; its Rust scanner reported 21.31 s at 8 threads. Peak Rust-wrapper process-tree RSS was 191 MB. This parity result covers exact token-subsequence scanning only and does not establish semantic or paraphrase disjointness.

## Implementation limits and blockers

- `build-root` is implemented in Rust with the Hugging Face `tokenizers` crate, deterministic ordered output, and bounded working memory. The full 2M parity evidence includes the root manifest, token binary, span arrays, metadata, doc metadata, and groups file.
- The compiled CLI has `dedup` and `locked-eval` entrypoints. They dispatch to existing Python adapters, which call the Rust kernels. G2 is still a hybrid: Python performs exact-hash dedup, LSH grouping, survivor selection, pair sampling, output serialization, and orchestration; Rust computes pass-A signatures and parallel exact-Jaccard batches. A fully native Rust dedup implementation remains incomplete. The dispatchers need a Python environment with the pipeline dependencies; set `T64_PYTHON` when `python3` does not select that environment. Do not treat the pilot timings as a production full-Rust dedup result.
- Locked eval uses the Rust `scan-locked` command for token scanning. The Python adapter still encodes prompts, writes span/needle scratch, updates holdout flags, and finalizes the manifest. Rust processes token chunks sequentially and parallelizes candidate checks within each chunk; the requested parallel-across-chunks schedule remains unimplemented.
- The valid 16-thread root and G2 runs were started with cap 24 (cap minus four = 20); their 10-second supervisors would stop their task process groups if cap-minus-four fell below 16. Cap remained 24 through completion. The locked-eval 16-thread run was also launched at cap 24. Earlier stopped and wrong-input root attempts remain preserved and are excluded from measurements.
- No Windows executable was built. The Mac has no `rustup`, Windows target standard library, `cargo-xwin`, `cargo-zigbuild`, `zig`, `clang-cl`, or `lld-link` available on PATH. No WRX80 or system package changes were made. The isolated toolchain setup awaits the owner selector because repository policy requires host-owner authorization; a peer message is not owner approval. If authorized, use only `/Volumes/NVM/AI Agent Runtime/toolchains/rust-win-cross/`, pin versions and checksums, and record the exact build in the ignored `experiments/t64_quality/rust/dist/windows_build.md`.
- The first G2 parity attempt found a Unicode-version mismatch at U+1411B. Rust’s newer character tables classified it as numeric while Python 3.11’s Unicode 14 `re\w` did not. The Rust pass now uses a pinned Unicode 14 word-range table; the 21-file reruns passed.

The parity harnesses are [test_build_root_real_parity_v1.py](../../experiments/t64_quality/rust/test_build_root_real_parity_v1.py) and [test_g2_locked_eval_rust_parity_v1.py](../../experiments/t64_quality/rust/test_g2_locked_eval_rust_parity_v1.py). The implementation uses the official [Hugging Face Tokenizers library](https://huggingface.co/docs/tokenizers); the proposed Windows cross-build route uses the official [cargo-xwin project](https://github.com/rust-cross/cargo-xwin), but it was not installed or exercised here. The target host also needs the repository's Python adapter scripts and their dependencies alongside the executable.

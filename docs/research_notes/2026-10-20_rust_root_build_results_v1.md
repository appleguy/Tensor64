# Rust root-build and data-pipeline results

Run dates: 2026-10-20–21 PDT. The Rust `build-root` implementation passed byte-for-byte comparison against the Python oracle on the 2M-document G1 slice at 4, 8, and 16 threads. The 16-thread sample ran with a live batch cap of 24 (cap minus four = 20). The locked-eval scanner also matched the Python result on that root. G2 dedup parity passed on the bounded 21-file pilot, including through the compiled CLI entrypoint. The CLI dispatches to a hybrid driver: Rust computes signatures and candidate Jaccards while Python still performs exact dedup, LSH grouping, orchestration, and output writing. A complete native Rust dedup implementation and Windows binaries were not produced in this run.

This report preserves measurements from the initial task run. The continuation update below adds current-source results and supersedes the initial Windows/toolchain status without replacing the earlier timing provenance.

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

On the 2M root at the initial checkpoint, the Python wrapper took 352.703 s. The Rust wrapper took 40.022 s end to end (8.81×), including Python tokenizer/prompt setup and Python root finalization; its Rust scanner reported 21.31 s at 8 threads. Peak Rust-wrapper process-tree RSS was 191 MB. This parity result covers exact token-subsequence scanning only and does not establish semantic or paraphrase disjointness.

## Implementation limits and blockers

- `build-root` is implemented in Rust with the Hugging Face `tokenizers` crate, deterministic ordered output, and bounded working memory. The full 2M parity evidence includes the root manifest, token binary, span arrays, metadata, doc metadata, and groups file.
- The compiled CLI has `dedup` and `locked-eval` entrypoints. They dispatch to existing Python adapters, which call the Rust kernels. G2 is still a hybrid: Python performs exact-hash dedup, LSH grouping, survivor selection, pair sampling, output serialization, and orchestration; Rust computes pass-A signatures and parallel exact-Jaccard batches. A fully native Rust dedup implementation remains incomplete. The dispatchers need a Python environment with the pipeline dependencies; set `T64_PYTHON` when `python3` does not select that environment. Do not treat the pilot timings as a production full-Rust dedup result.
- Locked eval uses the Rust `scan-locked` command for token scanning. The Python adapter still encodes prompts and prepares input arrays; Rust finalizes the root. The initial Rust scanner processed chunks sequentially and parallelized candidates within each chunk. The latest working source now schedules independent chunks in parallel with deterministic result aggregation and needle-length boundary overlap; its new tests and full-root parity/timing are still pending.
- The valid 16-thread root and G2 runs were started with cap 24 (cap minus four = 20); their 10-second supervisors would stop their task process groups if cap-minus-four fell below 16. Cap remained 24 through completion. The locked-eval 16-thread run was also launched at cap 24. Earlier stopped and wrong-input root attempts remain preserved and are excluded from measurements.
- At the initial checkpoint no Windows executable had been built and toolchain setup awaited authorization. The authorized continuation cross-built the GNU target on the Mac using the NVM-only Rust/Zig toolchain; the selected PE and import limitations are recorded below and in `experiments/t64_quality/rust/windows_build.md` plus ignored `dist/windows_build.md`. No WRX80 action or system package installation occurred.
- The first G2 parity attempt found a Unicode-version mismatch at U+1411B. Rust’s newer character tables classified it as numeric while Python 3.11’s Unicode 14 `re\w` did not. The Rust pass now uses a pinned Unicode 14 word-range table; the 21-file reruns passed.

The parity harnesses are [test_build_root_real_parity_v1.py](../../experiments/t64_quality/rust/test_build_root_real_parity_v1.py) and [test_g2_locked_eval_rust_parity_v1.py](../../experiments/t64_quality/rust/test_g2_locked_eval_rust_parity_v1.py). The implementation uses the official [Hugging Face Tokenizers library](https://huggingface.co/docs/tokenizers). The authorized continuation used the official Zig release with pinned C/C++ linker wrappers rather than cargo-xwin. The target host also needs the repository's Python adapter scripts and their dependencies alongside the executable.

## Continuation update — 2026-10-21

The prior source changes and speed-round report are committed in `48a4a11` and `66ca982`. This section records the latest full-size parity evidence from that source and distinguishes it from the earlier 4/8/16-thread measurements above.

### Current-source parity and timings

| Stage | Input | Threads | Result | Python / Rust time | Peak process-tree RSS |
|---|---|---:|---|---:|---:|
| Root build | 2,000,000 docs; 2,592,901,446 tokens; 25 files | 2 | All 9 output hashes identical | 2,305.831 / 1,691.879 s (1.363x) | 2.419 GiB |
| G2 dedup pilot | 323,913 docs; 21 files; 20,000-row cap | 2 | Pass-A arrays, final JSONL/dropped pairs, and count fields identical | 207.690 / 96.326 s (2.156x) | 1.50 GiB |
| Locked eval, before chunk-parallel edit | Same 2M root; 48 prompts / 288 variants | 2 | Hits sidecar and manifest identical; 19 docs, 20 occurrences, 0 cross-doc hits | 525.041 / 81.207 s (6.465x) | 0.75 GiB |

The latest root source reuses input line buffers and passes borrowed text to the tokenizer. Its measured phases were input read 66.599 s, parse 7.798 s, tokenize 1,443.328 s, prepare 117.243 s, ordered mapping/concatenation 2.078 s, buffered writes/flush 24.003 s, NPY finalization 1.286 s, and manifest hashing/rewrite 29.087 s. SHA and docmeta worker CPU sums were 181.222 s and 4.413 s and overlap wall phases. The 2-thread run stayed below the original 8 GB memory bound.

Using this latest root run as a linear estimate, a 150B-token build would take about 37.05 hours for Python and 27.19 hours for Rust at two threads. This is a slice-based projection, not a full-size run. The earlier 4/8/16-thread projections in this report are from earlier source and host conditions.

The full-size root and the G2 pilot on the latest committed source were rerun at two threads. The earlier 4/8/16-thread parity and speed table remains valid for the source used in those runs, but fresh 4/8/16 validation after the line-buffer and bounded G2 pass-A changes has not been completed. The fresh G2 pilot is below 3x overall; the earlier eight-thread total was 1.02x, so the speed-round target of at least 3x at eight threads is not established. Locked-eval now performs Rust-side root finalization; its Python adapter still encodes prompts and prepares input arrays. The uncommitted chunk-parallel scanner edit changes the earlier within-chunk parallel schedule to parallel work across independent token chunks. Its new unit tests, byte-parity run, and performance measurement remain pending.

### Windows GNU fallback

The selected Mac-built executable is `experiments/t64_quality/rust/dist/t64-pipeline-rust-v1-x86_64-pc-windows-gnu.exe`, SHA-256 `2be3eb2c9a88141db89b9d2b516b8221f562be7c3e8d24d1f407e5c5577a73bb`. Rust 1.99.1, rustup 1.29.1, Zig 0.17.0, the GNU rust-std component, linker wrappers, and `Cargo.lock` are pinned in the build records. The PE imports Windows system and UCRT API-set DLLs and has no MinGW runtime DLL dependency; it is not a zero-import executable. It was not run on Windows or WRX80.

### Remaining host-dependent validation

Fresh 4/8/16-thread runs on the latest source are pending. At the last host check, G3 screening declared 8+12 workers and G4a declared 4 against a 24-worker cap with two reserved; no spare worker capacity remained. Existing jobs were left untouched. A further uncommitted edit parallelizes locked-eval across chunks and adds boundary tests; formatting passes, but unit tests, full-root parity/timing, and a GNU PE rebuild remain pending. The current Windows PE matches commit `48a4a11`, not that working-tree edit. Resume validation when natural headroom is available, keeping the recorded pre-round results clearly labeled until then.

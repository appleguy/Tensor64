# Rust pipeline Windows fallback and speed-round results

Measured on the Mac Pro on 2026-10-21. Python remains the byte-for-byte oracle. The Windows GNU executable is a cross-built fallback; no Windows or WRX80 execution was performed. Fresh 4/8-thread parity is still pending until the active Mac batch jobs release enough worker slots.

## Root build phase profile

The 2M-document sample contains 2,592,901,446 tokens across 25 input files. The earlier profile is from the current parallel SHA/JSON worker implementation before line-buffer reuse and borrowed tokenizer inputs. Worker CPU sums overlap wall phases and must not be added to end-to-end time. These separate runs took place while other Mac screening jobs were active, so phase wall-time deltas also reflect shared I/O and CPU scheduling.

| Phase | Earlier profile, 2 threads | Latest source, 2 threads |
| --- | ---: | ---: |
| Input read | Not separately timed | 66.599 s wall |
| JSON parse | 8.669 s wall | 7.798 s wall |
| Tokenize batch | 1,534.871 s wall | 1,443.328 s wall |
| Prepare batch | 120.186 s wall | 117.243 s wall |
| Canonical SHA-256 | 186.768 s worker CPU sum | 181.222 s worker CPU sum |
| Docmeta JSON formatting | 4.290 s worker CPU sum | 4.413 s worker CPU sum |
| Ordered mapping + concatenation | 2.065 s wall | 2.078 s wall |
| Buffered writes + flush | 62.188 s wall | 24.003 s wall |
| NPY finalization | 0.772 s wall | 1.286 s wall |
| Manifest hashing + rewrite | 33.730 s wall | 29.087 s wall |
| End-to-end Python / Rust | 2,641.402 / 1,989.453 s (1.328x) | 2,305.831 / 1,691.879 s (1.363x) |

Canonical-text SHA-256 and Python-compatible docmeta JSON are computed by the parallel batch workers; only ordering, mapping, and concatenation remain serial. The measured serial mapping/concatenation phase was 2.078 s on the latest run. That run passed byte parity for all nine output files (2,000,000 docs, 2,592,901,446 tokens). Process-tree wall was 4,022.397 s, sampled CPU share 1.67, peak RSS 2.419 GiB; the 16 GiB cap was not hit. Rust's phase timer measured total root wall 1,691.773 s. The latest profile also measures batched input reading after the reusable-line-buffer and borrowed-text changes.

## G2 dedup pilot

The 21-file pilot used `--limit-rows 20000` (323,913 total rows after including short persona files). Each run matched the Python oracle for pass-A arrays, final JSONL, dropped pairs, and dedup counts.

| Run | Python total | Rust total | Speedup | Change |
| --- | ---: | ---: | ---: | --- |
| Earlier sequential Rust pass-A driver, 2 threads | 241.388 s | 151.498 s | 1.593x | One native process per file, serial invocation |
| Bounded parallel pass-A driver, 2 threads | 207.690 s | 96.326 s | 2.156x | Two files concurrently; one Rayon thread per child |

On the bounded run, pass A was 182.170 s Python vs 73.562 s Rust (2.476x); downstream was 25.519 s vs 22.764 s (1.121x). Process-tree peak RSS was 1.50 GiB and the two-thread cap was respected. Exact-Jaccard candidate verification and pass-C writes use bounded parallel workers. These pilot runs remain below the requested 3x target.

## Native finalization and parity

Rust now performs root NPY/manifest finalization and locked-eval sidecar/manifest finalization without Python finalization code. On the 2,592,901,446-token root, locked-eval Python/Rust took 525.041/81.207 s (6.465x); hit sidecar and manifest bytes matched, with 19 train documents, 20 exact occurrences, and 0 cross-document matches. Process-tree peak RSS was 0.75 GiB.

The latest full-root 2-thread run produced identical hashes for all nine output files. Fresh current-source root and G2 parity at 4 and 8 threads are not complete: at the 05:45 PDT checkpoint, two G3 screen drivers declared 8+12 workers and a G4a screen job declared 4, against a 24-core cap with two reserved. A mobile selector asked whether to interrupt the G3 jobs or preserve them; no answer had arrived by that checkpoint, so no job was disturbed. Historical pre-round 8-thread measurements were 1.601x for root and 1.021x for G2, so the requested >=3x target at 8 threads is not established.

| Workload | Threads | Historical result | Provenance |
| --- | ---: | --- | --- |
| 2M root | 4 | All nine outputs byte-identical; comparable timings unavailable | Earlier roots were reused by the parity harness |
| 2M root | 8 | Byte-identical; Python 1,453.547 s / Rust 908.150 s (1.601x) | Pre-round source |
| G2 21-file pilot | 4 | Arrays and final JSONL/drop pairs byte-identical; 93.535 / 68.416 s (1.367x) | Pre-round serial pass-A driver |
| G2 21-file pilot | 8 | Arrays and final JSONL/drop pairs byte-identical; 56.001 / 54.855 s (1.021x) | Pre-round serial pass-A driver |

These historical checks do not substitute for the requested fresh 4/8 runs on this round's source.

## 100B-token projection

Using the latest 2-thread full-root run as a linear, compute-bound estimate: 2,592,901,446 tokens in 1,691.879 s Rust and 2,305.831 s Python. Scaled to 100,000,000,000 tokens, this is approximately **18.1 h Rust** and **24.7 h Python**. This is a projection from one slice, not a measured full-scale runtime; it excludes source preparation and assumes unchanged tokenizer mix, storage rate, scheduling, and memory behavior. Current-source 4/8 projections are pending.

## Windows GNU fallback

The Mac-built x86_64-pc-windows-gnu PE is at `experiments/t64_quality/rust/dist/t64-pipeline-rust-v1-x86_64-pc-windows-gnu.exe` (ignored by Git), SHA-256 `2be3eb2c9a88141db89b9d2b516b8221f562be7c3e8d24d1f407e5c5577a73bb`. `file` confirms PE32+ x86-64; `objdump -p` shows Windows system and API-set imports (including API-set UCRT names) and no MinGW runtime DLLs. It is a fallback PE, not a no-import fully self-contained binary. The reproducible toolchain versions, input hashes, Cargo.lock hash, and command are in [`experiments/t64_quality/rust/windows_build.md`](../../experiments/t64_quality/rust/windows_build.md). The PE was not executed because there is no Windows runtime on the Mac and the owner canceled WRX80 execution.

## Evidence

- Root parity/profile: `/Volumes/NVM/Tensor64-Private/working/t64-corpus/rust_parity_20261021/root_2m_2_reused_input_20261021/parity_report.json`; process-tree report is `/Volumes/NVM/AI Agent Runtime/tmp/t64-data-task-20261021-013209-1f1e/root_2m_2_reused_input_process.json`.
- G2 bounded-parallel pilot: `/Volumes/NVM/Tensor64-Private/working/t64-corpus/rust_parity_20261021/g2_pilot_2_parallel_pass_a_20261021/parity_report.json`.
- Locked-eval parity: `/Volumes/NVM/Tensor64-Private/working/t64-corpus/rust_parity_20261021/root_2m_2_after_round_20261021/locked_eval_scratch_retry/locked_eval_parity_report.json`.
- Process-tree reports, source hashes, and append-only run notes: `/Volumes/NVM/AI Agent Runtime/state/zd/20261021-013209-1f1e/log.md`.

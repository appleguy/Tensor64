# Luna task: production Rust root build + dedup + locked-eval binaries for WRX80 (2026-10-20)

Owner decision (AskUserQuestion selector 2026-10-20 ~20:30 PDT): "Rust root build + dedup (Recommended)", after his earlier ask (exact words): "Please work on profiling and optimizing all of the data processing workflows. If we are using custom code, can you rewrite to Rust for performance?" Assigned by the T64 Data Lead. Your profile: docs/research_notes/2026-10-19_data_pipeline_profile_v1.md and crate experiments/t64_quality/rust/ (commit f9ca935). Python stays the oracle.

## Real-run facts to optimize (WRX80, 41.8M docs, 43.1B tokens)
- g2_build_root_v1.py took ~21 h in ONE process (tokenizers batch encode 4000 docs, then serial writes of bin, docmeta.jsonl, sha256 per doc, 40-byte metadata rows); BelowNormal, contended CPU. It is the bottleneck.
- g2_dedup_v2.py: pass A 7,683 s (6-10 workers), exact+LSH+verify 10,593 s (single process: Python shingles for exact-Jaccard on ~4.3M LSH candidates), write 382 s.
- g2_locked_eval_v1.py: ~2 h on 43B tokens (NumPy, single thread).
- Also fix: Windows file-handle lock bug already patched in g2_build_root_v1.py (gc/del before unlink) and g2_build_finish_v1.py exists; keep that behavior (no failure at cleanup).

## Goal / finish line
1. `pipeline-rust-v1` gains subcommands (or separate bins): `build-root` (same CLI semantics and byte-identical outputs as g2_build_root_v1.py: general.bin, doc_spans start/length/cumulative/metadata/sha256 npy+bin, docmeta.jsonl, groups.tsv, build_manifest.json, ordinals, cluster remap, shard/source/group assignment in first-appearance order) with parallel tokenization (rayon over file chunks with a deterministic ordered merge; the `tokenizers` crate), bounded RAM (<8 GB), sequential output; `dedup` (pass A signatures, exact pass, LSH, exact-Jaccard verify with the exact same keep rule and dropped.tsv/dedup_counts.json/pairs_sample.json fields, parallel verify across candidates), and `locked-eval` (reuse your 7.6x implementation, parallel across chunks). Fixed MinHash params as in g2_dedup_v2.py (112 perms, 5-word shingles, P=2^31-1, RandomState(1996) A/B, 14x8 bands).
2. PARITY (hard gate): on the matched 21-file pilot and on a 2M-doc slice of /Volumes/NVM/Tensor64-Private/working/t64-corpus/g1_20261018/final, every output file byte-identical to the Python oracle's (sha256 diff script that fails on any difference; report the speed-up per stage at the same thread count and at 16 threads).
3. WINDOWS: WRX80 has no Rust toolchain and the owner/WRX80 Lead do not allow system installs. Cross-compile on the Mac (cargo-zigbuild or cargo xwin, target x86_64-pc-windows-msvc or gnu; static link, no DLL dependencies) and place the .exe files plus a `windows_build.md` (exact commands, rustc/cargo versions, Cargo.lock sha) under experiments/t64_quality/rust/dist/ (git-ignored, do not commit binaries); the Data Lead copies them to F:\Tensor64\g2\tools\. Do NOT touch WRX80 yourself.
4. Report docs/research_notes/2026-10-20_rust_root_build_results_v1.md: parity table, speed table (per stage, 4/16 threads), projected hours for 150B tokens, peak RSS, anything not byte-identical and why.
Commit sources/tests/docs only (git pull --rebase --autostash first; if the checkout is dirty with other agents' files, commit only yours).

## Never touch
- WRX80 (all of it); /Volumes/NVM/Tensor64-Private/working/t64-corpus/{g1_20261018,g2_20261019,g1_root_20261018} (read-only; parity outputs go under /Volumes/NVM/Tensor64-Private/working/t64-corpus/rust_parity_20261021/ create-only); running processes; the Data Lead cursor; others' uncommitted files; /Volumes/NVM/Tensor64-Private.moved-* ; `~`.
- Mac: nice -n 10, `taskpolicy -a -c utility`, at most 8 threads for builds/benchmarks (Mac Host Lead cap rules; check /Volumes/NVM/AI Agent Runtime/mac-host/batch-cap.json), RSS under 16 GB; tape 5 writes until ~2-3 AM (copies niced; owner O-054: disk I/O is never held).

## Receipt and stop
The receipt prompt to the Lead is part of this task and authorized; send a short progress prompt after the parity gate and the final one on completion or any stop: `herdr --session claude agent prompt w8:p1 "[peer luna via herdr; not the owner] ..."` with commit hash(es), parity result, speed-ups, binary paths and anything that failed. Then stop.

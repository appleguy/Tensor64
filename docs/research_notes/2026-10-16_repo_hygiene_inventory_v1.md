> **Coordinator correction 2026-10-16:** `gh repo view` reports appleguy/Tensor64 is **PRIVATE**, not public. The "private artifact on public repo" findings below are therefore repo-size/hygiene issues, not leaks. Pruning and untracking need the owner OK.

# Repo hygiene inventory v1 (read-only)

- Collected 2026-10-16T17:36Z on `main`, HEAD `04fba2a` (`git rev-parse --short HEAD`), `origin/main` = `04fba2a`.
- Remote: `https://github.com/appleguy/Tensor64.git` (public). 2342 tracked files (`git ls-files | wc -l`).
- Nothing was modified, staged, moved or committed except this file. Cursor (`2026-10-13_principal_architect_cursor.md`) and `ULTRA_DECISION_LEDGER.md` are canonical and untouched.
- Citation tags: [S] status, [L] large files, [R] research_notes, [B] branches/stashes/worktrees, [I] ignore/history checks. Raw outputs are in the Evidence section.

## 1. Summary table

Owner guess is from file content, mtime and the commit log. `git log -3 -- <path>` returned nothing for every untracked path (they are untracked). Owner attribution is therefore content-based only.

| path | owner guess | evidence | proposed action |
|---|---|---|---|
| `docs/research_notes/2026-10-14_real_trained_G3_physical_SRAM_strict_v1.json` | SOL (G3 physical verifier, trained-G3 N64 capture) | [S] untracked; mtime Oct 13 21:47; content keys `RSPQ_flush_verified`, `PI_rate_14MBps_verified`; sibling `2026-10-14_trained_G3_PI_PWD5_physical_strict_v1.json` is tracked. Named never-touch. | keep (do not touch; commit-by-owner) |
| `experiments/t64_quality/test_verify_trained_G3_physical_sram_v1.py` | SOL (same verifier) | [S] untracked; mtime Oct 13 21:49; docstring "Requires private capture on Mac Pro; skips on other hosts"; reads `/Volumes/NVM/Tensor64-Private/...`. Named never-touch. | keep (commit-by-owner). Only the private path string is referenced; no weights inline. |
| `training_material/sources/nintendo_power/` (3 files: catalog.py, discover.py, select.py; 12 KB) | Retro-corpus lane (unknown agent; written Oct 11 09:54-10:02) | [S] untracked dir; scripts read and write `/Volumes/NVM/Tensor64-Private/working/t64-corpus/nintendo_power/`; `git ls-files \| grep -ci nintendo_power` = 0. SOL5 note line 19 says this material was "preserved". Named never-touch. | keep (commit-by-owner). The scripts only fetch from archive.org into the private store. |
| `scan_results.json` (72 KB, repo root) | Lane M (pretraining data contamination or marker scan) | [S] untracked; mtime Oct 14 04:07; keys `seed 20261014`, `window_tokens 256`, `n_tokens 49999872`, `marker_window_counts`, `per_source` ("train_general\|cosmopedia0", "fineweb_dedup0", "dclm_edu0", "wikipedia_en0", "finemath0"). No script in the tree references the filename (`grep -rIn scan_results` found only the SOL5 note, which says it was preserved as unrelated). Producer script not identified. | move-to-docs/research_notes or gitignore (owner OK). Do not commit at root. |
| `experiments/t64_quality/ifeval_lite_v1.py` | Lane M (published-SLM eval) | [S] untracked; mtime Oct 16 10:35:23; docstring "IFEval-lite-120 ... official IFEval input set (Apache-2.0)"; tracked sibling note `2026-10-15_published_slm_ifeval_paired120_v1.md`. | commit-by-owner |
| `experiments/t64_quality/ifeval_en_lite_120_v1.jsonl` (64 KB) | Lane M (same) | [S] untracked; mtime Oct 16 10:35:29; rows `{"id":"IFL-16", ...}` selected from public IFEval prompts. | commit-by-owner (public Apache-2.0 derived prompts, no private data) |
| `experiments/t64_quality/test_ifeval_lite_v1.py` | Lane M | [S] untracked; mtime Oct 16 10:35:44; imports `ifeval_lite_v1`. | commit-by-owner |
| `experiments/t64_quality/test_engram_v2_parity.py` | Engram/Gemini-agy | [S] untracked; mtime Oct 16 10:35:53; docstring "Engram v2 hardware/simulator bit-exact logit-CRC parity", mentions `t64_kv_store` and `sim_e2e_v1.py`; matches tracked note `2026-10-16_agy_engram_parity_handoff_v1.md`. | commit-by-owner |
| `experiments/t64_quality/t64_q1.pak` (16 MB, tracked) | Lane M / HIL co-design (commit 7698430, Oct 10) | [L] 16212 KB; header `T64Q1PAK`, contains tokenizer text and "INT4 b1_q14 tiles" per commit body; sim_n64.py defaults to it. Not gitignored. Content = exported quantized model weights for T64-Q1. | SUSPECTED PRIVATE MODEL ARTIFACT. delete-after-owner-OK (git rm + move to Tensor64-Private; history rewrite is a separate decision) |
| `toolchain-cache/falcon-h1-tiny-90m-g64.t64f.zst` (44.8 MB, tracked) | Infrastructure (Oct 2 commit ecd97a3) | [L] 44844 KB; commit "Cache Falcon pack (zstd)". Derived from public Falcon-H1-Tiny-90M weights. | owner to confirm license and "public base weights ok"; otherwise archive to private store |
| `toolchain-cache/n64-toolchain.tar.zst` (70.5 MB, tracked) | Infrastructure (95b78d4) | [L] 70544 KB; toolchain, not a model. History also holds an older 55 MB `.tar.xz` (blob 5ed5f8c). | keep; note repo bloat |
| `data/*.bin` (7 files, 64-128 KB each), `eval_outputs/*.json` (3) | Falcon experiments (older) | [I] tracked although `.gitignore` lists `/data/*.t64f`, `/eval_outputs/`; falcon vocab permutations and quantised-exponent tables. Small. | keep; low-priority gitignore cleanup (`git rm --cached`) after owner OK |
| `benchmarks/n64/build_smol_*/` (404 tracked paths under `benchmarks/n64/` match ignore rules), e.g. `build_smol_block_oracle/fsroot/model_weights.bin`, `pi_blob.bin`, `*.o`, `*.elf` | N64 benchmarking (Oct 1-6, SOL/earlier) | [I] `git ls-files -ci --exclude-standard` = 679 paths tracked but ignored; [L] `benchmarks/n64` tracked = 406 MB. Contains SmolLM2 layer weights (public base model, but private-pack-like blobs). | gitignore + `git rm --cached` after owner OK; review `model_weights.bin` files for private (trained) content first |
| `benchmarks/n64/results/*.z64` (51 ROMs, 180 MB total), `.../tensor64-miniature-traces-*.bin` (6.7 MB), `*.json.gz` traces | N64 benchmarking (Oct 1-2) | [L] listing shows ROMs of 4-8 MB with embedded weights (`smol-layer*-captured-input`, `smollm2-layer0-...`). Public base model SmolLM2, early untrained. | owner decision: archive to private store. Probably public-model derivatives, not trained artifacts. |
| `unvetted/glm53-flash-tensor64-audit-2026-10-06/` (raw jsonl) and `docs/transcripts/2026-10-11-hil-codesign/raw/*.jsonl` (6.4 MB) | Agent transcripts (GLM / Claude) | [L] jsonl listing: 3640 KB, 2768 KB, 688 KB. Raw agent transcripts on a public repo. | review for secrets or private paths; archive or delete-after-owner-OK |
| `benchmarks/n64/results/physical-sc64/20261005-143948--0700-falcon-h1-24tok-bitexact-stage8/rom.z64` (53 MB) and others | N64 physical captures (history only) | [I] blob d3b9b33 is in history, reachable via `origin/agent/qwen38-mac-edit` only; not an ancestor of `origin/main`. `physical-sc64` is gitignored now. | review: remote branch publishes a 53 MB falcon ROM. delete-after-owner-OK (branch) |
| `origin/agent/qwen38-mac-edit` (remote branch, tip 27d3c26) | Qwen 38 Mac edit agent | [B] only other remote branch; contains physical-sc64 ROM blobs (see above); local has no tracking branch. | archive or delete-after-owner-OK |
| `docs/research_notes/` versioned pairs (10 stems) | Various | [R] see section 3 | keep until the cursor or ledger marks them superseded; then archive |

## 2. Top 5 cleanups, ranked by value

1. **Decide on `experiments/t64_quality/t64_q1.pak` (16 MB, tracked, public).** It is an exported INT4 pack with tokenizer, produced by the T64-Q1 pipeline [L, I]. If it contains learned (trained) weights it violates the private-artifact rule (`.gitignore` says `/models/`, Tensor64-Private). Owner check needed: is it from a checkpoint trained by the owner? If yes, `git rm` plus a history decision.
2. **Review the remote branch `origin/agent/qwen38-mac-edit`** [B, I]: it carries physical-sc64 ROM blobs (53 MB falcon ROM, 9.7 MB stage-4 ROM) that were later made private via `.gitignore`. Delete or confirm intent.
3. **Untrack ignored-but-tracked artifacts** [I, L]: 679 paths match `.gitignore` but are tracked (build dirs with `model_weights.bin`, `*.o`, `*.elf`; 51 ROMs in `benchmarks/n64/results`; `data/*.bin`; `eval_outputs/`). `benchmarks/n64` alone is 406 MB of the 524 MB pack. Needs owner OK; do in one commit by a single owner.
4. **Commit or relocate the 8 untracked paths** [S] with their owners (SOL for the G3 pair and nintendo_power, Lane M for ifeval x3, Engram/agy for the parity test). Move `scan_results.json` out of the repo root (to `docs/research_notes/` with a producer note, or gitignore).
5. **Review raw transcripts and `unvetted/`** [L]: about 7.9 MB of raw jsonl transcripts on a public repo; scan for secrets, private paths and hostnames before deciding to keep.

Lower priority: the falcon `.t64f.zst` (44.8 MB) license check; the 70 MB toolchain tarball plus 55 MB older xz in history (repo bloat only).

## 3. docs/research_notes

- 249 entries on disk (131 json, 118 md; `ls | wc -l` = 249); 248 tracked (`git ls-files docs/research_notes | wc -l`). The untracked one is `2026-10-14_real_trained_G3_physical_SRAM_strict_v1.json`.
- Filename dates run 2026-10-10 to 2026-10-16. mtimes: 16 on Oct 10, 97 Oct 11, 50 Oct 12, 33 Oct 13, 17 Oct 14, 24 Oct 15, 12 Oct 16. Files with mtime older than 2026-10-09 (more than 7 days): **0**. Last-commit dates: 16 / 97 / 50 / 32 / 16 / 25 / 12 per day, same shape. Nothing is stale by the 7-day rule; the oldest 16 notes are 6 days old (all `2026-10-10_*`, e.g. `2026-10-10_engram_retrieval_slm.md`).
- Same-stem multiple versions (superseded candidates, keep until cursor or ledger says so):
  - `2026-10-11_architecture_canary_sweep` v1, v2
  - `2026-10-11_architecture_pilot_sweep` v1, v2
  - `2026-10-11_matched_kv_split_window_audit` v1, v2
  - `2026-10-11_ultra_microanswer20_token_comparison` v2, v3, v4 (plus an unversioned v1-less base)
  - `2026-10-12_architecture_sweep_live_audit` v1, v2
  - `2026-10-12_architecture_sweep_verified_checkpoint_hashes` v1, v2
  - `2026-10-12_engram_causal_ablation_mature_F1_F2` v1, v2 (plus a seed2026 variant)
  - `2026-10-12_physical_grouped_g3_8cffeec_strict_acceptance` v1, v2
  - `2026-10-13_grouped_256KV_actual_decoder_admission` v1, v2
  - `2026-10-15_published_slm_ifeval_paired120` v1.json + v1.md (same version, two formats, not superseded)
- Other near-duplicates by topic (not strict version stems): `2026-10-14_knowledge_v1_corpus.md` vs `2026-10-14_core_knowledge_corpus_v1.md`; `2026-10-10_moe_64mb_cartridge_*` (main + addendum).
- Proposed action for the 9 true superseded pairs: archive older version to `docs/research_notes/archive/` after owner OK; do not touch while agents cite them.

## 4. Branches, stashes, worktrees

- Local branches: `main` only. Remote: `origin/main`, `origin/agent/qwen38-mac-edit` (tip 27d3c26), `origin/HEAD -> origin/main`.
- `git stash list`: empty.
- `git worktree list`: one worktree, the main checkout.
- `git rev-list --left-right --count origin/main...main` = `0 0` (in sync; main moved from `bda8759` to `04fba2a` during this inventory, i.e. other agents are committing live).

## 5. Caveats

- The dirty set changed during collection: at first run `git status` showed 4 paths (the four named never-touch/root items); at 17:36Z it showed 8 (four new Lane M and Engram files appeared, mtimes 10:35 PDT). Both snapshots are in the evidence.
- Private-artifact judgment on `t64_q1.pak`, the ROMs and build dirs is by name, header and commit message only. I did not inspect weights against a known private checkpoint hash. The owner must confirm.
- The producer of `scan_results.json` is inferred from content; no script references it.

## Evidence (raw command outputs, abridged only where stated)

### [S] `git status --porcelain=v1`, first run (HEAD bda8759)
```
?? docs/research_notes/2026-10-14_real_trained_G3_physical_SRAM_strict_v1.json
?? experiments/t64_quality/test_verify_trained_G3_physical_sram_v1.py
?? scan_results.json
?? training_material/sources/nintendo_power/
```

### [S] `git status --porcelain=v1`, second run (2026-10-16T17:36:05Z, HEAD 04fba2a)
```
?? docs/research_notes/2026-10-14_real_trained_G3_physical_SRAM_strict_v1.json
?? experiments/t64_quality/ifeval_en_lite_120_v1.jsonl
?? experiments/t64_quality/ifeval_lite_v1.py
?? experiments/t64_quality/test_engram_v2_parity.py
?? experiments/t64_quality/test_ifeval_lite_v1.py
?? experiments/t64_quality/test_verify_trained_G3_physical_sram_v1.py
?? scan_results.json
?? training_material/sources/nintendo_power/
```
mtimes (`ls -ldT`): G3 json Oct 13 21:47; G3 test Oct 13 21:49; scan_results.json Oct 14 04:07; nintendo_power dir Oct 11 10:02; ifeval_lite_v1.py Oct 16 10:35:23; ifeval jsonl 10:35:29; test_ifeval 10:35:44; test_engram_v2_parity 10:35:53. `git log -3 -- <path>` printed nothing for all (untracked).

### Root untracked file heads
`scan_results.json`: `{"seed":[20261014,2],"window_tokens":256,"n_windows":195312,"n_tokens":49999872,"mix":{"general":0.92,"reasoning":0.08},"marker_window_counts":{";":33226,"brace{}":4047,"latex_cmd":3276,...`. Top-level keys: seed, window_tokens, n_windows, n_tokens, mix, marker_window_counts, marker_window_frac, by_family, by_source, by_source_group, heuristic_labels, labels_by_source, string_hits, per_source, totals_check. `per_source` begins: train_general|cosmopedia0, train_general|fineweb_dedup0, train_general|dclm_edu0, train_general|wikipedia_en0, train_reasoning|finemath0, val_general|cosmopedia0, ...

nintendo_power: `catalog.py` ("Parse discovery.json -> per-item (issue, cover_date) ... W = /Volumes/NVM/Tensor64-Private/working/t64-corpus/nintendo_power/"), `discover.py` ("Discover Nintendo Power issues on archive.org -> discovery.json"), `select.py` ("catalog.json -> selection.json"). `du -sk` = 12.

### [L] `git ls-files -z | xargs -0 du -k | sort -rn | head -30` (top lines)
```
70544	toolchain-cache/n64-toolchain.tar.zst
44844	toolchain-cache/falcon-h1-tiny-90m-g64.t64f.zst
16212	experiments/t64_quality/t64_q1.pak
7984	benchmarks/n64/results/tensor64-bench-miniature-traces-2026-10-01.z64
7984	benchmarks/n64/results/tensor64-bench-miniature-edge-fixtures-2026-10-01.z64
6680	benchmarks/n64/results/tensor64-miniature-traces-2026-10-01.bin
4964	benchmarks/n64/results/tensor64-model-decoder-host-reference-dense-seed42-3word-{scalar-fp32,scalar-attention,numeric}-trace-0-56-2026-10-01.json.gz  (3 files)
4804	benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-dense-gqa-numeric-trace-0-56-seed42-3word-4m-2026-10-01.log.gz
4792	benchmarks/n64/results/native-c-dense-gqa-trace-0-56-seed42-2026-10-01/{target-fast-no-contract,strict-no-contract,strict-contract}.trace.log.gz  (3 files)
4112	benchmarks/n64/results/tensor64-smol-layer{1..12}-captured-input-g64-2026-10-02.z64  (12 files)
4032	benchmarks/n64/results/tensor64-smollm2-layer0-causal-prefill-g64{,-timing-double-counted}-2026-10-02.z64
4032	benchmarks/n64/results/tensor64-smol-layer0-capture-g64-2026-10-02.z64
3952	benchmarks/n64/results/tensor64-smollm2-layer0-block-g64-oracle-8m-2026-10-01.z64
3952	benchmarks/n64/build_smol_prefill/tensor64_bench-before-prefill.z64
```
(Brace-grouped lines compress the original per-file lines; sizes are as printed.)

Tracked sizes by extension (KB): z64 179856, zst 118580, bin 72184, dfs 58940, gz 34084, pak 16212, log 15228, elf 13000, json 12556, map 11584, jsonl 8836, o 7632. Tracked artifact-type counts: 43 bin, 10 gz, 24 jsonl, 1 pak, 52 z64, 3 zst. Weight-like extensions (`.pt .pth .safetensors .gguf .t64f .pak .ckpt .npz .npy .onnx .sav .parquet`): only `t64_q1.pak` and `falcon-h1-tiny-90m-g64.t64f.zst`. No `.pt/.safetensors/.gguf/.ckpt` tracked.

t64_q1.pak: `git log` = `7698430 2026-10-10 t64_quality: physical N64 native inference pipeline for T64-Q1` (body: "Implement t64_q1.pak exporter with INT4 b1_q14 tiles and resident/stream partitioning"). `xxd | head`: `T64Q1PAK`; `strings` shows `<|endoftext|><|pad|>` and a BPE merge vocabulary.
Falcon pack: `ecd97a3 2026-10-02 Cache Falcon pack (zstd) and document cache workflow`. Toolchain: `95b78d4 2026-10-02 Repack toolchain cache with zstd -13`.

Largest blobs in history (`git rev-list --objects --all | git cat-file --batch-check`):
```
72233587 toolchain-cache/n64-toolchain.tar.zst
55482056 toolchain-cache/n64-toolchain.tar.xz
53493760 benchmarks/n64/results/physical-sc64/20261005-143948--0700-falcon-h1-24tok-bitexact-stage8/rom.z64
45917642 toolchain-cache/falcon-h1-tiny-90m-g64.t64f.zst
16599632 experiments/t64_quality/t64_q1.pak
 9715712 benchmarks/n64/results/physical-sc64/20261006-005937--0700-stage4-ce249cd-case18-stall-self-contained/rom.z64
```
`git count-objects -vH`: size-pack 523.34 MiB; `du -sk .git` 574116.

### [I] Ignore and history checks
- `git ls-files -ci --exclude-standard | wc -l` = 679 (404 under `benchmarks/n64/`, 16 `build_smol_*` dirs x 17 files, 3 at root-level groups). Examples: `benchmarks/n64/build_smol_block_oracle/fsroot/model_weights.bin`, `.../pi_blob.bin`, `*.o`, `rsp/rsp_gemv.elf`.
- Tracked under ignored names: `data/` 7 files (`falcon-h1-tiny-90m-g64-b1-q14-exp.bin`, `falcon_vocab_*.bin`, ...), `eval_outputs/` 3 json; `models/`, `dist/`, `codesign/results`, `n64-reference/private`, `n64-reference/source-material`, `benchmarks/n64/results/physical-sc64` have 0 tracked files.
- `git log --all --diff-filter=A` for the falcon stage8 `rom.z64` = commit 8b5b15f; `git branch -a --contains 8b5b15f` = `remotes/origin/agent/qwen38-mac-edit` only; `git merge-base --is-ancestor 8b5b15f origin/main` printed nothing (not an ancestor).
- `.gitignore` lines: `/models/`, `/eval_outputs/`, `/data/*.t64f`, `/dist/`, `/codesign/results`, `/n64-reference/private/`, `/Tensor64-Private/`, `/benchmarks/n64/results/physical-sc64`. No rule covers `*.pak`, `*.z64` under results (only some build patterns), or `training_material` privates.
- Other tracked jsonl: `docs/transcripts/2026-10-11-hil-codesign/raw/transcript_full.jsonl` 3640 KB, `transcript.jsonl` 2768 KB, `unvetted/glm53-flash-tensor64-audit-2026-10-06/raw/remote-memory-watch.jsonl` 688 KB, `experiments/t64_quality/factual_likelihood_v1/candidates.jsonl` 544 KB. `unvetted` + `docs/transcripts` total 7936 KB. `benchmarks/n64` total 406744 KB.

### [R] docs/research_notes
`ls | wc -l` 249; `git ls-files docs/research_notes | wc -l` 248; ext counts 131 json, 118 md. `find . -type f ! -newermt 2026-10-09 | wc -l` = 0. mtime days (`stat -f %Sm -t %F * | sort | uniq -c`): 16 2026-10-10, 97 10-11, 50 10-12, 33 10-13, 17 10-14, 24 10-15, 12 10-16. Version stems (script output):
```
2026-10-11_architecture_canary_sweep: _v1.json _v2.json
2026-10-11_architecture_pilot_sweep: _v1.json _v2.json
2026-10-11_matched_kv_split_window_audit: _v1.json _v2.json
2026-10-11_ultra_microanswer20_token_comparison: _v2.json _v3.json _v4.json
2026-10-12_architecture_sweep_live_audit: _v1.json _v2.json
2026-10-12_architecture_sweep_verified_checkpoint_hashes: _v1.json _v2.json
2026-10-12_engram_causal_ablation_mature_F1_F2: _v1.json _v2.json
2026-10-12_physical_grouped_g3_8cffeec_strict_acceptance: _v1.json _v2.json
2026-10-13_grouped_256KV_actual_decoder_admission: _v1.json _v2.json
2026-10-15_published_slm_ifeval_paired120: _v1.json _v1.md
```

### [B] Branches, stashes, worktrees
```
$ git branch -a
* main
  remotes/origin/HEAD -> origin/main
  remotes/origin/agent/qwen38-mac-edit
  remotes/origin/main
$ git branch -r -v
  origin/agent/qwen38-mac-edit 27d3c26 test: separate F1 transfer contract from generated library golden files
  origin/main                  04fba2a cursor: WRX80 SSH root cause is macOS Local Network gate
$ git stash list
(empty)
$ git worktree list
/Volumes/NVM/AI Coding Projects/Tensor64 bda8759 [main]
$ git remote -v
origin	https://github.com/appleguy/Tensor64.git (fetch/push)
$ git rev-list --left-right --count origin/main...main
0	0
```
(The worktree line shows `bda8759` because it was captured before main advanced to `04fba2a`.)

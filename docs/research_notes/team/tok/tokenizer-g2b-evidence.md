# G2-B tokenizer choice + trainer readiness gate — evidence dossier

VERIFIED-AT: 2026-12-01T02:54Z (`date -u`); repo HEAD `e7edfc8c95dedd78d625d00da67b7aafe1b2318e` (`git -C repo log -1`, 2026-11-30 17:16 -0800, branch main).
Author: tok lane (sabi, Mac Studio only). Read-only inspection of `repo/` on main; no code changed, no GPU, no other host, `private/` and `/Volumes/NVM` not touched. All numbers below are copied from repo artifacts (path:line); none re-measured by this lane.

## 1. Candidates and measurements

| # | Candidate (identity) | Vocab | Fit / data | Key measurements | Source (path:line) | Date | Status |
|---|---|---|---|---|---|---|---|
| 1 | G2-B TRAIN candidate, commit `73a13eae` "T-50: fit admitted TRAIN byte-level tokenizer"; tokenizer SHA-256 `21e89114cd76…c6ed83f4c` | 16,384 (16K) | 43,778 SCO-873 P1 admitted TRAIN docs, 185,015,604 B; tokenizers 0.23.3 ByteLevel BPE, macOS arm64; fit 28.18 s | DEV fertility **0.235544** tok/B (baselines `69582074` 0.238980 exact, `66dd4a54` 0.228765 with 195/240 round-trip failures → not comparable); round-tripped all DEV/EVAL docs, 285 panel Q/ref fields, 20 historical prompts with zero unknown IDs; host encode ~0.93M tok/s → ~0.90 h/3B tokens (encode-only, not end-to-end) | `experiments/g2b_tokenizer/p1_v1/receipt.json:6-10`; `experiments/g2b_tokenizer/README.md:5-6,15,23-36`; `p1_v1/adapter_receipt.json:4-7`; `p1_v1/p1-contract-v1.json` | commit 2026-11-05 19:21:33 -0800 (2026-11-06 03:21Z); `git -C repo show -s 73a13eae` | UNCLEAN PROVISIONAL, freeze candidate bound in PREREG (`PREREG.md:38`); "not tokenizer of record" (`receipt.json:2`) |
| 2 | T-50 provisional 10K-prefix candidate, tokenizer SHA-256 `8db1fa4ad2fb…fee13` | 16,384 (16K); JSON 1,137,087 B | First 10,000 docs (40,906,981 B) of historical 218,963-doc TRAIN export (exploratory prefix, not SCO-873 admitted) | 966-doc historical selection round-trip, no UNK, **0.237106** tok/B (`69582074` 0.244156; `66dd4a54` 0.240993 with 678 failures); host encode ~1.02M tok/s → ~0.82 h/3B (encode-only) | `experiments/g2b_tokenizer/README.md:96-116`; `docs/research_notes/t64-training/proof/t56-g2b-drypack/receipt.md:19-20` | receipt committed 2026-11-05 12:04:53 -0800 (T-56); candidate predates it (preliminary pipeline section) | "not authorized for replay, G3 or student training" (`README.md:105-106`); used as provisional pin in CPU fixtures (`CPU_FIXTURE_RECEIPT.md:73`) and T-56 dry-pack |
| 3 | Dory candidate (Dory 1.0 4B tokenizer, 131,072 vocab; student rebuild 16K) — copy-only T0 | 16,384 rebuild | Pre-registered Stage 1 selection: smallest paired full-panel Dory T0 gap to native with 95% bootstrap support vs Reference-1888 | **UNMEASURED** (paired full-panel gap + bootstrap never run). Existing 16-doc reference only: native 0.9885 vs T0 1.3575 bits/byte (+0.369 gap); T1 head-only did not recover (1.3600) | `docs/research_notes/t64-training/lightning16k_tokenizer_stage1_prereg_v1.md:9,28,34`; `docs/research_notes/t64-training/LOG.md:126,145`; `missions/lightning-teacher-match/slices/02-tokenizer-match/SPEC.md:24-25`; `…/PROGRESS.md:12,21` | reference 2026-10-27; owner canceled Dory work 2026-10-27 20:26 PDT ("not a Base teacher") per `LOG.md:145` | UNMEASURED and canceled — "not a gate and must not be resumed" (`PROGRESS.md:12`) |
| 4 | Native 8K, SHA `60745bf5…` | 8,192 (8K) | study-v2 panel: 3,370-dialogue candidate file (14,808,685 B, CANDIDATE_ONLY), 444 assistant / 153,850 B dev | assistant **4.098950** B/tok, user 3.896141 B/tok; assets 199,602 B; encode 5.362 MB/s | `missions/headrank-english-tokenizer-20261103/study-v2/tokenizer/REPORT.md:21,38,108` | study committed 2026-11-03 11:51:37 -0800; ran on Scotts-Mac-Pro.local (historical; `REPORT.md:45`) | HOST compression only; no trained quality |
| 5 | Native 12K, SHA `76b5734f…` | 12,288 (12K) | same panel | assistant **4.442167** B/tok, user 4.246710 B/tok; assets 340,392 B | `REPORT.md:22,39,109` | 2026-11-03 | HOST only; no G2-B pipeline fit exists at 12K |
| 6 | Native 16K, SHA `dd5f27c2…` | 16,384 (16K) | same panel | assistant **4.674161** B/tok, user 4.448713 B/tok; assets 418,691 B; +11.74% B/tok vs Lightning16K | `REPORT.md:23,35,40,110` | 2026-11-03 | HOST only |
| 7 | Baselines: Lightning subset 16K `b6f63c50…`; Mellum/SCO-396 16K `cd8250ba…`; Q16 16K `69582074…`; ASCII 16K `66dd4a54…` | 16,384 each | same panel / G2-B DEV | assistant B/tok 4.183094 / 4.108473; `66dd4a54` has only 98 ASCII byte bases (fallback retrofit base) | `REPORT.md:19-20,106-107`; `PREREG.md:36`; `experiments/teacher_transfer_v1/tokenizer_lab_v1/EXECUTION_CEREMONY_AUDIT_AND_CURSOR_20261102.md:141` | 2026-11-03 (panel); 2026-11-02 (66dd4a54) | comparison baselines |
| 8 | Frozen 8K student tokenizer, SHA `1e2fcb26…` | 8,192 (8K) | run2 student (Flux `run_meta.json`: vocab 8192) | run2 completed 2026-11-20/21 at step 23,000 / 3,014,656,000 tokens (handoff packet §4, verified 2026-11-30) | `docs/research_notes/2026-10-24_task_q16_root_select_export_v1.md:11`; `handoffs/tensor64-lead-packet-2026-11-30.md` §4 | 2026-10-24 (token); run2 Nov 20-21 | "8K is a G3 memory fallback only" (`PREREG.md:16`) |

Notes on vocab sizes: the G2-B pipeline itself only has 16K candidates (rows 1-2, 7); 8K/12K appear as the frozen 8K student token, the study-v2 native fits (rows 4-6), and the exporter's supported 8K graph (T-56, below). No 12K candidate exists in the G2-B pipeline.

## 2. Decision criteria used by the project

1. **Byte fallback + control ABI**: 16,384-ID English-generation tokenizer, full 256-byte fallback, pinned SHA + control-ID map (BOS0/EOS1/EOT2/PAD3/roles 4-6/think 7-8); fallback of record is the `66dd4a54` byte-fallback retrofit because the original has only 98 ASCII bases — `PREREG.md:36-38`, `README.md:51-65`.
2. **Compression / fertility**: lower bytes-per-token (higher tokens/byte) = fewer generated tokens per sentence on the N64, "that cost stays visible beside quality" — `lightning16k_tokenizer_stage1_prereg_v1.md:28`; measured as DEV fertility (row 1) and panel B/tok (rows 4-7).
3. **Exact round-trip / no UNK / 256-byte coverage**: lossless on valid UTF-8, contract checks PASS — `README.md:23-29`, `p1-contract-v1.json`.
4. **Teacher adaptability (Dory copy-only gap)**: "the 16,384-entry tokenizer chosen for the easiest teacher adaptation, by pre-registered candidates and the copy-only gap on the Dory proxy (baseline +0.369 bits per byte)" — `slices/02-tokenizer-match/SPEC.md:25`; selection rule with bootstrap — `stage1_prereg:34`. Owner direction since 2026-10-27: Lightning is the only teacher; Dory canceled.
5. **N64 runtime fit**: G3 pass = RDRAM ≤8,357,228 B (strict 7,597,480) and ≤1,000 ms/token — `PREREG.md:96`; vocab size directly changes embedding/head payload: 8K/r128 saves 2,641,920 B vs 16K — `t56-g2b-drypack/receipt.md:134-135`.
6. **Host encode/decode throughput + binary asset size** — `REPORT.md:34-45`.
7. **Leakage/cleanliness**: all candidates UNCLEAN with disclosed residuals; no clean-data claim — `README.md:1-19`, `PREREG.md:5`.

## 3. What is missing

- **Dory copy-only T0 paired full-panel measurement** (gap + 95% bootstrap): never measured; owner canceled Dory work 2026-10-27 (not a Base teacher). The slice record says it "is not a gate and must not be resumed" (`PROGRESS.md:12`) — the handoffs still list it as gating final choice, so the record needs a formal close, not a rerun.
- **Freeze/runtime binding of `21e89114`**: PREREG row — "freeze and runtime binding pending" (`PREREG.md:116`); G3 re-pack must bind this exact SHA (`PREREG.md:38`).
- **No trained-quality measurement for any candidate**: all numbers above are HOST compression/fidelity; no matched-budget BPB/answer comparison exists (`REPORT.md:30,98`; `README.md:36` "not an end-to-end retokenization measurement").
- **No 12K candidate in the G2-B pipeline** (study-v2 native fit only); 12K was a Tick-screen vocab, not a trained G2-B candidate.
- **N64-side encode/decode latency for the 16K candidate unmeasured**: T-56 charges a 16,384 B "Tokenizer work" placeholder with "full tables/encoder lifetime not established" (`t56 receipt.md:96`); 16K JSON payload fails ROM capacity, compact host-only asset 198,166 B only (`:29-32`).
- **Approved stable-chat (Q&A) phase manifests**: chat supply store v1 exists (23,074 records, 1,189,567 labels, built on `21e89114`, 2026-11-14) but `admission_verified=false` — lexical screens only, rights not cleared per record (`chat_supply_receipt_20261114.json:218,233-237`); "approved chat phase manifests and seen/unseen confirmation remain open" (`PREREG.md:40`).

## 4. Recommended next measurement

1. **Studio-feasible (CPU, hours):** head-to-head DEV fertility + 256-byte round-trip + encode-throughput of `21e89114` vs `8db1fa4a` on the identical admitted DEV view via the repo's own `experiments/g2b_tokenizer/verify.py` (README:80 documents the command shape). This closes "which 16K pin" with like-for-like numbers before freeze.
2. **Studio-feasible (CPU):** study-v2-style decode-asset sizing + 53 boundary cases + independent reconstruction for the final candidate (methodology in `REPORT.md:34-53`), to price the N64 decoder for 16K before G3 re-pack.
3. **Needs another host + owner OK:** Dory copy-only T0 full panel (requires the Dory weights, removed from the Mac Pro host, and a host with the model — owner already canceled; recommended instead: Lead formally records it as canceled/non-gate, per `PROGRESS.md:12`).
4. **Needs another host (GPU lease, T-43 spend owner):** matched-budget trained BPB comparison of candidates — not Studio-feasible (rule 0 / no GPU).
5. **Needs another host (console on Mac Pro, rule 0):** physical encode/decode + ≤1,000 ms/token check — blocked until the owner relocates/opens the console.

## 5. G2-B trainer readiness gate (T-55)

### 5.1 What is complete (all HOST/CPU; receipts in `experiments/g2b_sft_design/CPU_FIXTURE_RECEIPT.md`, last updated commit `1f599096b` 2026-11-06 09:12 -0800)

| Item | Commit / artifact | Evidence |
|---|---|---|
| Synthetic CPU fixture trainer + contract + resume | `62a2a399`, `d5fcf64d`, `ffa8a2e8` | `CPU_FIXTURE_RECEIPT.md:67-108` |
| Bounded admitted-document model check (P1, 4 TRAIN + 2 DEV, `21e89114`) | `b2c3dfd3` | `:34-54` |
| Mixed admitted-doc/synthetic-chat trainer canary (4 TRAIN + 2 DEV + chat) | `be3918ab` | `:1-32` |
| Original P1 DEV validation stream in fixture | `61f5b282` | `:234-249` |
| Bounded P2 general replay prototype (4-doc store) | `d604d28d` | `:251-278` |
| Boundary/resume guards (unique-label milestone, branch hold, QAT flip) | `db4bf375` + fixture tests | `:113-138,305-310` |
| Full P2 store + bounded CPU trainer (789,952 docs / 851,765,788 tokens, 4 updates, 3 resumed updates match) | `422e65ee` | `:280-303` |
| WSD schedule test (22,900 updates, peak at 19,465, QAT boundary) | calculation test | `:191-196` |
| 5M unique-label accounting test | `55ee4df6` | `:198-207` |
| Read-only full-row P2 provenance auditor | `p2_store_audit.py` | `:321-327` |
| Production launch code path (bundle load, schedule/arch validation) | `train_t64cs.py:291,319,1245-1260`; `production_replay.py`, `production_p2_binding.py` exist | verified by `ls` + read, this session |
| Chat supply store v1 on `21e89114` (23,074 records / 1,189,567 labels) | `chat_supply_receipt_20261114.json` | `:218,233-237` — but `admission_verified=false` |

### 5.2 What fails closed and why (code location)

- **Main trainer**: `experiments/t64_quality/train_t64cs.py:1350-1351` — when the tokenizer carries the G2-B ABI (detected at `:1324-1326` by `token_to_id("<|t64_bos|>")`) and the run is **not** a CPU fixture, **not** a production bundle, **not** a general canary, **not** a window-replay binding, and **not** E3v2:
  `raise RuntimeError("G2-B missing stable-chat admission binding; production replay, DEV and resume path is not yet wired; refusing training")`.
  (At HEAD `e7edfc8c`. The Nov 6 lead cursor cited the same refusal at `train_t64cs.py:1117–1119`; the file has since moved — `archive/paperclip-workspace/lead/CURSOR.md:18`.)
- **Cloud trainer**: `experiments/cloud_probe/train_t64cs.py:575` — identical refusal; `:431-434` note: only the CPU fixture entrypoint is allowed, "All other G2-B paths retain the production launch refusal." `CPU_FIXTURE_RECEIPT.md:230-231`: "the cloud trainer has no fixture path."
- **Why it fails closed**: the production path requires a bound `t64-g2b-production-bundle-v1` with SHA (`train_t64cs.py:1236-1237,1251-1252`), single-process original DEV and no legacy replay/KD/optimizer reset (`:1245-1250`), the frozen PREREG schedule (512 windows/update; `:291-305`) and frozen PREREG architecture (`:319-325`) — and none of those bundles/manifests exist yet because: (a) approved stable-chat Q&A phase manifests are not admitted (`PREREG.md:40`, row 3 `:107`); (b) the production binding is explicitly "pending" (row 6 `:110`); (c) admitted-chat trainer and production-schedule canaries are "pending" (row 10 `:114`); (d) P2 general store is UNCLEAN, all-DCLM with off-target topic shares (`PREREG.md:40`).

### 5.3 Minimal change list to pass the gate (analysis only — no code changed by this lane)

1. **Admit + bind the stable Q&A phase manifest** (T-26/T-39/T-40 data leads + corpus lead): counts, bytes, hashes, source families, 13-gram/MinHash vs DEV/EVAL/panels (`PREREG.md:42`, row 3). Raw material exists (chat supply store v1) but needs P2 Screens/semantic review + per-record rights clearance (`chat_supply_receipt_20261114.json:218`).
2. **Build + bind the production bundle** (`t64-g2b-production-bundle-v1`, status UNCLEAN): P2 store binding (receipt `1095cbec`), original DEV binding, schedule (seeds 1996/1997, 22,900/19,465), architecture SHA (`e86cfa93`), `trajectory_bound.json` pin (`PREREG.md:63`; `train_t64cs.py:1245-1260`).
3. **Run the admitted-chat trainer canary + 250K-label EOS audit ≥1.0% per block** (row 10) — CPU, Studio-feasible.
4. **First-100-update production-schedule canary at the final recipe rate + cross-host determinism check (S7)** — needs a GPU lease (T-43 spend owner) → needs another host.
5. **Bind trainer commit/argument hashes, torch/CUDA/driver, 32×16 micro-batch, seed-pair devices, 100-update loss tolerance** (row 6) — after 3-4.
6. **Separate G3 gate (not the trainer launch)**: exporter 16K graph support (accept `vocab_size=16384`, `kv_share_loops=True`, `head_rank=128`; add A/B head records; de-hardcode 8192 bounds) and final-tokenizer 16K asset — `t56-g2b-drypack/receipt.md:111-128`; verdict "G3 BLOCKED" (`:3`).

The trainer code already implements the production path end-to-end; the gate fails on **bindings + canaries + Lead freeze**, not on missing trainer code.

## 6. What I did not check

- No access to `/Volumes/NVM` (Mac Pro SMB) or `private/`; private receipt paths above are cited as recorded in repo files, not opened.
- No measurements re-run; no GPU/console; no writes to `repo/`.
- The Nov 7-24 evidence gap (handoffs) means post-Nov-6 T-55 state rests on repo artifacts at HEAD `e7edfc8c`, which are the latest committed receipts in this lane's scope.

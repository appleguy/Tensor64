# T64 Research Lead Development Log

Append a short entry after meaningful milestones. The current resume point is in [the cursor](2026-10-18_research_lead_cursor.md).

## 2026-10-18 13:05 PDT — memory library and assumptions seed

- Initialized /Volumes/NVM/t64-ml-research as a standalone main-branch Git repository with no remote.
- Preserved 12 artifacts from arXiv, the official Qwen release, Google Gemma documentation, and pinned implementation sources; generated SHA-256 records.
- Wrote six source notes and the library index, research map, coverage, and unanswered questions.
- Seeded the Tensor64 assumptions register from the current ledger and both Sol reviews.
- Added the t64-ml-research pointer skill. No source notes were added to Tensor64's research/library directory.
- No training, hardware access, upload, or audit packet.

## 2026-10-18 13:07 PDT — local integrity and commit checkpoint

- Verified that the 12 local artifact paths exactly match SOURCES.json and that all recorded SHA-256 values match the saved bytes.
- Committed the local corpus as 1de9b33; the repository is clean and still has no remote.
- Committed only the Tensor64 register, cursor/log, and pointer skill. Concurrent DDP/data work remains unstaged and untouched.
- Both commits are local. No push or upload.

## 2026-10-18 13:12 PDT — small-model recipe literature

- Added pinned papers and notes for MobileLLM v2, MiniCPM v3, SmolLM2 v1, and TinyStories v2.
- Expanded the local library to 16 hashed artifacts and 10 source notes; committed the new research unit locally as 73949a8.
- Updated the assumptions register to distinguish the local WSD result from MiniCPM's 10% and SmolLM2's 20% CLAIMED decay settings, and to keep TinyStories' constrained story-domain results separate from open-domain ability.
- Herdr rejected the first milestone report because the T64 Lead pane is blocked waiting for interactive input; retry after this progress checkpoint.

## 2026-10-18 13:13 PDT — shared-main checkpoint

- Tensor64 main advanced to 783268e and origin/main aligned. The Data Lead cursor commit included this lane's staged register/cursor/log updates along with Data Lead's own cursor change; no history rewrite was made.
- Current Tensor64 data/DDP worktree changes remain untouched. The local paper library remains clean at 73949a8 with no remote.
- This lane did not push the local-only corpus.

## 2026-10-18 13:15 PDT — owner policy and data-plan reconciliation

- Confirmed the 13:40 owner addendum is reflected in the local corpus rules: URL/version/retrieval-date/SHA-256 provenance only; no license-note field or research gate. The library remains local-only, clean, and remote-free at 73949a8.
- Refreshed the Tensor64 assumptions register from the latest ledger entry (labeled 13:55 PDT): 50B unique-data milestone plus the first 10B G1 run on an estimated 5B unique tokens; quality metadata labels; Gutenberg PG-19 flagged-family defaults. G1 estimates and view quality remain pending validation.
- Current host clock is 13:15 PDT, earlier than the latest supplied ledger timestamp; retained both timestamps explicitly rather than silently reconciling them.
- Shared Tensor64 index and worktree contain active staged changes from other lanes. Left them untouched and did not commit or push.

## 2026-10-18 13:27 PDT — small-model and data-efficiency sources

- Added local copies and notes for BabyLM second challenge, Falcon-H1-Tiny, and Gemma 3 270M. This adds 12 artifacts across the paper, pinned Falcon report chapters/model card, Gemma model cards, and Google release documentation; the corpus is clean at f94faca with no remote.
- Verified 28 source records against saved paths, URLs, versions, retrieval dates, byte lengths, and SHA-256 values. The Falcon Space's pinned top-level README is a generic template; the actual report is preserved from its pinned article and chapter MDX sources.
- Read the latest 14:20 PDT research entry in ULTRA_DECISION_LEDGER.md and integrated its lookup-memory experiments, DCLM score-2 comparison, and transfer cautions into the assumptions register. Added explicit limits for small-model DPO, memorization-window scaling, and Gemma 270M QAT claims.
- Host clock reads 13:27 PDT while the latest supplied ledger entry is labeled 14:20 PDT; both timestamps are kept explicit.
- Tensor64 main was clean and aligned at ee92da7 at the last check. No training, inference, or hardware work was performed.

## 2026-10-18 13:31 PDT — hashed n-gram, product-key, and DCLM-Edu audit

- Preserved the exact arXiv v2 Over-Tokenized Transformer paper, arXiv v2 PKM paper, and arXiv v1 PKM-for-pretrained-LMs paper, plus the DCLM-Edu card pinned to commit dbad8ad7 and its two referenced figures.
- Wrote four focused notes; updated INDEX, RESEARCH_MAP, COVERAGE, UNANSWERED_QUESTIONS, and SOURCES.json. The corpus now has 34 hashed artifacts and 17 notes and is committed locally as 3f57c73 with no Git remote.
- The Over-Tokenized Transformer work is a concrete modulo-hashed n-gram input precedent; PKM is learned hidden-state key/value routing. Neither proves a Tensor64/N64 result. The PKM pretrained-LM study reports low top-1 slot usage under plain insertion and better utilization with initialization plus residual memory.
- The pinned DCLM-Edu card contradicts itself about score-2 inclusion and score-3 thresholding. Its figures show task-specific outcomes; the 1.7B mid-training gains are described as inconsistent. Updated A-021 and A-025 to retain these limits.
- Tensor64 commit 8495af6 was pushed to origin/main before this update; current edits are decision-register/cursor/log only. No training, inference, GPU, or hardware work was performed.
- Host clock reads 13:31 PDT; the latest provided ledger entry is labeled 14:20 PDT and is retained as its source timestamp.

## 2026-10-18 13:37 PDT — DCLM-Edu schema and preview check

- Saved the pinned Hub file tree, current main tree, and Hugging Face Dataset Viewer info/statistics responses. All 47 Parquet file IDs match between the pinned dataset-card revision and current main; their Hub metadata totals 136,653,959,652 bytes.
- The Dataset Viewer response is explicitly partial: 1,135,674 visible rows. Its `edu_int_score` histogram contains 779,950 score-2 rows, 296,519 score-3 rows, 58,859 score-4 rows, and 346 score-5 rows. This confirms score-2 presence in the preview, not the full dataset distribution.
- Updated the DCLM-Edu note and A-025 to distinguish confirmed score-2 availability from the unknown full-corpus proportions and the remaining `>3` / `>=3` card wording mismatch. Corpus commit b3b1aa5 is local-only, clean, and remote-free with 38 artifacts and 17 notes.
- A concurrent unstaged G1 screening-code edit appeared after Tensor64 preflight. It was left untouched; this documentation update was not pushed pending a safe sync window. No training, GPU, inference, or hardware work was performed.
- Host clock reads 13:37 PDT; ledger entries retain the later source timestamps as supplied.

## 2026-10-18 13:50 PDT — SmolLM3 and small SFT-DPO source unit

- Added preserved SmolLM3 official card/blog and arXiv:2603.20100v1 to the local-only corpus with URL/version/retrieval-date/SHA records; wrote two source notes and updated the local index, map, coverage, and open questions. Local source commit `f300d19`, cursor refresh `42fa156`; 41 artifacts / 19 notes, clean, no remote.
- Read the complete Sol conditional-memory/data review after it landed. Did not repeat its Engram V4.1 or data-scaling synthesis; recorded its SmolLM3 accounting caution and preserved the unresolved 11.2T/context-extension boundary.
- Added A-026/A-027 to the Tensor64 assumptions register for limits on transferring SmolLM3 quality results and the small GPT-2 DPO study. No audit packet was requested.
- Current Tensor64 main and origin/main were both `63e1853`; `experiments/t64_quality/g1_screen_v1.py` remains dirty work owned by another lane. Only this lane's scoped research docs are staged/committed locally; no push was attempted.
- Integrity check verified all 41 corpus files against SOURCES.json, including byte lengths and SHA-256. Authored Markdown/JSON passed `git diff --check`; preserved card/HTML source bytes were not normalized. No tests, training, GPU, inference, cloud, or hardware operations were run.

## 2026-10-18 13:55 PDT — MobileLLM-Pro distillation and QAT

- Added `MobileLLM-Pro Technical Report`, arXiv:2511.06719v1, to the local-only corpus as a saved PDF, focused note, and indexed source. Local commit `78919fd`; 42 artifacts / 20 source notes. Provenance and artifact hashes were verified.
- Updated A-015: MobileLLM-Pro's full-logit KD improvement uses matching 202,048-token teacher/student vocabularies and does not resolve Tensor64's 8,192-token mapping question. Updated A-024: its CPU/accelerator 4-bit QAT-vs-PTQ results do not establish quality for Tensor64's hashed table or N64 path.
- Tensor64's only unrelated dirty path remains `experiments/t64_quality/g1_screen_v1.py`. The scoped decision-doc changes are local and will not be pushed until a safe sync window; no test, training, GPU, inference, cloud, or hardware operation was run.

## 2026-10-18 13:57 PDT — Shared-main state recheck

- Rechecked through the repository main-only guard. Local Tensor64 `main` and `origin/main` now both point at `aa98bba`, which includes the two research-doc commits reported above; this lane did not push them.
- The unrelated G1 screening edit remains the only Tensor64 working-tree change. Local corpus source commit is `78919fd` with cursor/log checkpoint `ecfee29`, 42 artifacts / 20 notes, no remote; `.DS_Store` metadata files remain untracked and untouched.

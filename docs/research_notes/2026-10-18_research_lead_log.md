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

# T64 Research Lead Cursor

Updated: 2026-10-18 13:31 PDT (host clock; ledger entries reviewed through 14:20 PDT)

## Goal and milestone

Long-running T64 ML research lead. Three corpus milestones completed: six initial memory-source notes; four small-model recipe notes; then BabyLM, Falcon-H1-Tiny, Gemma 3 270M, hashed n-gram, product-key, and DCLM-Edu source units. The assumptions register, local corpus navigation files, and Tensor64 pointer skill are in place.

## Repository state

- Tensor64: main at 8495af6, pushed to and aligned with origin/main at the latest check. This lane's seed documentation commit a3b9d3f and follow-up b8da93a are in its history. The main-only guard passed for this update.
- No unrelated Tensor64 worktree changes were present at the latest check; active compute was not inspected. Recheck status before each next repository unit.
- The local corpus is /Volumes/NVM/t64-ml-research, branch main at commit 3f57c73, clean and initialized without a Git remote. It contains 34 hashed artifacts and 17 source notes. Never push or upload it.
- Source papers/reports/cards and notes live only in the local corpus. Tensor64 contains decision-facing assumptions and this pointer skill.

## Evidence completed

- Saved 16 primary-source artifacts and recorded version, URL, retrieval date, and SHA-256 in the local SOURCES.json.
- Wrote notes for Engram, Lngram, Qwen3.8-Flash-Next, Memory Layers at Scale, SCONE, Gemma 3n PLE, MobileLLM, MiniCPM WSD, SmolLM2, and TinyStories.
- Added BabyLM second-challenge, Falcon-H1-Tiny, and Gemma 3 270M notes with 12 pinned primary-source artifacts. The Falcon report is preserved from pinned MDX chapters because its Space README is a generic template.
- Confirmed Qwen's official report/model card describe offloaded n-gram embeddings at layer 2. Gemma PLE is token-indexed per-layer embedding with hidden-state gating, not n-gram addressing.
- Recorded the Gemma E2B parameter-count discrepancy: Google developer guide says 5B total; saved model card says 6B. Updated the assumptions register for the MiniCPM 10% versus SmolLM2 20% decay claims and TinyStories' restricted-domain limit.
- Read both Sol reviews before drafting; the latest owner policy in ledger lines 130–131 supersedes earlier persona-exclusion recommendations.
- Added primary-source notes for Over-Tokenized Transformer and PKM (2019 and 2020), plus the pinned DCLM-Edu card and its two local figures. The OTM paper confirms modulo-hashed hierarchical n-gram input embeddings; the PKM work adds learned feature-space retrieval and warns that top-k coverage can hide poor top-1 utilization.
- The DCLM-Edu card conflicts on score-2 membership and `>3` versus `>=3`. Its 360M graphs show task-varying results, while the card says the 1.7B mid-training gains were inconsistent. A score-2 mix remains an experiment proposal, not a literature-validated optimum.

## Constraints and active work

- Research and documentation only; this lane has not started training or accessed WRX80/N64/SC64 resources.
- Do not disturb other active agents or jobs. Live training/runtime state was not inspected in this milestone.
- The owner addendum says the project is private, keep URL/version/SHA provenance, and do not add licensing notes or licensing gates at this stage.
- Refreshed the register for the 13:40 provenance-only research policy, ledger through 14:20, and today's primary-source audit: 50B unique-data milestone, first 10B G1 run on about 5B unique tokens, label plan, flagged Gutenberg rules, lookup-memory controls, DCLM score-2 view comparison, and SOTA transfer limits. The DCLM card's threshold ambiguity is now explicit.
- No audit packet was requested for this milestone.

## Next actions

1. Verify DCLM-Edu score metadata and score-2 availability against the pinned dataset schema before recommending a score-2 view.
2. Continue the brief's small-model coverage: SmolLM3, 4-bit QAT, tiny instruction-following/DPO, and distillation; preserve exact sources before citing them.
3. Read newly arriving parallel review material before duplicating follow-up research. Prepare audit packets when the T64 Lead asks.

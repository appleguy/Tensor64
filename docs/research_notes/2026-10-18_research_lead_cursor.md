# T64 Research Lead Cursor

Updated: 2026-10-18 13:37 PDT (host clock; ledger entries reviewed through 14:20 PDT)

## Goal and milestone

Long-running T64 ML research lead. Three corpus milestones completed: six initial memory-source notes; four small-model recipe notes; then BabyLM, Falcon-H1-Tiny, Gemma 3 270M, hashed n-gram, product-key, and DCLM-Edu source units. The assumptions register, local corpus navigation files, and Tensor64 pointer skill are in place.

## Repository state

- Tensor64 origin/main was 1a42dc0 at the latest check. A concurrent uncommitted edit to `experiments/t64_quality/g1_screen_v1.py` appeared after preflight; it was left untouched. This documentation update should remain local until the checkout is safe to sync.
- The local corpus is /Volumes/NVM/t64-ml-research, branch main at commit b3b1aa5, clean and initialized without a Git remote. It contains 38 hashed artifacts and 17 source notes. Never push or upload it.
- Source papers/reports/cards and notes live only in the local corpus. Tensor64 contains decision-facing assumptions and this pointer skill.

## Evidence completed

- Saved 16 primary-source artifacts and recorded version, URL, retrieval date, and SHA-256 in the local SOURCES.json.
- Wrote notes for Engram, Lngram, Qwen3.8-Flash-Next, Memory Layers at Scale, SCONE, Gemma 3n PLE, MobileLLM, MiniCPM WSD, SmolLM2, and TinyStories.
- Added BabyLM second-challenge, Falcon-H1-Tiny, and Gemma 3 270M notes with 12 pinned primary-source artifacts. The Falcon report is preserved from pinned MDX chapters because its Space README is a generic template.
- Confirmed Qwen's official report/model card describe offloaded n-gram embeddings at layer 2. Gemma PLE is token-indexed per-layer embedding with hidden-state gating, not n-gram addressing.
- Recorded the Gemma E2B parameter-count discrepancy: Google developer guide says 5B total; saved model card says 6B. Updated the assumptions register for the MiniCPM 10% versus SmolLM2 20% decay claims and TinyStories' restricted-domain limit.
- Read both Sol reviews before drafting; the latest owner policy in ledger lines 130–131 supersedes earlier persona-exclusion recommendations.
- Added primary-source notes for Over-Tokenized Transformer and PKM (2019 and 2020), plus the pinned DCLM-Edu card and its two local figures. The OTM paper confirms modulo-hashed hierarchical n-gram input embeddings; the PKM work adds learned feature-space retrieval and warns that top-k coverage can hide poor top-1 utilization.
- DCLM-Edu's saved Hub tree shows 47 Parquet shards with identical object IDs in the pinned card revision and current `main`. The viewer confirms 779,950 score-2 rows among a 1,135,674-row partial preview. The full distribution is still unknown; card score-3 wording differs (`>3` versus `>=3`). The 360M graphs show task-varying results, and the card says 1.7B mid-training gains were inconsistent. A score-2 mix remains an experiment proposal, not a literature-validated optimum.

## Constraints and active work

- Research and documentation only; this lane has not started training or accessed WRX80/N64/SC64 resources.
- Do not disturb other active agents or jobs. Live training/runtime state was not inspected in this milestone.
- The owner addendum says the project is private, keep URL/version/SHA provenance, and do not add licensing notes or licensing gates at this stage.
- Refreshed the register for the 13:40 provenance-only research policy, ledger through 14:20, and today's primary-source audit: 50B unique-data milestone, first 10B G1 run on about 5B unique tokens, label plan, flagged Gutenberg rules, lookup-memory controls, DCLM score-2 view comparison, and SOTA transfer limits. The partial-preview score-2 count and remaining threshold ambiguity are explicit.
- No audit packet was requested for this milestone.

## Next actions

1. Determine whether full DCLM-Edu score-distribution metadata or an exact pinned filtering pipeline is available; the partial preview already confirms score-2 presence.
2. Continue the brief's small-model coverage: SmolLM3, 4-bit QAT, tiny instruction-following/DPO, and distillation; preserve exact sources before citing them.
3. Read newly arriving parallel review material before duplicating follow-up research. Prepare audit packets when the T64 Lead asks.

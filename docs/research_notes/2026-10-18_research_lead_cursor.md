# T64 Research Lead Cursor

Updated: 2026-10-18 13:13 PDT

## Goal and milestone

Long-running T64 ML research lead. Two research milestones completed: initialize the standalone local-only corpus with six memory-source notes, then add four small-model recipe papers and notes. The assumptions register, index/map/coverage/questions, and Tensor64 pointer skill are in place.

## Repository state

- Tensor64: main at 783268e, aligned with origin/main at the latest check. This lane's seed documentation commit a3b9d3f is in its history. The main-only guard passed before this lane's follow-up documentation changes.
- Existing concurrent worktree changes left untouched: DDP receipt, document-masked sampler, locked-eval sampler, train_t64cs, document corpus view, and sampler-scale test. Do not stage or overwrite them.
- The local corpus is /Volumes/NVM/t64-ml-research, branch main at commit 73949a8, clean and initialized without a Git remote. It contains 16 hashed artifacts and 10 source notes. Never push or upload it.
- Source papers/reports/cards and notes live only in the local corpus. Tensor64 contains decision-facing assumptions and this pointer skill.

## Evidence completed

- Saved 16 primary-source artifacts and recorded version, URL, retrieval date, and SHA-256 in the local SOURCES.json.
- Wrote notes for Engram, Lngram, Qwen3.8-Flash-Next, Memory Layers at Scale, SCONE, Gemma 3n PLE, MobileLLM, MiniCPM WSD, SmolLM2, and TinyStories.
- Confirmed Qwen's official report/model card describe offloaded n-gram embeddings at layer 2. Gemma PLE is token-indexed per-layer embedding with hidden-state gating, not n-gram addressing.
- Recorded the Gemma E2B parameter-count discrepancy: Google developer guide says 5B total; saved model card says 6B. Updated the assumptions register for the MiniCPM 10% versus SmolLM2 20% decay claims and TinyStories' restricted-domain limit.
- Read both Sol reviews before drafting; the latest owner policy in ledger lines 130–131 supersedes earlier persona-exclusion recommendations.

## Constraints and active work

- Research and documentation only; this lane has not started training or accessed WRX80/N64/SC64 resources.
- Do not disturb other active agents or jobs. Live training/runtime state was not inspected in this milestone.
- The owner addendum says the project is private, keep URL/version/SHA provenance, and do not add licensing notes or licensing gates at this stage.
- No audit packet was requested for this milestone.

## Next actions

1. Retry the T64 Lead milestone report through Herdr; the first prompt was rejected because w1:p5 was blocked awaiting interactive input.
2. Continue with BabyLM, small-model instruction following/DPO, or distillation after checking the current ledger and corpus manifest.
3. Read newly arriving parallel review material before duplicating follow-up research.

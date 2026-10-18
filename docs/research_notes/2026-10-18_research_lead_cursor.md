# T64 Research Lead Cursor

Updated: 2026-10-18 13:57 PDT (host clock; latest ledger timestamp reviewed remains 14:20 PDT)

## Goal and milestone

Long-running T64 ML research lead. Three corpus milestones completed: six initial memory-source notes; four small-model recipe notes; then BabyLM, Falcon-H1-Tiny, Gemma 3 270M, hashed n-gram, product-key, and DCLM-Edu source units. The assumptions register, local corpus navigation files, and Tensor64 pointer skill are in place.

## Repository state

- Tensor64 local `main` and `origin/main` both point at `aa98bba` at the latest check. This lane did not push; the prior two research-doc commits are now present on origin. A concurrent uncommitted edit to `experiments/t64_quality/g1_screen_v1.py` remains; it is not owned by this lane and was left untouched. Keep any new commits local until the checkout has a safe sync window.
- The local corpus is `/Volumes/NVM/t64-ml-research`, branch `main`, latest source commit `78919fd` (MobileLLM-Pro), with no Git remote. It contains 42 hashed artifacts and 20 source notes. Never push or upload it.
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
- Added SmolLM3-3B official card/report and arXiv:2603.20100v1 study to the local corpus. SmolLM3's 3B/11.2T/APO results and the GPT-2 study's label-derived DPO comparisons are recorded as claims with explicit transfer limits. See A-026/A-027 and the local notes.
- Read the complete Sol memory/data review after it landed. Its additional Engram V4.1 and data-scale findings were not re-synthesized here; the SmolLM3 token-accounting boundary is preserved as unresolved rather than double-counted.
- Archived MobileLLM-Pro arXiv v1, whose full-logit KD comparison uses a 202,048-token teacher/student vocabulary and whose 4-bit QAT results use mobile CPU/accelerator quantizers. Refreshed A-015 and A-024: these studies leave Tensor64's vocabulary alignment and hashed-table quality unestablished.

## Constraints and active work

- Research and documentation only; this lane has not started training or accessed WRX80/N64/SC64 resources.
- Do not disturb other active agents or jobs. Live training/runtime state was not inspected in this milestone.
- The owner addendum says the project is private, keep URL/version/SHA provenance, and do not add licensing notes or licensing gates at this stage.
- Refreshed the register for the 13:40 provenance-only research policy, ledger through 14:20, and today's primary-source audit: 50B unique-data milestone, first 10B G1 run on about 5B unique tokens, label plan, flagged Gutenberg rules, lookup-memory controls, DCLM score-2 view comparison, and SOTA transfer limits. Added A-026/A-027 for SmolLM3 and the small SFT-DPO study and extended A-015/A-024 with MobileLLM-Pro's compatibility/quantizer limits. The partial-preview score-2 count and remaining threshold ambiguity are explicit.
- At the 13:56 PDT recheck, `origin/main` had advanced and now matches local `aa98bba`; this lane made no push. The G1 screen edit is still the only Tensor64 working-tree change.
- No audit packet was requested for this milestone.

## Next actions

1. Continue the brief's remaining small-model coverage, checking the review queue before overlapping research.
2. Determine whether full DCLM-Edu score-distribution metadata or an exact pinned filtering pipeline is available; the partial preview already confirms score-2 presence.
3. Prepare audit packets when the T64 Lead asks; leave the current G1 edit untouched and refresh repo state before any further sync or push.

---
name: n64-reference-research
description: Use when researching Nintendo 64 internals, RDRAM, RSP, PI DMA, SummerCart64, emulators, or contributing N64 reference material and skills for Tensor64 agents.
---
# Tensor64 N64 reference research

## Locate the corpus in this environment

On Studio the expanded, standalone corpus is
`/Volumes/sNVM/workspaces/Tensor64/research/n64-research`; some older hosts have it at
`/Volumes/NVM/n64-research`. Use the first that exists and read its `AGENTS.md`,
then `n64-reference/RESEARCH_MAP.md` and `skills/n64-corpus-navigation/SKILL.md`.
Use `skills/README.md` to select a narrow subsystem workflow and
`skills/ramp-up/README.md` for orientation. Read only the matching source records
in its `n64-reference/SOURCES.json`; do not load the full manifest into context.

Otherwise use this checkout's `n64-reference/INDEX.md`,
`n64-reference/SOURCES.json`, and `n64-reference/TENSOR64_RELEVANT_FINDINGS.md`.
These are an older, smaller index/synthesis, not the expanded corpus. State
that availability limit when it affects an answer. The standalone corpus has
no remote or published subtree; do not assume a Windows or cloud agent can
access it, or that a manifest record provides its private payload.

For integration and retrieval work, read
`docs/N64_CORPUS_ACCESS_AND_RETRIEVAL_AUDIT_2026-10-08.md`. Confirm current paths
and revisions rather than treating that dated audit as live configuration.

## Use evidence and route contributions

Return source ID, revision/edition, exact locator, evidence class, and relevant
uncertainty with technical findings. Keep general N64 workflows in the corpus;
use Tensor64's codesign-provenance and physical-evidence skills when findings
feed candidate predictions or actual-console runs. Additional Falcon-specific
optimization requires the user's explicit reactivation.

Keep copyrighted, licensed, acquired or private source binaries and scanned
documents outside the public repository, in an access-controlled Mac-hosted
asset store. Never paste lengthy private source excerpts into public commits.
Contribute durable public findings with source IDs, exact document version,
page or section locator, licensing class, confidence and measurement limits.

Keep reusable N64 skills in the standalone corpus's `skills/` tree and link
their authoritative topic notes. Keep Tensor64-specific integration skills in
`.agents/skills/`; avoid copying the corpus into each skill. Follow the target
repository's rules before editing. Do not configure a corpus remote, import its
history, transfer private bytes, or publish it merely to fix discovery.
Avoid conflating emulator behavior and physical N64 evidence. Check
`docs/PRIVATE_ASSET_AND_LAN_IMPLEMENTATION.md` for publication rules.

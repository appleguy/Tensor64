---
name: tensor64-assets
description: Use when inventorying, archiving, retrieving, or validating Tensor64 physical N64 captures, simulator assets, zstd archives, or private asset manifests.
---
# Tensor64 private asset workflow

The public Tensor64 repo stores code, documentation, schemas and allowed metadata.
Raw future physical captures, simulator output and restricted references belong
outside GitHub. Consult `docs/PRIVATE_ASSET_AND_LAN_IMPLEMENTATION.md`.

Before EVERY repository read, build, edit, test, or Git operation on Mac Pro run
`scripts/check_upstream_main_only.sh`. The only checkout is
`/Volumes/NVM/AI Coding Projects/Tensor64`, on `main`.

Do not add private payloads under `benchmarks/n64/results/physical-sc64/`,
`codesign/results/`, or `n64-reference/private/` to Git. Historical tracked
physical measurements remain accessible; do not bulk-remove or rewrite history.
Use `python3 scripts/ci/private_asset_guard.py inventory --repo .` to report
tracked and untracked bytes, and `... staged --repo .` before a commit.

Do not delete originals after archiving. Record ROM SHA, physical vs simulated
provenance, calibration, failed runs, manifest digests, and backup state.
Compression alone is neither versioning nor a backup. Native WRX80 Windows
models call Mac-hosted tools for repository and physical operations.

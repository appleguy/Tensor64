---
name: tensor64-assets
description: Use when inventorying, archiving, retrieving, or validating Tensor64 physical N64 captures, simulator assets, zstd archives, or private asset manifests.
---
# Tensor64 private asset workflow

The public Tensor64 repo stores code, documentation, schemas and allowed metadata.
Raw historical and future physical captures, simulator output and restricted references belong
outside GitHub. Consult `docs/PRIVATE_ASSET_AND_LAN_IMPLEMENTATION.md`.

`scripts/check_upstream_main_only.sh` is an optional status check: it warns and exits 0
unless `T64_PREFLIGHT_STRICT=1`. The checkout on Studio is
`/Volumes/sNVM/workspaces/Tensor64/repo`, on `main`; `AGENTS.md`
defines the narrowly authorized isolated-worktree exception.

Do not add private payloads under `benchmarks/n64/results/physical-sc64/`,
`codesign/results/`, or `n64-reference/private/` to Git. Historical physical measurements have been migrated into the Mac private
store and removed from reachable public Git history. Never reintroduce old
commits or bulk-stage the compatibility symlinks.
Use `python3 scripts/ci/private_asset_guard.py inventory --repo .` to report
tracked and untracked bytes, and `... staged --repo .` before a commit.

Do not delete originals after archiving. Record ROM SHA, physical vs simulated
provenance, calibration, failed runs, manifest digests, and backup state.
Compression alone is neither versioning nor a backup. Native WRX80 Windows
models call Mac-hosted tools for repository and physical operations.

## Implemented Mac pilot commands

- `python3 scripts/assets/archive_pilot.py --help`: copy, compress zstd-19 and independently verify a finalized physical SC64 capture.
- `python3 scripts/assets/private_catalog.py --help`: local-only Git metadata, revision ingest and blob audit. It MUST have no remote.
- `python3 scripts/assets/hydrate_asset.py --help`: return a verified read-through directory for a catalog asset revision.
- Tests live under `scripts/assets/test_*.py`; pilot stores remain under Mac private home paths, not GitHub.

The catalog and hydration functionality is currently a controlled pilot. Never
claim that Herdr routing, private reference search or independent backups are
operational until they have been independently verified.

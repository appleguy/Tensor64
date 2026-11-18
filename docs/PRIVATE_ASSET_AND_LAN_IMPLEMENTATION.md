# Tensor64 private asset store and rewritten history

**Effective 2026-10-08.** All historical Git objects under
`benchmarks/n64/results/physical-sc64/`, `codesign/results/`,
`n64-reference/private/`, `n64-reference/source-material/`,
`n64-reference/acquisition/downloads/`, and
`n64-reference/acquisition/private/` were removed from the reachable
`appleguy/Tensor64` `main` history using `git-filter-repo`.
The original public indexes and synthesized research in `n64-reference/`
remain tracked. No source-material PDFs were present in that tree at migration.

## Authority and compatibility

- Public Git repository: `/Volumes/NVM/AI Coding Projects/Tensor64`.
- Private owner: Mac Pro, `/Volumes/NVM/Tensor64-Private` (permissions 0700
  on the root, no GitHub remote).
- Physical working data: `/Volumes/NVM/Tensor64-Private/working/physical-sc64`.
- Codesign working data: `/Volumes/NVM/Tensor64-Private/working/codesign-results`.
- Existing repository-relative paths
  `benchmarks/n64/results/physical-sc64` and `codesign/results` are
  **ignored symlinks** to those private locations. Tools may read/write through
  these paths on the Mac, but must never add the links or their content to Git.
- Private local metadata Git catalog: `/Volumes/NVM/Tensor64-Private/catalog`.
- Immutable compressed source sets: `/Volumes/NVM/Tensor64-Private/archives`.
- Pre-rewrite Git history bundle and rewrite maps:
  `/Volumes/NVM/Tensor64-Private/history` and
  `/Volumes/NVM/Tensor64-Private/rewrite-bare-v2.git/filter-repo/commit-map`.
- Independent-machine-disk copy: `/Volumes/HGST64/Tensor64-private-backups`.
  This is independent of NVM but not an offsite or LTO backup.

## Preservation and verification

| Data | Files | Uncompressed bytes | Archive |
| --- | ---: | ---: | --- |
| Physical SC64 captures | 960 | 132,024,441 | `archives/physical-sc64.tar.zst` |
| Codesign results | 209 | 72,348,553 | `archives/codesign-results.tar.zst` |

Additional retired-Qwen worktree evidence was copied read-only into
`/Volumes/NVM/Tensor64-Private/working/retired-qwen/` and versioned separately:
647 physical files (105,405,732 bytes) and 45 codesign files (18,058,848
bytes). Their `retired-qwen-*.tar.zst` archives and manifests passed independent
restore checks and were copied to HGST64. The original retired worktree was
not modified. Counts across this and the primary snapshot may overlap.

Both primary archives use `zstd -19 -T1`. SHA-256 file trees were compared before
migration, against private working copies, after decompressing the archives
into a fresh restoration directory, and after installing the symlinks.
Checksums are in `manifests/{physical-sc64,codesign-results}.json`.

Old `main` tip before rewriting: `f6ebe459ee2f2ea3a9ff8268b862010febacdef0`.
First rewritten `main`: `1487e14ae85e62991360763f8121535553ec5174`.
All 1,331 unaffected files at the rewritten tip had byte-identical Git blob
identities. The isolated rewrite removed 502 tracked physical files at the
tip and their historic versions. The original full-history backup bundle was
captured at `80e75465c3b030d23f09c2a0a737ee4e2c84690b`; subsequent
code-only commits are preserved in the rewritten branch. The bundle was
compressed with zstd-19, verified and copied to HGST64.

Untracked remaining directories after Git reset were preserved *again*
under `/Volumes/NVM/Tensor64-Private/recovery`. Nothing in those original
directories was deleted by the symlink transition.

**Important:** GitHub's old direct-hash URLs, cached views, pull references,
forks, and third-party clones may retain access to old objects despite the
force-push. Do not regard this as certified removal of sensitive content
from all GitHub systems. If the content is sensitive, follow GitHub's
formal cleanup guidance and coordinate any other clones.

## Git and CI protocol

Before every Tensor64 repository unit, run
`scripts/check_upstream_main_only.sh`. The default is main-only; any authorized
isolated-worktree exception must follow `AGENTS.md` exactly. Do not recreate the old
history by merging a pre-rewrite branch or by ordinary `git pull` from
a stale clone. Existing old clones must be explicitly reset or recreated.

New captures, simulations and private source material are ignored in Git.
`python3 scripts/ci/private_asset_guard.py full-history --repo .`
rejects a private path introduced **anywhere** in the reachable branch,
even if deleted in a later commit. The staged-file gate and Actions CI
check offer additional layers. Public source, tests, aggregate analysis,
safe manifests and agent SKILL.md instructions stay versioned on GitHub.

## Windows-native inference and LAN agents

WRX80 runs inference and GPU jobs **natively in Windows**, not WSL. Herdr
should dispatch canonical `/Volumes/NVM` Git, N64-control, asset catalog
and hydration operations to Mac-hosted tools. Windows GPU jobs use local
scratch and explicitly staged inputs, never shared `.git` writes.
The native-Windows SMB share still requires authenticated read-only
access validation; do not enable guest access just to make UNC paths work.

## Further integration

- Implement automatically verified on-demand hydration against the local
  metadata catalog, and add per-revision archival for new captures.
- Promote private reference material indexing and agent skill discovery.
- Validate Herdr-to-Mac tools from a Windows-hosted model.
- Add a second off-machine/offsite recovery target (LTO if desired).
- Once other active agents finish current work, recheck historical Git
  metadata and ensure no old clone can reintroduce private history.

## Bulk storage on WRX80 wNVM (effective 2026-11-18)

- **Primary bulk root:** WRX80 `/srv/wNVM/datasets/tensor64` (Btrfs RAID0,
  `datasets` subvolume; never use nodatacow `scratch` for retained data).
- **Compression:** Per-directory `btrfs property set ... compression zstd:15`
  on text, JSONL, corpora, and logs; weights/checkpoints are not `compress-force`d.
- **Second-copy rule:** Because `/srv/wNVM` is RAID0, each run's `final.pt`
  and text/logs/evals keep a second copy on Mac `/Volumes/Vault/Tensor64`
  (except `w680-offload-20261117`, whose second copy is W680 `D:`).
  Physical SC64 results remain in `/Volumes/NVM/Tensor64-Private`.
- **Recurring cleanup:** `tools/storage/t64_retention.py` keeps `final.pt`,
  `best*`, the 2 newest step checkpoints per run, and all text/non-checkpoint
  files; stale (>3 days) older step checkpoints and finished build
  intermediates move to `.quarantine/<YYYY-MM-DD>/` on the same subvolume and
  are deleted after 7 days (unless `KEEP` is present). Scheduled via WRX80
  systemd user timer and Mac `ztick`.

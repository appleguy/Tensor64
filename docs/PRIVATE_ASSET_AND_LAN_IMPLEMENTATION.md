# Private asset and LAN integration

**Status (2026-10-08):** The Mac Pro is the only registered checkout. Native
WRX80 Windows inference is authoritative; WSL is not a dependency. The Python
privacy gate and CI are installed, but the separate staged asset store is not
yet deployed to production. This document distinguishes completed work from
the proposed runtime.

## Existing evidence is partially public

Read-only checkout inventory, without moving or deleting any files:

| Class | Tracked files | Tracked bytes | Other files | Other bytes |
| --- | ---: | ---: | ---: | ---: |
| Physical SC64 | 502 | 86,275,217 | 458 | 45,749,224 |
| Codesign results | 0 | 0 | 209 | 72,348,553 |
| N64 reference tree | 11 | 40,044 | 0 | 0 |

Some physical ROMs, save files, and telemetry are **already committed to
GitHub**. Adding .gitignore does not retract those objects or make past
commits private. Do not rewrite history without explicit review of commit
references, provenance, forks/clones, and existing research links.

## Compatibility / no-loss policy

- Existing tracked historical measurements remain tracked until a controlled
  migration; do not rm --cached in bulk.
- New private capture and simulator outputs are ignored by Git. The CI audit
  rejects added/modified private paths in every new commit, even if deleted
  again later in the same push. It also rejects newly changed blobs >20 MiB.
- Metadata, reproducible derived observations, test scripts and public
  benchmark interpretation belong in docs and source code, **not** in private
  directories.
- Keep historical measurements available to the physical-analysis pipeline;
  any new asset lookup layer must offer a reversible compatible read path.
- Before Git operations or repository access, run
  scripts/check_upstream_main_only.sh. Never bulk-add generated outputs.
- CI catches accidental uploads after a push. For a true pre-push block,
  install a local pre-push guard and require the CI check in GitHub branch
  protection. No hook or protection setting has been installed by this step.

## Intended storage layout (not yet provisioned)

- Repository: /Volumes/NVM/AI Coding Projects/Tensor64
- Private asset service: /Volumes/NVM/Tensor64-Private (outside Git)
- Immutable objects: private-store/objects/sha256/xx/<digest>.tar.zst
- Private catalog: private-store/catalog (local-only metadata Git)
- Hydration cache: private-store/cache/trees/<logical-tree-hash>
- Reference index: private-store/references/search.sqlite3

Future publishing uses immutable manifests, per-file SHA-256 and tree digests,
zstd -19 packaging with post-decompression verification, atomic catalog
publication, and explicit crash recovery. Never delete a source capture merely
because an archive was created. A second independent backup is required
before changing the primary location.

## Execution and permissions

Mac Pro runs Git, N64 physical control, private catalog writers, hydration,
reference indexing, and official builds. Herdr presents logical
/Volumes/NVM paths and sends these tools to the Mac. WRX80 runs inference and
GPU jobs natively on Windows. Windows uses local scratch for computed outputs
and read-only authenticated SMB or the Mac asset service for input bytes.
Do not start WSL solely for path emulation or open Windows write access to .git.

Native Windows SMB TCP/445 connectivity is present but opening the existing
\\10.0.1.100\NVM UNC share is not yet verified. Do not enable guest logons.
An authenticated least-privilege read-only share must be validated with
cross-host SHA-256, denied-write and disconnect tests before activation.

Mac sharing configuration should be separately audited: the existing NVM SMB
share was advertised with guest access enabled at inspection time. That is not
proof that guest writes actually succeed; treat it as a security review gate.

## Integration next

1. Protect fresh history (done): ignore prefixes, staged gate, CI, tests.
2. Install manifest and deterministic archive routines in narrow commits.
3. Choose a copied, completed SC64 run, verify snapshot consistency, and
   record an actual Mac APFS compression/decompression/hash proof.
4. Initialize a Mac-only private catalog outside the checkout after testing
   atomicity and preservation of existing files.
5. Make hydrate, lease and private reference search available to Mac tools;
   expose discoverable SKILL.md descriptions without committing source PDFs.
6. Connect Herdr typed routing and validate a native-Windows inference turn
   calling Mac-hosted tools. No shared Git writes from Windows.
7. Restore real backed-up data from a physically independent storage target.

The former Qwen worktree was moved intact into a dated retired-worktrees
directory before cleaning stale branch refs. Its untracked captures have not
been discarded or folded into Git.

## Reproducible physical archive pilot (2026-10-08)

A non-destructive `scripts/assets/archive_pilot.py` now exists for completed
physical SC64 captures. This is a **pilot and verification harness**, not the
versioned private catalog, hydration service or automatic deletion policy.

Run from the sole Mac checkout after normal preflight:

```sh
python3 scripts/assets/test_archive_pilot.py -q
python3 scripts/assets/archive_pilot.py \
  --source benchmarks/n64/results/physical-sc64/20261006-004342--0700-pi-frontier-verified-f5852ae-self-contained \
  --destination "$HOME/Library/Application Support/Tensor64/asset-pilots/NEW-UNIQUE-NAME" \
  --asset-id physical/sc64/pi-frontier-f5852ae
```

On Mac Pro APFS: 18 files, 5,328,198 original payload bytes,
4,532,531 compressed bytes using zstd -19 -T1 (1.176:1), 0.297 seconds.
Payload SHA-256:
`41f23dff083274beaa6513a8ffa7e7a7512ee229ce174ae758012b079ea7974f`.
The reused ROM SHA-256 is recorded privately with the pilot manifest.
All source files, copied files and restored files have matching SHA-256;
the source tree is rehashed after archiving. A fresh CLI run produced the
same deterministic archive digest as the earlier independent manual pilot.

Pilot output remains outside Git in
`~/Library/Application Support/Tensor64/asset-pilots/`. It includes source
copy, manifest, tar, compressed tar, decompressed tar, restored tree and
result.json. It deliberately leaves original physical data intact.
Five synthetic safety tests pass: full round-trip, symlink rejection, running
capture refusal, metadata-ROM digest mismatch and immutable output path.

Do not extrapolate the observed ROM-heavy 1.176:1 ratio to simulator datasets,
reference PDFs, or other capture classes. Production still needs independent
backup targets, long-lived catalog versioning and read-through hydration.

## Local-only immutable catalog pilot (2026-10-08)

`scripts/assets/private_catalog.py` maintains a separate, private Git
metadata catalog with no configured remote plus SHA-256-addressed zstd object
files. No payloads enter the public checkout or its Git index.

```sh
# Use a new external directory; init refuses to overwrite.
python3 scripts/assets/private_catalog.py init --store "$STORE"
python3 scripts/assets/private_catalog.py ingest \
  --store "$STORE" --pilot "$VERIFIED_PILOT" --revision 1
python3 scripts/assets/private_catalog.py audit --store "$STORE"
python3 scripts/assets/test_private_catalog.py -q
```

The ingest step re-verifies every decompressed archive member against the
pilot manifest before publication. Content-addressed objects are published
with no-overwrite hardlinks, publisher operations use fcntl locks, and a
revision path cannot be reused. Git only tracks revision JSON metadata.
If a writer crashes after metadata publication but before the local Git commit,
the next ingest fails closed until a future explicit recovery implementation.

A real PI-frontier pilot was ingested under
`~/Library/Application Support/Tensor64/private-catalog-pilot-20261008`.
Revision 1 is in private catalog commit
`99525ae55c0fef53f3c403000504a8f43049281c`; its blob hash matches the
independently verified zstd archive. The local private Git remote list is
empty, the metadata tree is clean, and object-hash audit succeeds. Six
synthetic tests pass. This is **not yet an independent backup**, production
asset service, read-through hydration cache or network-accessible catalog.

The local-only catalog remains an intentionally constrained pilot until
tested crash recovery, real separate-media backup, ACL enforcement, and
long-lived hydration/lease policies are integrated.

## Verified read-through hydration pilot (2026-10-08)

`scripts/assets/hydrate_asset.py` resolves a private catalog asset ID and
positive revision into a content-addressed, ordinary directory under the
Mac private store. It verifies the stored zstd blob SHA, safely streams tar
members, verifies every restored file hash, and atomically publishes the
cache tree. Repeated access rehashes the cache before returning it.
No automatic cache eviction or leases are enabled; requests exceeding quota
or free-space checks fail closed.

```sh
python3 scripts/assets/hydrate_asset.py \
  --store "$STORE" \
  --asset-id physical/sc64/pi-frontier-f5852ae --revision 1
python3 scripts/assets/test_hydrate_asset.py -q
```

A real 18-file physical capture returned a verified hydration path on the
first call (`cache_hit=false`) and exactly the same path on the next call
(`cache_hit=true`). Both invocations left the physical source and public
repository unchanged. Six synthetic tests pass, including corruption
detection, quota enforcement and unsafe-path rejection.

Agents may consume the returned Mac path through a Mac-hosted tool call.
Transparent Herdr tool routing, native-Windows UNC access, lease-aware eviction
and multi-client synchronization remain pending.

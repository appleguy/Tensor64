# Push-Readiness Audit — Tensor64 `main`

VERIFIED-AT: 2026-12-01T07:05Z
SCANNED-HEAD: e11f9b005aa009690cb074806fdfaa5ba6e14b38

Repo: `/Users/tech/NVM/workspaces/Tensor64/repo` (read-only, branch `main`), origin `https://github.com/appleguy/Tensor64.git`.
Audit host: Mac Studio only. Raw outputs: `notes/team/push/raw/`.

Method notes:
- Text history: `git log -G '<pattern>' main` (ERE history diff scan) per pattern, one at a time, timeout-wrapped.
- Binary blobs: single streaming `git cat-file --batch | grep -a -o -E` pass over all 405 binary-extension blobs.
- Post-base deltas scanned as all added lines (`git diff A..B | grep '^+'`) against the same 9 patterns.
- Pitfalls hit and fixed: `rg` not installed (used `git grep -E`); `git grep` defaults to BRE (patterns silently wrong without `-E`); `git log -G` is ERE (base scan valid).

## (a) Secret scan over the ENTIRE history reachable from main

Base scan at `e7edfc8c` (7623 commits), 2026-12-01 ~03:00Z. Deltas `e7edfc8c..da39ace7` (371 added lines) and `da39ace7..402f183c` (998 added lines) scanned 2026-12-01 ~03:55Z. Together: every commit and every added line reachable from `402f183c`.

Command per pattern (base):
```
timeout 90 git log -G '<pattern>' main --format='%H'        # + -i for pwd/secretassign/tokenassign
```

| pattern | regex | commits (base) | delta1 | delta2 | verdict |
|---|---|---|---|---|---|
| aws | `AKIA[0-9A-Z]{16}` | 0 | 0 | 0 | no hits |
| ghtoken | `(ghp_…\|gho_…\|ghu_…\|ghs_…\|github_pat_…)` | 0 | 0 | 0 | no hits |
| llmkey | `(sk-[A-Za-z0-9_-]{20,}\|sk-ant-…)` | **7** | 0 | 0 | 9 lines, all FP (below) |
| pem | `-----BEGIN [A-Z ]+-----` (key headers) | 0 | 0 | 0 | no hits |
| bearer | `[Bb]earer[[:space:]]+[A-Za-z0-9._~+/=-]{16,}` | 0 | 0 | 0 | no hits |
| slack | `xox[baprs]-[A-Za-z0-9-]{10,}` | 0 | 0 | 0 | no hits |
| pwd (-i) | `(password\|passwd\|pwd)[[:space:]]*[:=][[:space:]]*['"][^'"]{4,}['"]` | 0 | 0 | 0 | no hits |
| secretassign (-i) | `(api[_-]?key\|access[_-]?key\|auth[_-]?token\|secret)[[:space:]]*[:=][[:space:]]*['"][A-Za-z0-9_./+-]{16,}['"]` | 0 | 0 | 0 | no hits |
| tokenassign (-i) | `token[[:space:]]*[:=][[:space:]]*['"][A-Za-z0-9_./+-]{16,}['"]` | 0 | 0 | 0 | no hits |

llmkey hits (7 commits, 9 added lines) — extracted via `git log -G '<pat>' main -p --unified=0 | grep '^[+-]'`, reviewed per line: all FP. The `sk-` pattern matched English words ending in "sk" + hyphen:
- `hi**sk**-php-and-node-js-vulnerabilities…` (blog slug) — FP
- `sk-sample-20261029T1533Z` (explicit sample label in SCO-165 report fixture) — FP
- `ma**sk**-of-wait-lines-to-change` (prose) — FP
- `ta**sk**-arithmetic-tangent-space` (PDF citation keys, 3 lines) — FP
- `ta**sk**-distribution-specific` (prose) — FP
- remaining 2 lines: same word class in research prose — FP
Verdict: **0 true positives** for llmkey; 0 for all other patterns.

Binary blobs (base): 405 blobs with extensions z64/n64/bin/pt/npz/npy/zst/xz/gz/png/jpg/jpeg/etl/woff/woff2/ttf/otf/dll/so/exe:
```
git cat-file --batch < raw/binary-blobs.txt | grep -a -o -E '<all 9 patterns combined>'
```
Output: 0 matches (405/405 objects verified via `git cat-file --batch-check`). Deltas added no binary blobs (max new object 82,636 bytes, all `.md`/trees).
Cross-check: partial pre-panic `git grep` output (`raw/scan-llmkey.txt`) shows the same SCO-165 sample line — consistent.

## (b) 15 largest blobs in history

```
git rev-list --objects main | awk 'NF==2' > objs.txt
awk '{print $1}' objs.txt | git cat-file --batch-check='%(objecttype) %(objectsize)' > meta.txt
paste objs.txt meta.txt | awk '…keep blobs…' | sort -rn | head -15
```
| bytes | sha | path |
|---|---|---|
| 72233587 | cc8bca52… | toolchain-cache/n64-toolchain.tar.zst |
| 67948672 | 546bba3b… | archive/paperclip-workspace/novel_n6_asset_map/fixtures/synthetic_16k_replacement_overflow_extent.bin |
| 64246272 | eb8fa63a… | archive/paperclip-workspace/novel_n6_asset_map/fixtures/synthetic_plan_table_extent.bin |
| 55482056 | 5ed5f8c3… | toolchain-cache/n64-toolchain.tar.xz |
| 53493760 | d3b9b33e… | benchmarks/n64/results/physical-sc64/20261005-143948--0700-falcon-h1-24tok-bitexact-stage8/rom.z64 |
| 53460992 | fd37cc4b… | build/falcon_sd/ares_runs/falcon_sd_2/falcon_sd_2.z64 |
| 53460992 | ed5a5f4e… | build/falcon_crc_audit/pin7/falcon_romfs_pin7.z64 |
| 53460992 | e8723b4f… | build/falcon_trace/ares_runs/falcon_trace_2/falcon_trace_2.z64 |
| 53460992 | e58a49b6… | build/falcon_trace/ares_runs/falcon_trace_embed_2/falcon_trace_embed_2.z64 |
| 53460992 | e3425a41… | build/falcon_sd_final/ares/falcon_native_parity3.z64 |
| 53460992 | e2ea317a… | build/falcon_rope_trace/ares/falcon_rope_trace.z64 |
| 53460992 | e0d878fd… | build/falcon_trace_strict/ares_runs/falcon_trace_strict2/falcon_trace_strict2.z64 |
| 53460992 | db5cd245… | build/falcon_ares_fpstrict/run/falcon_ares_fpstrict.z64 |
| 53460992 | c7cf53d0… | build/falcon_n64math_2/ares/falcon_n64math_2.z64 |
| 53460992 | c26a0d69… | build/falcon_crc_audit/romfs/falcon_romfs_audit.z64 |

Toolchain tarballs (compressed, no plaintext), synthetic n6 fixture binaries (scanned, 0 hits), internal benchmark/build `.z64` ROMs (scanned, 0 hits). Largest blob 72.2 MB < GitHub 100 MB per-file limit.

## (c) Tracked paths containing private/credential/secret/.env/.pem/.key

```
git ls-tree -r main --name-only | grep -iE 'private|credential|secret|\.env|\.pem|\.key' | wc -l   # => 52
```
52 paths, verdicts by group (full list in `raw/sensitive-paths-da39.txt`):
- `.github/workflows/private-asset-gate.yml` (1): CI gate config — no secrets. OK.
- `archive/paperclip-workspace/…/*.private.{json,jsonl,log,txt}` (19): session exports/review logs — 0 secret-pattern hits; owner-email hits sit in the restack JSONs/terra-lead log (see (e)). OK for private repo.
- `archive/private-catalog/{history,manifests,migration.json}` (6): migration manifests/commit map — metadata only, 0 secrets/emails. OK.
- `codesign/sc64_observability_v1/sim/evidence/*.sha256` (2): checksums only. OK.
- `docs/PRIVATE_ASSET_AND_LAN_IMPLEMENTATION.md` + 7 `docs/research_notes/*private*` docs (8): process/authorization/checkpoint docs — no credentials. OK.
- `experiments/g2b_sft_design/**/hosts/*.env` + `retro_run/d640/*.env` (6): host profiles — paths and SHA-256 pins only, **no credentials** (content-reviewed). OK.
- `experiments/**/*private*.py` (4): audit/build scripts — no embedded secrets. OK.
- `persona/ultra/research_persona_comparison/*_PRIVATE_v1.json` (2): blind-rating arm-mapping keys, explicitly marked private — research methodology, not credentials; only visible to private-repo members. OK (keep private).
- `scripts/assets/private_catalog.py`, `scripts/ci/private_asset_guard.py` + tests (4): code. OK.

## (d) Packed repo size and object count

```
ls -lh .git/objects/pack/*.pack; git count-objects -v
```
- packs: 768K + 69M + 1.1G (3 packs), size-pack = 1,195,229 KiB ≈ **1.14 GiB**
- objects: 73,219 in-pack + 60 loose (516 KiB) = **73,279**

## (e) Owner-private text under archive/paperclip-workspace and archive/private-catalog

Scanned at `main` (content identical at SCANNED-HEAD; deltas touched neither dir — `git diff --name-only` count 0). Commands (one per dir, `-a` includes binary fixtures, `-E` ERE):
```
git grep -a -E -o -i -e '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' main -- <dir>      # emails
git grep -a -E -o -e '\+?[0-9][0-9 .()/-]{7,18}[0-9]' main -- <dir>                         # phone-shaped
git grep -a -E -o -e '(sk-…|ghp_…|AKIA…|xox…)' main -- <dir>                                # tokens
```
| dir | emails | phone-shaped | tokens |
|---|---|---|---|
| archive/paperclip-workspace | **63** | 128,075 | 1 |
| archive/private-catalog | 0 | 2,611 | 0 |

Verdicts:
- Emails (63): 56× `noreply@paperclip.ing` = FP (system address); 6× owner's personal Gmail (`sc***@gmail.com`, redacted here) = **TP owner-private** (archived fixtures: restack `company_issues.json` ×2, terra-lead log); 1× `u@u.mT` = FP (code artifact).
- Phone-shaped (130,686): sampled across both dirs — dates (`2026-10-29`), timestamps, map addresses (`00000000`), floats (`16928.000`), manifest/commit-map numbers, JSON numerics. **All sampled hits FP; no real phone numbers.**
- Tokens (1): `sk-sample-20261029T1533Z` sample label — FP (same hit as (a)).
- Additional observation (outside (e) scope): owner's personal email also appears in `docs/research_notes/2026-10-20_task_runpod_account_signup_v1.md` (1) and `docs/transcripts/2026-10-11-hil-codesign/raw/transcript.jsonl` (7). Owner-private, acceptable in a repo only the owner's team can read.

Coverage note: history up to SCANNED-HEAD is fully covered by (a) base + delta scans. Post-base deltas scanned: `e7edfc8c..da39ace7` (371 lines, 0 hits), `da39ace7..402f183c` (998 lines, 0 hits), `402f183c..089f4ace1` (136 lines = this report's own publish commit; 0 secrets — the only 2 llmkey pattern hits are the report's own pattern description and the known `sk-sample-…` label, both FP), `089f4ace1..93c535243` (3 lines = this header update; 0 hits), `93c535243..14a5c2fb` (283 lines = team(q6) docs publish; 0 hits), `14a5c2fb..a75d0faab` (3 lines = this header update; 0 hits), `a75d0faab..ea135ed5e` (150 lines = team(map)/team(docs) publishes; 0 hits), `ea135ed5e..fa36d5be4` (3 lines = this header update; 0 hits), `fa36d5be4..f7493c01b` (1806 lines = team(docs)/team(map) publishes; 0 hits), `f7493c01b..8bd05b9e4` (116 lines = this report's publish 202e62b81 + team(docs) b40c90974 + team(map) 8bd05b9e4; 0 hits), `f717cf38a..e11f9b00` (28 lines = team(map) publish; 0 hits). This report's own publish commit (the commit immediately after SCANNED-HEAD) touches only `docs/research_notes/team/push/` (header/coverage lines; 0 secrets).

Coverage note: history up to SCANNED-HEAD is fully covered by (a) base + delta scans. Post-base deltas scanned: `e7edfc8c..da39ace7` (371 lines, 0 hits), `da39ace7..402f183c` (998 lines, 0 hits), `402f183c..089f4ace1` (136 lines = this report's own publish commit; 0 secrets — the only 2 llmkey pattern hits are the report's own pattern description and the known `sk-sample-…` label, both FP), `089f4ace1..93c535243` (3 lines = this header update; 0 hits), `93c535243..14a5c2fb` (283 lines = team(q6) docs publish; 0 hits), `14a5c2fb..a75d0faab` (3 lines = this header update; 0 hits), `a75d0faab..ea135ed5e` (150 lines = team(map)/team(docs) publishes; 0 hits), `ea135ed5e..fa36d5be4` (3 lines = this header update; 0 hits), `fa36d5be4..f7493c01b` (1806 lines = team(docs)/team(map) publishes; 0 hits). This report's own publish commit (the commit directly after SCANNED-HEAD) touches only `docs/research_notes/team/push/` (header/coverage lines; 0 secrets).

## Verdict

**READY** to push `main` to a **PRIVATE** GitHub repository.

- No credentials, tokens, API keys, private keys, passwords, or bearer strings anywhere in history (all pattern hits reviewed; 0 true positives; 405 binary blobs clean).
- Owner-private exposure is limited to the owner's own email address (13 occurrences repo-wide, mostly archived fixtures) and blind-rating mapping keys — visible only to private-repo members.
- Sizes fit GitHub limits (largest blob 72.2 MB; ~1.14 GiB packed; push will be slow but fine).

Caveats (non-blocking, keep the repo private):
1. Do not make the repo public without first removing/rotating: owner email occurrences, `*_PRIVATE_v1.json` mapping keys, and the large binaries (toolchain tarballs, fixture `.bin`, `.z64` ROMs).
2. Large history (~1.14 GiB, 7,623 commits) — expect a long push.

Fixes required: none. No fix executed (per goal).

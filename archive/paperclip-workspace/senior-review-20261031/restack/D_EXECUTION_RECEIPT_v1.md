# SCO-335 restack: verified execution receipt

**Actor:** Claude Opus 5.5 senior-adjudication seat, using the owner's Paperclip CLI identity (user `RgCdlIwG…`, instance admin), not the Board API key. Mutations went through `pc issue update/create` and the documented `PATCH /api/issues/:id` endpoint (only for `blockedByIssueIds`, which the CLI lacks). The same credential was passed through a curl config on stdin and never printed. Every mutation was verified with a fresh read.

## Exact mutations (UTC, 2026-11-01)

| Time | Issue | Change |
|---|---|---|
| 02:57:40 | [SCO-303](https://Scotts-Mac-Pro.local/SCO/issues/SCO-303) | owner Tensor64 Lead → Tensor64 Runtime; priority medium → high; blocker SCO-283 removed; restack block prepended to description |
| 02:57:45 | [SCO-292](https://Scotts-Mac-Pro.local/SCO/issues/SCO-292) | owner Lead → Runtime; in_review → todo; high → critical; restack block prepended |
| 02:57:55 | [SCO-339](https://Scotts-Mac-Pro.local/SCO/issues/SCO-339) | **created**: Evaluate the finished 16K CE and KD students (Training, high) |
| 02:57:55 | [SCO-340](https://Scotts-Mac-Pro.local/SCO/issues/SCO-340) | **created**: Packed numerical ABI v2 (Runtime, high) |
| 02:57:55 | [SCO-341](https://Scotts-Mac-Pro.local/SCO/issues/SCO-341) | **created** in Agent Tool Intelligence & Efficiency: calculator A/B (Model Research, medium) |
| 02:58:04 | [SCO-302](https://Scotts-Mac-Pro.local/SCO/issues/SCO-302) | blockedBy SCO-309 → SCO-309 + SCO-339; restack block prepended |
| 02:58:06 | [SCO-301](https://Scotts-Mac-Pro.local/SCO/issues/SCO-301) | high → medium; restack block prepended |
| 02:58:06 | [SCO-309](https://Scotts-Mac-Pro.local/SCO/issues/SCO-309) | high → medium; restack block prepended |
| 02:58:06 | [SCO-296](https://Scotts-Mac-Pro.local/SCO/issues/SCO-296) | medium → low; restack block prepended |
| 02:58:06 | [SCO-295](https://Scotts-Mac-Pro.local/SCO/issues/SCO-295) | medium → low |
| 02:58:07 | [SCO-299](https://Scotts-Mac-Pro.local/SCO/issues/SCO-299) | medium → low |
| 02:58:14 | [SCO-330](https://Scotts-Mac-Pro.local/SCO/issues/SCO-330) | blocked → cancelled (superseded; its Web send never occurred), with reason comment |
| after publish | [SCO-335](https://Scotts-Mac-Pro.local/SCO/issues/SCO-335) | four documents added; owner Lead → owner user; stays in_review for owner acceptance |

Original description text was preserved below each prepended block. No issue was deleted. No historical document or review was modified.

## Status counts (Tensor64 project)

| | done | cancelled | blocked | in_review | in_progress | todo | total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Before | 97 | 18 | 6 | 3 | 0 | 1 | 125 |
| After (fresh read) | 97 | 19 | 5 | 2 | 2 | 2 | 127 |

## Work started by the restack (Paperclip runs at 02:57Z)

Tensor64 Runtime started SCO-303, with SCO-340 and SCO-292 queued. Tensor64 Training started SCO-339. Model Research started SCO-341. Snapshot: `after/live_runs.json`.

## Live hardware and sessions: checked, not interrupted

- **SC64:** `/tmp/tensor64-sc64-supervisor.lock` free, no reservations, no console process. Nothing interrupted.
- **WRX80:** GPU0 0 MiB and GPU1 54 MiB (idle); GPU2 (3090) at 22,735 MiB / 99% running the DeepSeek Maya-S long-context benchmark matrix (`run_maya_s_matrix_3090_unpinned.py`, started 19:43 PT). That job sits in the WRX Lead's domain. It is a host benchmark, not Tensor64 critical-path work, and stopping it would not unblock the teacher run while the owner's host-wide wording stands. **Left running.** The GPU lease file was not touched.
- **Tensor64 Lead:** paused (manual, 18:33Z; Claude subscription OAuth expired). Not resumed. Its slices were reassigned instead.
- **Paperclip service:** not restarted. No agent configuration was changed.

## Source changes

Tensor64 canonical checkout, `main`: commit `d22669a9` adds only `tools/t64calc/` (Go, `go test` pass). It is not pushed, because local main is 272 commits ahead with other agents' work. Their dirty files were untouched.

## Artifacts (Mac Pro, `/Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/restack/`)

- `before/`: complete pre-restack snapshot (project, company, agents, goals, issue JSON with comments and documents, all SCO-335 documents, historical documents)
- `after/`: post-restack project list and live runs
- `mutations/`: `SCO-*.before.json`, `SCO-*.after.json`, `E*.created.json`, `log.tsv`
- `CROSSWALK_tensor64_restack_20261031.json`: all 127 issues with before/after status, priority, owner, goal, blockers and disposition
- `ROLLBACK.sh`: restores every mutated field from the before snapshots and cancels SCO-339/340/341. It deletes nothing.
- `A_…`, `B_…`, `C_…`, `D_…` documents (also published to SCO-335); `CURSOR.md`
- Retention: keep until the 2026-11-14 review, then archive under existing NVM curation policy.

## Outstanding authorizations

1. Owner: WRX per-GPU concurrency for the teacher run (SCO-301).
2. Owner: Claude sign-in if the Tensor64 Lead should return as owner.
3. Repository push owner: push Tensor64 main.

## Next-action cursor

Watch the SCO-339, SCO-303 and SCO-292 outputs against gates G1–G3 (plan document). The review milestone is 2026-11-07. Do not open another architecture review round before G2 and G3 report.

## Addendum: first agent responses and corrections (03:00–03:05Z)

- **SCO-292 (Runtime):** confirmed the x5v6 CDB3 builder is synthetic-only, and the trained exporter supports only the 1-group/3-layer/4-loop L110 shape. Restack response: relayed the owner's bounded authorization for an L110 trained-text console session (≤3 sessions, `sc64_session`, readback, park, private capture). The CDB3 trained exporter is the next P1 work item.
- **SCO-303 (Runtime):** had added SCO-292 as a native blocker. Removed it, because console sequencing is handled by the SC64 lock and is not a prerequisite. Status blocked → todo. CPU ROM build authorized now; ≤3 physical sessions afterwards.
- **SCO-339 (Training):** no GPU job yet. GPU0 is now held by the DeepSeek Maya-S benchmark campaign (moved from GPU2 to GPU0 at 20:00–20:03 PT, 22.4 GB). GPU1 is free. An undispositioned `nvlddmkm` driver-error record within 24 h is a WRX Lead hardware-safety gate, so it was not overridden. Training scheduled one admission check and prepares the scorer on CPU meanwhile. SCO-228's arrays are byte-identical, so a Stage A selection scorer is needed (Training's finding, which agrees with this restack).
- The DeepSeek benchmark was left running. It holds one GPU and does not block GPU1.

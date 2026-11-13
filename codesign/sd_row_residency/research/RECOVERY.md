# Source recovery provenance

Recovered into canonical Tensor64 from AO common repository `/Volumes/NVM/AI_Agent_Runtime/ao-lanes/repo`. Initial recovery commit: `deecf68b02e3baf72a5c70aa8cf4ea14f6baecaa`. This recovery follow-up was opened at 2026-11-13 16:46:26 UTC; that is the new recovery-event timestamp, not a historical source-open timestamp.

- Source commit: `5c19cfb3c1bcd3f50312f1e46f28d8315d8e78aa`, “deepen SC64 SD row API and packing constraints”.
- Parent/source baseline: `42f06d17deb2e25e171122e4c2d662354dd77041`.
- Preserved source commit author/committer metadata: 2026-11-13T08:25:48-08:00; author and committer Scott Goodson.
- Source paths: `codesign/sd_row_residency/research/{CURSOR.md,SOURCES.tsv,SYNTHESIS.md,briefs/DRAFT_BRIEF.md,briefs/FINAL_BRIEF.md}`.
- Recovery used `git show <full-source-commit>:<path>` to copy each exact path; no cherry-pick or unrelated AO commit was applied. Initial recovered-file SHA-256 values were verified identical to source commit blobs.
- `SOURCES.tsv` historical `{{d}}` entries are unresolved source-access dates, not dates established by the AO commit timestamp; they remain unchanged and unknown. No fabricated dates were backfilled. This recovery timestamp is separate from source-open dates.
- Original pass-1/checklist language and earlier M1 wording are historical evidence; current milestone is t64 queue slot 64 pending, not sent/admitted/fired. Pass-3/4 synthesis/cursor correct current status without rewriting original history.
- This recovery does not supply physical evidence or validate row layout, runtime timing, or Engram overlap.

## Later state correction

The preceding recovery-time milestone sentence is historical and superseded: M1 queue64 was actually SENT at `2026-11-13T08:50:17-08:00` (run `t64-t64-sd-residency-draft-20261113`, submitted GPT-6 Extra High, thread `6af73fcc-b538-83e8-8c87-5bd1513199f0`). No reply was present at that earlier verification; M2 had not fired.

## M1 reply state correction
Lead receipt `2026-11-13T17:19:06.311784+00:00` confirms the M1 `reply.md` and `done` marker were collected. The response repeats the conditional/fail-closed decision and prior tests/measurements; it contributes no new primary source, physical result, or authorization. The response's internal “no reply observed” reflects its earlier state and is superseded. M2 has not fired. This reply does not resolve immutable allocated LBA ownership, bounded timeout/error quiescence, full runtime RDRAM peak, or physical G3 row+Engram performance; keep the handoff explicitly incomplete.

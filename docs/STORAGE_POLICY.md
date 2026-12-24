# Tensor64 storage policy

Agent-written. Consolidates sections 2-3 of the owner-approved data plan of 2026-12-13
(`codesign/l1-20261211/cycle-12b-20261212/ml-20261213/PLAN-approved-20261213.md`).
This is the one place to change the policy.

## What to keep

Each run has a class: `scratch`, `sweep`, `finish` or `trunk`.

| Artifact | Kept where | How long |
|---|---|---|
| Trunk fork-point `latest.pt` (with optimizer state) | Flux `repository/milestones/l1-r1/`, ZFS snapshot per batch | Forever |
| Scored finish weights | Flux milestones | Winner forever; others 14 days, then the weights go and the evidence stays |
| Small files: fork/schedule/run-meta, train.log, verified.json, SHA256SUMS, eval outputs | Flux milestones and the cycle's `evidence/` | Forever |
| Live `latest.pt` on WRX80 | WRX80 only while the run lives | Moved to Flux at run end |
| Packed `train.npy` | WRX80 | Deleted when its run settles; keep the manifest (rebuildable from bins and builder) |
| Benchmark, smoke, fault and microbatch checkpoints | Nowhere | Never kept; logs only |
| Source bins and `.sk` indexes | WRX80 and a Flux copy | Keep |

WRX80 holds only live runs, current packs, source bins and the current best candidate.

Moves delete the source once the copy completes. Deletions go only to paths listed in a
reviewed manifest, never a recursive delete on a variable path.

## What runs automatically (as of 2026-12-14)

`/srv/wNVM/bin/t64-settle.py`, hourly on WRX80 (`t64-settle.timer`, a systemd **user** timer: check with `systemctl --user list-timers`), for the
`l1-flagship-20261212` run folder only. It recognizes runs by name:

- moves a verified trunk checkpoint to Flux once a newer trunk has verified;
- deletes a finish run's WRX80 checkpoint once Flux holds the same hash;
- deletes preflight checkpoints of verified runs and packed data of settled trunks.

It never touches runs named in its `HOLD` list or paths a live process is using.

Not automated yet: the class in `run-meta.json`, the 14-day expiry, the per-batch ZFS
snapshot, and any run folder or naming pattern outside the one above.

## Who watches it (owner, 2026-12-14)
Keeping an eye on training data handling is part of the `tensor64-ml` seat's standard routine, done with scripts and cheaper sub-agents.
- Running saves: the fresh-data chain keeps the live checkpoint folder on the WRX Optane (`/srv/qwen-optane/t64-ckpt`, shared with engines-terra, about 30 GB) and copies it back when a segment ends. Recipe key `keep_steps` (multiples of the save interval) also keeps named updates.
- A refused save crashes the trainer within one update. The chain restores the last good save to the WRX SSDs and resumes after 5 minutes. The chain's trainer refuses below 30 GiB free; older code trees still refuse below 76 GiB.
- Scripted check every 10 minutes: `codesign/l1-20261211/cycle-12b-20261212/ml-20261213/data-watch/` (`python3 -B -u data-watch/watch.py`, run as a background task of `tensor64-ml`; Temporal and `work.py` are off). It pings the owner's Slack for a stopped or failed chain, refused or missing saves, and low WRX or archive space. It ends on a new problem or after 20 hours: handle it, then start it again.
- Long run 7c5606da92b4 and its speed child: milestone weights get a second copy on flux `/mnt/d/Tensor64/milestones/longrun-qk-20261223/` (hash-checked, `SHA256SUMS`), copied by wrx80 `t64/milestone-copy-20261224/copy.sh`.
- Daily: a Haiku sub-agent compares what is on WRX, the Optane and the Flux archive with this policy and lists anything missing, excess or unarchived.

## Older data

`/srv/wNVM/datasets/tensor64` (November-era corpora and runs) is mostly unclassified; see
`ml-20261213/storage-inventory-20261213.md`. A separate daily job
(`/srv/wNVM/bin/t64_retention.py`) sweeps only that tree: it quarantines older step
checkpoints and deletes them after 7 days (a `KEEP` file exempts a run). Do not point it
at `/srv/wNVM/t64`: it does not protect `latest.pt`.

## Cache and log cleanup (2026-12-20, training-infra)

`~/bin/t64-cache-clean.sh` on flux and x570, daily 04:20 local (user timer `t64-cache-clean.timer`, linger on). It removes pip/uv cache files unused for 3 days, Hugging Face `.incomplete`/`.lock` debris older than 3 days, journal older than 3 days, and the user's `/tmp` files older than 3 days. It never touches run folders, checkpoints or Hugging Face model snapshots. First run: flux journal 1.1 GB to 0.47 GB, pip 270 MB to 142 MB.

## Run-folder retention on WRX80 (state 2026-12-20)

Only `t64-settle` (flagship folder, above) deletes automatically. `t64-retention.timer` is dry-run only. Everything else under `/srv/wNVM/t64` is deleted by hand from an owner/ml-approved list (`research-20261219/retention-20261220/APPROVAL-20261220.md`, log in `DELETED-20261220.md`), after checking `/srv/wNVM/t64/retention/RETENTION-KEEP.txt`, run metadata, Slurm history, CURSORs and transcripts. Absence of citations is never a reason to delete. Extending `t64-settle` to other folders needs a written age/class/studied-tag rule from ml first; none exists yet.

— Claude Sonnet 5.5 (tensor64-training-infra)

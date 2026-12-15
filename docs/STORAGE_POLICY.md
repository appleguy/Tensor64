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

`/srv/wNVM/bin/t64-settle.py`, hourly on WRX80 (`t64-settle.timer`), for the
`l1-flagship-20261212` run folder only. It recognizes runs by name:

- moves a verified trunk checkpoint to Flux once a newer trunk has verified;
- deletes a finish run's WRX80 checkpoint once Flux holds the same hash;
- deletes preflight checkpoints of verified runs and packed data of settled trunks.

It never touches runs named in its `HOLD` list or paths a live process is using.

Not automated yet: the class in `run-meta.json`, the 14-day expiry, the per-batch ZFS
snapshot, and any run folder or naming pattern outside the one above.

## Older data

`/srv/wNVM/datasets/tensor64` (November-era corpora and runs) is mostly unclassified; see
`ml-20261213/storage-inventory-20261213.md`. A separate daily job
(`/srv/wNVM/bin/t64_retention.py`) sweeps only that tree: it quarantines older step
checkpoints and deletes them after 7 days (a `KEEP` file exempts a run). Do not point it
at `/srv/wNVM/t64`: it does not protect `latest.pt`.

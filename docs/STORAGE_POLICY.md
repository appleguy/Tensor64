# Tensor64 storage policy

## Current storage decisions · December 27, 2026

Keep **one copy of each training save**. A retained milestone is also a training save. The December 25 storage decision supersedes the earlier second-copy plan. Keep model weights and checkpoints off tape, including within filesystem streams. These instructions do not authorize deleting existing files.

Prioritize source code in Git. For matched experiments, the ML team recommends retaining the data manifest, ordered membership, tokenizer identities, held panels and scoring code with the original study. A public dataset name alone cannot reconstruct a local selection or its exact order.

Training Lead owns ML retention decisions with Data and Training Infra. Storage Lead coordinates placement across hosts. The fleet storage rules dated December 25 and the tape exclusions dated December 22 govern these decisions.

## Historical retention plan · December 13, 2026

The table describes the earlier plan for the flagship runs. It does not authorize new copies, automatic expiry or changes to other studies.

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

## Historical long runs

The fresh-data chain used Optane for active saves, and the December 24 milestone scripts targeted Flux for run `7c5606da92b4` and its speed child. The December 25 rule retires the second-copy procedure. The old monitoring seat and its background watch are historical. Training Infra checks current runs through Slurm and MLflow.

## Older data

The November-era corpora and runs under `/srv/wNVM/datasets/tensor64` are only partly classified. On December 27, the WRX80 user service `t64-retention.service` invoked `t64_retention.py` with `--dry-run` for that directory, excluding `t64-kd-ce` and `models`. It does not manage the active `/srv/wNVM/t64` tree.

## Cache and log cleanup (2026-12-20, training-infra)

`~/bin/t64-cache-clean.sh` on flux and x570, daily 04:20 local (user timer `t64-cache-clean.timer`, linger on). It removes pip/uv cache files unused for 3 days, Hugging Face `.incomplete`/`.lock` debris older than 3 days, journal older than 3 days, and the user's `/tmp` files older than 3 days. It never touches run folders, checkpoints or Hugging Face model snapshots. First run: flux journal 1.1 GB to 0.47 GB, pip 270 MB to 142 MB.

## Run-folder retention on WRX80 (state 2026-12-20)

Only `t64-settle` (flagship folder, above) deletes automatically. `t64-retention.timer` is dry-run only. Everything else under `/srv/wNVM/t64` is deleted by hand from an owner/ml-approved list (`research-20261219/retention-20261220/APPROVAL-20261220.md`, log in `DELETED-20261220.md`), after checking `/srv/wNVM/t64/retention/RETENTION-KEEP.txt`, run metadata, Slurm history, CURSORs and transcripts. Absence of citations is never a reason to delete. Extending `t64-settle` to other folders needs a written age/class/studied-tag rule from ml first; none exists yet.

— Claude Sonnet 5.5 (tensor64-training-infra). Updated December 27 by tensor64-training-lead, Codex GPT-6, thread 01a2ac1e-73f2-7923-acfc-75a2f169345a, Health #113.
